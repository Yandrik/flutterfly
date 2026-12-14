import { createVideoSink, type DecoderKind, type VideoSink } from "./h264";
import {
  CODEC_H264,
  parseFrameHeader,
  type ClientMessage,
  type FrameHeader,
  type ServerMessage,
} from "./protocol";

export type LinkState = "idle" | "connecting" | "open" | "retrying";

export interface StreamStats {
  fps: number;
  kBps: number;
  lastSeq: number | null;
  /** How the newest frame came: "jpeg", or the H.264 decoder in use. */
  codec: "jpeg" | DecoderKind | null;
}

export interface ConnectionHandlers {
  onState(state: LinkState): void;
  onMessage(msg: ServerMessage): void;
  /** Must draw synchronously: the source is closed (or moves on) as soon as this returns. */
  onFrame(header: FrameHeader, source: CanvasImageSource): void;
  /** H.264 cannot be decoded here after all; the stream should switch to JPEG. */
  onVideoFail(reason: string): void;
}

const BACKOFF_MIN_MS = 500;
const BACKOFF_MAX_MS = 8000;
/** Telemetry runs at 5-10 Hz, so this much silence means a half-open socket. */
const SILENCE_LIMIT_MS = 15_000;
/** Growing a multi-million cell world blocks the server's socket, telemetry included. */
const BUSY_SILENCE_LIMIT_MS = 180_000;
const STATS_WINDOW_MS = 2000;
const SEQ_RESET_GAP = 16;

/** One GPU stream at a time, with automatic reconnect and ACK flow control. */
export class Connection {
  state: LinkState = "idle";
  /** Set while the server works on a long job and is expected to go quiet. */
  expectSilence = false;
  private ws: WebSocket | null = null;
  private path: string | null = null;
  private attempts = 0;
  private retryTimer: number | undefined;
  private lastMessageAt = 0;
  private lastDrawnSeq = -1;
  private lastSeq: number | null = null;
  private arrivals: { t: number; bytes: number }[] = [];
  private paused = false;
  /** Newest frame received but not ACKed while paused. */
  private heldSeq: number | null = null;
  /** H.264 decoder this page uses, or null for JPEG only. */
  private decoderKind: DecoderKind | null = null;
  private video: VideoSink | null = null;
  private lastCodec: StreamStats["codec"] = null;
  private frameRate = 30;

  constructor(private readonly handlers: ConnectionHandlers) {
    window.setInterval(() => {
      const limit = this.expectSilence ? BUSY_SILENCE_LIMIT_MS : SILENCE_LIMIT_MS;
      if (this.state === "open" && performance.now() - this.lastMessageAt > limit) {
        this.drop();
      }
    }, 2000);
    window.addEventListener("online", () => this.retryNow());
    document.addEventListener("visibilitychange", () => {
      if (!document.hidden) this.retryNow();
    });
  }

  /** Switches to another stream; `path` is the server-provided `ws_path`. */
  connect(path: string): void {
    this.path = path;
    this.attempts = 0;
    this.open();
  }

  /** Which H.264 decoder to use for H.264 frames; null closes it. */
  setDecoder(kind: DecoderKind | null): void {
    if (kind === this.decoderKind) return;
    this.decoderKind = kind;
    this.closeVideo();
  }

  /** The rate the stream was asked for. */
  setFrameRate(fps: number): void {
    this.frameRate = fps;
    if (this.video) this.video.frameRate = fps;
  }

  send(msg: ClientMessage): boolean {
    if (this.ws?.readyState !== WebSocket.OPEN) return false;
    this.ws.send(JSON.stringify(msg));
    return true;
  }

  /**
   * Pauses frames without giving up the socket: telemetry and commands keep flowing. Frames are
   * neither decoded nor ACKed, so the server's 2-in-flight window closes and it stops rendering
   * for this viewer, apart from one probe frame every few seconds.
   */
  setPaused(paused: boolean): void {
    if (paused === this.paused) return;
    this.paused = paused;
    this.arrivals = [];
    if (!paused && this.video) {
      // H.264 frames were skipped while paused.
      this.video.resync();
      this.send({ type: "stream_keyframe" });
    }
    if (!paused && this.heldSeq !== null) {
      this.send({ type: "frame_ack", seq: this.heldSeq });
      this.heldSeq = null;
    }
  }

  stats(): StreamStats {
    const now = performance.now();
    while (this.arrivals[0] && now - this.arrivals[0].t > STATS_WINDOW_MS) this.arrivals.shift();
    const first = this.arrivals[0];
    if (!first) return { fps: 0, kBps: 0, lastSeq: this.lastSeq, codec: this.lastCodec };
    // Until the window has filled (just connected), divide by the time actually covered.
    const span = clampSpan(now - first.t) / 1000;
    const bytes = this.arrivals.reduce((sum, a) => sum + a.bytes, 0);
    return {
      fps: this.arrivals.length / span,
      kBps: bytes / 1000 / span,
      lastSeq: this.lastSeq,
      codec: this.lastCodec,
    };
  }

  private open(): void {
    this.teardown();
    if (!this.path) return;
    this.setState(this.attempts === 0 ? "connecting" : "retrying");

    const url = new URL(this.path, window.location.origin);
    url.protocol = url.protocol === "https:" || url.protocol === "wss:" ? "wss:" : "ws:";
    const ws = new WebSocket(url);
    ws.binaryType = "arraybuffer";
    this.ws = ws;

    ws.onopen = () => {
      this.lastMessageAt = performance.now();
      this.setState("open");
    };
    ws.onmessage = (ev: MessageEvent<ArrayBuffer | string>) => {
      this.attempts = 0;
      this.lastMessageAt = performance.now();
      if (typeof ev.data === "string") this.receiveJson(ev.data);
      else void this.receiveFrame(ws, ev.data);
    };
    ws.onclose = () => {
      if (this.ws === ws) this.drop();
    };
  }

  private receiveJson(text: string): void {
    let msg: ServerMessage;
    try {
      msg = JSON.parse(text) as ServerMessage;
    } catch {
      console.warn("Ignoring malformed JSON from sim-server", text.slice(0, 200));
      return;
    }
    this.handlers.onMessage(msg);
  }

  private async receiveFrame(ws: WebSocket, buf: ArrayBuffer): Promise<void> {
    const header = parseFrameHeader(buf);
    if (!header) {
      console.warn("Ignoring binary message without a FLFR header");
      return;
    }
    this.lastSeq = header.seq;
    if (this.paused) {
      this.heldSeq = header.seq;
      return;
    }
    this.arrivals.push({ t: performance.now(), bytes: buf.byteLength });
    if (header.codec === CODEC_H264) {
      this.receiveVideo(ws, header, new Uint8Array(buf, header.bytes));
      return;
    }
    this.lastCodec = "jpeg";
    try {
      const jpeg = new Uint8Array(buf, header.bytes);
      const bitmap = await createImageBitmap(new Blob([jpeg], { type: "image/jpeg" }));
      // Decodes can finish out of order, or after switching GPU. A large step back is the server
      // restarting its counter (e.g. after load_job), not a late frame.
      const behind = this.lastDrawnSeq - header.seq;
      if (this.ws === ws && (behind < 0 || behind > SEQ_RESET_GAP)) {
        this.lastDrawnSeq = header.seq;
        this.handlers.onFrame(header, bitmap);
      }
      bitmap.close();
    } catch (err) {
      console.warn(`Frame ${header.seq} failed to decode`, err);
    } finally {
      // Always ACK, even a bad frame: an unacknowledged one would stall the 2-in-flight window.
      if (ws.readyState === WebSocket.OPEN) {
        ws.send(JSON.stringify({ type: "frame_ack", seq: header.seq } satisfies ClientMessage));
      }
    }
  }

  private receiveVideo(ws: WebSocket, header: FrameHeader, au: Uint8Array): void {
    const ack = (seq: number) => {
      if (this.ws === ws && ws.readyState === WebSocket.OPEN) {
        ws.send(JSON.stringify({ type: "frame_ack", seq } satisfies ClientMessage));
      }
    };
    if (!this.decoderKind) {
      // Asked for JPEG, but frames still in flight from before.
      ack(header.seq);
      return;
    }
    if (!this.video) {
      const video = createVideoSink(this.decoderKind, {
        onFrame: (h, source) => {
          if (this.video !== video) return;
          this.lastDrawnSeq = h.seq;
          this.handlers.onFrame(h, source);
        },
        onAck: ack,
        onNeedKeyframe: () => this.send({ type: "stream_keyframe" }),
        onFail: (reason) => {
          if (this.video !== video) return;
          this.closeVideo();
          this.decoderKind = null;
          this.handlers.onVideoFail(reason);
        },
      });
      video.frameRate = this.frameRate;
      this.video = video;
    }
    this.lastCodec = this.video.kind;
    this.video.push(header, au);
  }

  private closeVideo(): void {
    this.video?.close();
    this.video = null;
  }

  private retryNow(): void {
    if (this.state === "retrying" && this.retryTimer !== undefined) this.open();
  }

  /** Abandons the current socket and schedules the next attempt. */
  private drop(): void {
    this.teardown();
    const base = Math.min(BACKOFF_MAX_MS, BACKOFF_MIN_MS * 1.8 ** this.attempts++);
    this.retryTimer = window.setTimeout(() => this.open(), base * (0.75 + Math.random() * 0.5));
    this.setState("retrying");
  }

  private teardown(): void {
    window.clearTimeout(this.retryTimer);
    this.retryTimer = undefined;
    const ws = this.ws;
    this.ws = null;
    if (ws) {
      ws.onopen = ws.onmessage = ws.onclose = null;
      ws.close();
    }
    this.arrivals = [];
    this.heldSeq = null;
    this.lastSeq = null;
    this.lastDrawnSeq = -1;
    this.lastCodec = null;
    // A new socket starts a new stream (and its sequence numbers) from a keyframe.
    this.closeVideo();
  }

  private setState(state: LinkState): void {
    if (state === this.state) return;
    this.state = state;
    this.handlers.onState(state);
  }
}

const clampSpan = (ms: number): number => Math.min(STATS_WINDOW_MS, Math.max(250, ms));
