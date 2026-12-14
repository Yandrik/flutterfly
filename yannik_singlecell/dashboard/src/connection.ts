import {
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
}

export interface ConnectionHandlers {
  onState(state: LinkState): void;
  onMessage(msg: ServerMessage): void;
  /** Must draw synchronously: the strips, top to bottom, are closed as soon as this returns. */
  onFrame(header: FrameHeader, strips: ImageBitmap[]): void;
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

  send(msg: ClientMessage): boolean {
    if (this.ws?.readyState !== WebSocket.OPEN) return false;
    this.ws.send(JSON.stringify(msg));
    return true;
  }

  /**
   * Pauses frames without giving up the socket: telemetry and commands keep flowing. Frames are
   * neither decoded nor ACKed, so the server's in-flight window fills and it stops rendering
   * for this viewer, apart from one probe frame every few seconds.
   */
  setPaused(paused: boolean): void {
    if (paused === this.paused) return;
    this.paused = paused;
    this.arrivals = [];
    if (!paused && this.heldSeq !== null) {
      this.send({ type: "frame_ack", seq: this.heldSeq });
      this.heldSeq = null;
    }
  }

  stats(): StreamStats {
    const now = performance.now();
    while (this.arrivals[0] && now - this.arrivals[0].t > STATS_WINDOW_MS) this.arrivals.shift();
    const first = this.arrivals[0];
    if (!first) return { fps: 0, kBps: 0, lastSeq: this.lastSeq };
    // Until the window has filled (just connected), divide by the time actually covered.
    const span = clampSpan(now - first.t) / 1000;
    const bytes = this.arrivals.reduce((sum, a) => sum + a.bytes, 0);
    return { fps: this.arrivals.length / span, kBps: bytes / 1000 / span, lastSeq: this.lastSeq };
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
    try {
      // Strips decode in parallel; one JPEG would take a single core.
      const bitmaps = await Promise.all(jpegParts(buf, header).map(decodeJpeg));
      // Decodes can finish out of order, or after switching GPU. A large step back is the server
      // restarting its counter (e.g. after load_job), not a late frame.
      const behind = this.lastDrawnSeq - header.seq;
      if (this.ws === ws && (behind < 0 || behind > SEQ_RESET_GAP)) {
        this.lastDrawnSeq = header.seq;
        this.handlers.onFrame(header, bitmaps);
      }
      for (const b of bitmaps) b.close();
    } catch (err) {
      console.warn(`Frame ${header.seq} failed to decode`, err);
    } finally {
      // Always ACK, even a bad frame: an unacknowledged one would stall the in-flight window.
      if (ws.readyState === WebSocket.OPEN) {
        ws.send(JSON.stringify({ type: "frame_ack", seq: header.seq } satisfies ClientMessage));
      }
    }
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
  }

  private setState(state: LinkState): void {
    if (state === this.state) return;
    this.state = state;
    this.handlers.onState(state);
  }
}

/**
 * Firefox decodes images one at a time through `createImageBitmap`, but several at once through
 * WebCodecs' `ImageDecoder` (4K: 25 instead of 14 fps). Chromium is the other way round. Browsers
 * offer `ImageDecoder` only over HTTPS and on localhost.
 */
const USE_IMAGE_DECODER = typeof ImageDecoder !== "undefined" && /Firefox\//.test(navigator.userAgent);

async function decodeJpeg(jpeg: Uint8Array<ArrayBuffer>): Promise<ImageBitmap> {
  if (!USE_IMAGE_DECODER) return createImageBitmap(new Blob([jpeg], { type: "image/jpeg" }));
  const decoder = new ImageDecoder({ data: jpeg, type: "image/jpeg" });
  try {
    const { image } = await decoder.decode();
    try {
      return await createImageBitmap(image);
    } finally {
      image.close();
    }
  } finally {
    decoder.close();
  }
}

/** The JPEG, or JPEG strips, of a frame. */
function jpegParts(buf: ArrayBuffer, header: FrameHeader): Uint8Array<ArrayBuffer>[] {
  if (header.strips === 0) return [new Uint8Array(buf, header.bytes)];
  const view = new DataView(buf);
  const parts: Uint8Array<ArrayBuffer>[] = [];
  let at = header.bytes + 4 * header.strips;
  for (let i = 0; i < header.strips; i++) {
    const len = view.getUint32(header.bytes + 4 * i, true);
    if (at + len > buf.byteLength) throw new Error("truncated strip");
    parts.push(new Uint8Array(buf, at, len));
    at += len;
  }
  return parts;
}

const clampSpan = (ms: number): number => Math.min(STATS_WINDOW_MS, Math.max(250, ms));
