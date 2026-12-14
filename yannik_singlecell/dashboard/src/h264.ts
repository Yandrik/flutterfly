import type { FrameHeader } from "./protocol";

/**
 * H.264 stream decoding. Over HTTPS (or on localhost) WebCodecs decodes each frame directly. Over
 * plain HTTP, where browsers withhold WebCodecs, each frame is wrapped in a one-sample MP4
 * fragment and played through Media Source Extensions in a hidden <video>.
 *
 * The server sends one Annex B access unit per frame; every keyframe starts with SPS and PPS.
 */

export type DecoderKind = "webcodecs" | "mse";

export interface VideoSinkHandlers {
  /** Must draw synchronously: the source is only valid during the call. */
  onFrame(header: FrameHeader, source: CanvasImageSource): void;
  /** The frame has been taken in, so the server may send another. */
  onAck(seq: number): void;
  /** Frames were skipped or a decode failed; decoding resumes at the next keyframe. */
  onNeedKeyframe(): void;
  /** This browser cannot decode the stream (say, square 4K); use JPEG instead. */
  onFail(reason: string): void;
}

export interface VideoSink {
  readonly kind: DecoderKind;
  push(header: FrameHeader, au: Uint8Array): void;
  /** The rate the server streams at; MSE plays frames out at this pace. */
  frameRate: number;
  /** Frames will be skipped (e.g. while paused); wait for a keyframe. */
  resync(): void;
  close(): void;
}

const NAL_SPS = 7;
const NAL_PPS = 8;
const NAL_AUD = 9;
/** Probe for the High profile at level 4.1, as sent at 1080p30. */
const PROBE_CODEC = "avc1.640029";

/** The decoder this page can use, best first, or null. */
export function decoderKind(): DecoderKind | null {
  if (window.isSecureContext && "VideoDecoder" in window) return "webcodecs";
  const ms = mediaSourceClass();
  if (ms?.isTypeSupported(`video/mp4; codecs="${PROBE_CODEC}"`)) return "mse";
  return null;
}

export function createVideoSink(kind: DecoderKind, handlers: VideoSinkHandlers): VideoSink {
  return kind === "webcodecs" ? new WebCodecsSink(handlers) : new MseSink(handlers);
}

function mediaSourceClass(): typeof MediaSource | undefined {
  const w = window as unknown as { MediaSource?: typeof MediaSource; ManagedMediaSource?: typeof MediaSource };
  return w.MediaSource ?? w.ManagedMediaSource;
}

// --- Annex B -----------------------------------------------------------------------------------

/** NAL units of an Annex B access unit, without start codes. */
export function nalUnits(au: Uint8Array): Uint8Array[] {
  const starts: number[] = [];
  for (let i = 0; i + 2 < au.length; i++) {
    if (au[i] === 0 && au[i + 1] === 0 && au[i + 2] === 1) {
      starts.push(i + 3);
      i += 2;
    }
  }
  return starts.map((s, k) => {
    const next = starts[k + 1];
    let end = next !== undefined ? next - 3 : au.length;
    // A four-byte start code leaves a zero before the next one.
    while (next !== undefined && end > s && au[end - 1] === 0) end--;
    return au.subarray(s, end);
  });
}

const nalType = (nal: Uint8Array): number => (nal[0] ?? 0) & 0x1f;

/** `avc1.PPCCLL` from an SPS NAL unit. */
export function codecString(sps: Uint8Array): string {
  const hex = (i: number) => (sps[i] ?? 0).toString(16).padStart(2, "0");
  return `avc1.${hex(1)}${hex(2)}${hex(3)}`;
}

function parameterSets(au: Uint8Array): { sps: Uint8Array; pps: Uint8Array } | null {
  const nals = nalUnits(au);
  const sps = nals.find((n) => nalType(n) === NAL_SPS);
  const pps = nals.find((n) => nalType(n) === NAL_PPS);
  return sps && pps && sps.length >= 4 ? { sps, pps } : null;
}

const sameBytes = (a: Uint8Array | null, b: Uint8Array): boolean =>
  a !== null && a.length === b.length && a.every((v, i) => v === b[i]);

// --- WebCodecs -----------------------------------------------------------------------------------

class WebCodecsSink implements VideoSink {
  readonly kind = "webcodecs";
  frameRate = 30;
  private decoder: VideoDecoder | null = null;
  private sps: Uint8Array | null = null;
  private needKey = true;
  private readonly headers = new Map<number, FrameHeader>();
  /** Chunks handed to the decoder that it has not taken in yet. */
  private unacked: number[] = [];
  private failures: number[] = [];
  private closed = false;

  constructor(private readonly handlers: VideoSinkHandlers) {}

  push(header: FrameHeader, au: Uint8Array): void {
    if (header.keyframe) {
      const params = parameterSets(au);
      if (params && (!this.decoder || this.decoder.state !== "configured" || !sameBytes(this.sps, params.sps))) {
        this.configure(params.sps);
      }
      if (this.decoder) this.needKey = false;
    }
    const decoder = this.decoder;
    if (this.needKey || !decoder || decoder.state !== "configured") {
      this.handlers.onAck(header.seq);
      return;
    }
    this.headers.set(header.seq, header);
    this.unacked.push(header.seq);
    // Seq numbers stand in for timestamps, to find the header again when the frame comes out.
    decoder.decode(new EncodedVideoChunk({ type: header.keyframe ? "key" : "delta", timestamp: header.seq, data: au }));
    this.ackTaken();
  }

  resync(): void {
    this.needKey = true;
  }

  close(): void {
    this.closed = true;
    if (this.decoder && this.decoder.state !== "closed") this.decoder.close();
    this.decoder = null;
    this.headers.clear();
  }

  private configure(sps: Uint8Array): void {
    if (this.decoder && this.decoder.state !== "closed") this.decoder.close();
    this.sps = sps.slice();
    const decoder: VideoDecoder = new VideoDecoder({
      output: (frame) => this.output(frame),
      error: (err) => this.error(decoder, err),
    });
    decoder.addEventListener("dequeue", () => this.ackTaken());
    // No `description`: the stream is Annex B with parameter sets in band.
    decoder.configure({ codec: codecString(sps), optimizeForLatency: true });
    this.decoder = decoder;
  }

  /** ACKs chunks the decoder has taken in: decoding speed limits the stream, not display. */
  private ackTaken(): void {
    const queued = this.decoder?.decodeQueueSize ?? 0;
    while (this.unacked.length > queued) this.handlers.onAck(this.unacked.shift()!);
  }

  private output(frame: VideoFrame): void {
    const seq = frame.timestamp;
    const header = this.headers.get(seq);
    for (const key of this.headers.keys()) if (key <= seq) this.headers.delete(key);
    try {
      if (header && !this.closed) this.handlers.onFrame(header, frame);
    } finally {
      frame.close();
    }
  }

  private error(decoder: VideoDecoder, err: DOMException): void {
    if (decoder !== this.decoder || this.closed) return;
    console.warn("H.264 decoder error", err);
    this.decoder = null;
    this.sps = null;
    this.needKey = true;
    for (const seq of this.unacked) this.handlers.onAck(seq);
    this.unacked = [];
    this.headers.clear();
    const now = performance.now();
    this.failures = [...this.failures.filter((t) => now - t < 10_000), now];
    if (err.name === "NotSupportedError" || this.failures.length >= 3) {
      this.handlers.onFail(err.name === "NotSupportedError" ? "unsupported stream" : "repeated decode errors");
    } else {
      this.handlers.onNeedKeyframe();
    }
  }
}

// --- Media Source Extensions -------------------------------------------------------------------

/** MP4 time units per second. */
const TIMESCALE = 90_000;
/** Played-out media kept behind the playhead. */
const KEEP_BEHIND_S = 5;

interface Pending {
  header: FrameHeader;
  /** Init segment to append first, after new parameter sets. */
  init: Uint8Array | null;
  fragment: Uint8Array;
}

class MseSink implements VideoSink {
  readonly kind = "mse";
  frameRate = 30;
  private readonly video = document.createElement("video");
  private readonly source: MediaSource;
  private buffer: SourceBuffer | null = null;
  private mime: string | null = null;
  private sps: Uint8Array | null = null;
  private pps: Uint8Array | null = null;
  private needKey = true;
  private queue: Pending[] = [];
  /** Frame being appended. */
  private appending: Pending | null = null;
  /** Presentation start (s) of each appended frame not yet shown, oldest first. */
  private shown: { t: number; header: FrameHeader }[] = [];
  private decodeTime = 0;
  private fragmentSeq = 1;
  private lastTrim = 0;
  private closed = false;
  private readonly url: string;

  constructor(private readonly handlers: VideoSinkHandlers) {
    const Source = mediaSourceClass()!;
    this.source = new Source();
    const v = this.video;
    v.muted = true;
    v.playsInline = true;
    (v as unknown as { disableRemotePlayback: boolean }).disableRemotePlayback = true;
    // Kept in the page (some browsers suspend detached videos), but invisible.
    Object.assign(v.style, {
      position: "fixed",
      left: "0",
      top: "0",
      width: "2px",
      height: "2px",
      opacity: "0",
      pointerEvents: "none",
    });
    document.body.append(v);
    this.url = URL.createObjectURL(this.source);
    v.src = this.url;
    this.source.addEventListener("sourceopen", () => this.pump(), { once: true });
    v.addEventListener("error", () => this.fail(`video error ${v.error?.code ?? "?"}`));
    v.requestVideoFrameCallback((now, meta) => this.presented(now, meta));
  }

  push(header: FrameHeader, au: Uint8Array): void {
    if (this.closed) return;
    let init: Uint8Array | null = null;
    if (header.keyframe) {
      const params = parameterSets(au);
      if (params) {
        if (!sameBytes(this.sps, params.sps) || !sameBytes(this.pps, params.pps)) {
          this.sps = params.sps.slice();
          this.pps = params.pps.slice();
          init = initSegment(this.sps, this.pps, header.width, header.height);
        }
        this.needKey = false;
      }
    }
    if (!this.needKey && this.queue.length > 8) {
      // Far more than the server keeps in flight: appending cannot keep up.
      this.needKey = true;
      this.handlers.onNeedKeyframe();
    }
    if (this.needKey) {
      this.handlers.onAck(header.seq);
      return;
    }
    const samples = nalUnits(au).filter((n) => {
      const t = nalType(n);
      return t !== NAL_SPS && t !== NAL_PPS && t !== NAL_AUD;
    });
    const duration = Math.round(TIMESCALE / Math.max(1, this.frameRate));
    const fragment = mediaFragment(this.fragmentSeq++, this.decodeTime, duration, header.keyframe, samples);
    this.shown.push({ t: this.decodeTime / TIMESCALE, header });
    this.decodeTime += duration;
    this.queue.push({ header, init, fragment });
    this.pump();
  }

  resync(): void {
    this.needKey = true;
  }

  close(): void {
    this.closed = true;
    this.queue = [];
    this.video.removeAttribute("src");
    this.video.load();
    this.video.remove();
    URL.revokeObjectURL(this.url);
  }

  /** Appends the next queued frame once the source buffer is free. */
  private pump(): void {
    if (this.closed || this.source.readyState !== "open") return;
    if (this.buffer?.updating) return;
    const next = this.queue[0];
    if (!next) {
      this.trim();
      return;
    }
    try {
      if (next.init) {
        const mime = `video/mp4; codecs="${codecString(this.sps!)}"`;
        if (!this.buffer) {
          this.buffer = this.source.addSourceBuffer(mime);
          this.buffer.mode = "segments";
          this.buffer.addEventListener("updateend", () => this.appended());
          this.buffer.addEventListener("error", () => this.fail("source buffer error"));
        } else if (mime !== this.mime && "changeType" in this.buffer) {
          this.buffer.changeType(mime);
        }
        this.mime = mime;
        const init = next.init;
        next.init = null;
        this.buffer.appendBuffer(init as BufferSource);
        return;
      }
      if (!this.buffer) {
        // Fragments before any init segment cannot play.
        this.queue.shift();
        this.handlers.onAck(next.header.seq);
        return this.pump();
      }
      this.queue.shift();
      this.appending = next;
      this.buffer.appendBuffer(next.fragment as BufferSource);
    } catch (err) {
      this.fail(err instanceof Error ? err.message : String(err));
    }
  }

  private appended(): void {
    const done = this.appending;
    this.appending = null;
    if (done) this.handlers.onAck(done.header.seq);
    this.keepLive();
    this.pump();
  }

  /** Keeps the playhead at the newest frame, which is what makes MSE usable for a live view. */
  private keepLive(): void {
    const v = this.video;
    const ranges = v.buffered;
    if (ranges.length === 0) return;
    const end = ranges.end(ranges.length - 1);
    const start = ranges.start(ranges.length - 1);
    const frame = 1 / Math.max(1, this.frameRate);
    if (v.paused) void v.play().catch(() => {});
    const lag = end - v.currentTime;
    if (v.currentTime < start || lag > 1.5) {
      // Stuck before a gap, or far behind: jump to the newest frame.
      v.currentTime = Math.max(start, end - frame);
      v.playbackRate = 1;
    } else {
      // Catch up a little faster when a few frames have piled up.
      v.playbackRate = lag > 4 * frame ? 1.1 : 1;
    }
  }

  private presented(_now: number, meta: VideoFrameCallbackMetadata): void {
    if (this.closed) return;
    this.video.requestVideoFrameCallback((now, m) => this.presented(now, m));
    this.show(meta.mediaTime);
  }

  /** Draws the newest appended frame that starts at or before media time `mediaTime`. */
  private show(mediaTime: number): void {
    const t = mediaTime + 0.5 / TIMESCALE + 1e-4;
    let hit = -1;
    for (let i = 0; i < this.shown.length && this.shown[i]!.t <= t; i++) hit = i;
    if (hit < 0) return;
    const { header } = this.shown[hit]!;
    this.shown.splice(0, hit + 1);
    this.handlers.onFrame(header, this.video);
  }

  /** Drops played-out media so the source buffer does not fill up. */
  private trim(): void {
    const now = performance.now();
    const buffer = this.buffer;
    if (!buffer || buffer.updating || now - this.lastTrim < 10_000) return;
    this.lastTrim = now;
    const upTo = this.video.currentTime - KEEP_BEHIND_S;
    if (upTo > 1) buffer.remove(0, upTo);
  }

  private fail(reason: string): void {
    if (this.closed) return;
    console.warn("H.264 (MSE) error:", reason);
    this.handlers.onFail(reason);
  }
}

// --- Fragmented MP4 ------------------------------------------------------------------------------

type Bytes = Uint8Array | number[];

function concat(parts: Bytes[]): Uint8Array {
  const out = new Uint8Array(parts.reduce((n, p) => n + p.length, 0));
  let at = 0;
  for (const p of parts) {
    out.set(p, at);
    at += p.length;
  }
  return out;
}

const u16 = (v: number): number[] => [(v >>> 8) & 0xff, v & 0xff];
const u32 = (v: number): number[] => [(v >>> 24) & 0xff, (v >>> 16) & 0xff, (v >>> 8) & 0xff, v & 0xff];
const u64 = (v: number): number[] => [...u32(Math.floor(v / 2 ** 32)), ...u32(v >>> 0)];
const zeros = (n: number): number[] => new Array<number>(n).fill(0);
const fourcc = (s: string): number[] => [...s].map((c) => c.charCodeAt(0));

function box(type: string, ...parts: Bytes[]): Uint8Array {
  const body = concat(parts);
  return concat([u32(body.length + 8), fourcc(type), body]);
}

const fullBox = (type: string, version: number, flags: number, ...parts: Bytes[]): Uint8Array =>
  box(type, [version, (flags >>> 16) & 0xff, (flags >>> 8) & 0xff, flags & 0xff], ...parts);

/** Unity transformation matrix of `mvhd` and `tkhd`. */
const MATRIX = [...u32(0x10000), ...zeros(12), ...u32(0x10000), ...zeros(12), ...u32(0x40000000)];

/** `ftyp` + `moov` for one H.264 video track. */
export function initSegment(sps: Uint8Array, pps: Uint8Array, width: number, height: number): Uint8Array {
  const avcC = box(
    "avcC",
    [1, sps[1] ?? 0, sps[2] ?? 0, sps[3] ?? 0, 0xff, 0xe1],
    u16(sps.length),
    sps,
    [1],
    u16(pps.length),
    pps,
    // High profile: 4:2:0, 8 bits, no SPS extensions.
    (sps[1] ?? 0) >= 100 ? [0xfd, 0xf8, 0xf8, 0] : [],
  );
  const avc1 = box(
    "avc1",
    zeros(6),
    u16(1), // data reference index
    zeros(16),
    u16(width),
    u16(height),
    u32(0x480000), // 72 dpi
    u32(0x480000),
    u32(0),
    u16(1), // frame count
    zeros(32), // compressor name
    u16(0x18), // depth
    u16(0xffff),
    avcC,
  );
  const stbl = box(
    "stbl",
    fullBox("stsd", 0, 0, u32(1), avc1),
    fullBox("stts", 0, 0, u32(0)),
    fullBox("stsc", 0, 0, u32(0)),
    fullBox("stsz", 0, 0, u32(0), u32(0)),
    fullBox("stco", 0, 0, u32(0)),
  );
  const minf = box(
    "minf",
    fullBox("vmhd", 0, 1, zeros(8)),
    box("dinf", fullBox("dref", 0, 0, u32(1), fullBox("url ", 0, 1))),
    stbl,
  );
  const mdia = box(
    "mdia",
    fullBox("mdhd", 0, 0, u32(0), u32(0), u32(TIMESCALE), u32(0), u16(0x55c4), u16(0)),
    fullBox("hdlr", 0, 0, u32(0), fourcc("vide"), zeros(12), fourcc("video"), [0]),
    minf,
  );
  const trak = box(
    "trak",
    // Flags: enabled, in movie, in preview.
    fullBox("tkhd", 0, 7, u32(0), u32(0), u32(1), u32(0), u32(0), zeros(8), u16(0), u16(0), u16(0), u16(0), MATRIX, u32(width << 16), u32(height << 16)),
    mdia,
  );
  const moov = box(
    "moov",
    fullBox("mvhd", 0, 0, u32(0), u32(0), u32(TIMESCALE), u32(0), u32(0x10000), u16(0x100), zeros(10), MATRIX, zeros(24), u32(2)),
    trak,
    box("mvex", fullBox("trex", 0, 0, u32(1), u32(1), u32(0), u32(0), u32(0))),
  );
  return concat([box("ftyp", fourcc("isom"), u32(0x200), fourcc("isom"), fourcc("iso6"), fourcc("avc1"), fourcc("mp41")), moov]);
}

/** `moof` + `mdat` holding one frame, its NAL units length-prefixed. */
export function mediaFragment(
  sequence: number,
  decodeTime: number,
  duration: number,
  keyframe: boolean,
  nals: Uint8Array[],
): Uint8Array {
  const sample = concat(nals.flatMap((n) => [u32(n.length), n]));
  // Keyframes depend on nothing; other frames depend on earlier ones and are not sync samples.
  const flags = keyframe ? 0x02000000 : 0x01010000;
  const trun = (dataOffset: number) =>
    // Flags: data offset, sample duration, sample size, sample flags.
    fullBox("trun", 0, 0x000701, u32(1), u32(dataOffset), u32(duration), u32(sample.length), u32(flags));
  const traf = (dataOffset: number) =>
    box(
      "traf",
      // Flags: default-base-is-moof.
      fullBox("tfhd", 0, 0x020000, u32(1)),
      fullBox("tfdt", 1, 0, u64(decodeTime)),
      trun(dataOffset),
    );
  const moof = (dataOffset: number) => box("moof", fullBox("mfhd", 0, 0, u32(sequence)), traf(dataOffset));
  // The data offset counts from the start of moof to the first sample byte in mdat.
  const size = moof(0).length;
  return concat([moof(size + 8), box("mdat", sample)]);
}
