import { decoderKind, type DecoderKind } from "./h264";
import type { ClientMessage, StreamCodecName } from "./protocol";
import { clamp, loadPref, savePref, throttle } from "./util";

/** Short side of the picture in pixels. */
export const RESOLUTIONS = [
  [720, "720p"],
  [1080, "1080p"],
  [1440, "1440p"],
  [2160, "4K"],
] as const;
export const FRAME_RATES = [15, 30, 60] as const;
export const FORMATS = [
  ["wide", "16:9"],
  ["square", "Square"],
] as const;
export const CODECS = [
  ["h264", "H.264"],
  ["jpeg", "JPEG"],
] as const;
export const QUALITY_MIN = 78;
export const QUALITY_MAX = 92;
/**
 * Auto quality stops here for H.264 (~45 Mbit/s at 1080p30): above it, more bits buy little,
 * and a fast link would otherwise always get the most. Set by hand, quality goes higher.
 */
const H264_AUTO_MAX = 88;

export interface StreamSettings {
  resolution: (typeof RESOLUTIONS)[number][0];
  format: (typeof FORMATS)[number][0];
  fps: (typeof FRAME_RATES)[number];
  /** JPEG quality, and for H.264 the bitrate (88: ~45 Mbit/s at 1080p30, +4 doubles it). */
  quality: number;
  autoQuality: boolean;
  /** H.264 falls back to JPEG where it cannot be decoded. */
  codec: StreamCodecName;
}

const DEFAULTS: StreamSettings = {
  resolution: 1080,
  format: "wide",
  fps: 30,
  quality: 88,
  autoQuality: true,
  codec: "h264",
};

/** The server clamps either side to this. */
const MAX_SIDE = 3840;

/**
 * Owns `viewport_set`. At zoom 1 the world's height fits the picture; a 16:9 picture then repeats
 * the (toroidal) world to its sides, a square one shows it exactly once. `fill` overrides the
 * format with a picture that fills the window.
 */
export class StreamControl {
  readonly settings: StreamSettings;
  /** Width over height of a picture that replaces the chosen format. */
  private filled: number | null = null;
  /** Width over height of each half of a side-by-side picture, while one is shown. */
  private paneAspect: number | null = null;
  /** The H.264 decoder this page has, if any. */
  readonly decoderKind: DecoderKind | null = decoderKind();
  /** Why H.264 failed with the current settings, if it did. */
  private h264Failure: string | null = null;
  /** Called with the decoder to use for H.264 frames, or null for JPEG. */
  onDecoder: (kind: DecoderKind | null) => void = () => {};
  private readonly push = throttle(() => {
    const { resolution, fps, quality } = this.settings;
    // The short side keeps the chosen resolution, and with it the world span the camera shows.
    // A side-by-side picture holds two such panes next to each other.
    const panes = this.paneAspect === null ? 1 : 2;
    const aspect = this.paneAspect ?? this.filled ?? (this.settings.format === "wide" ? 16 / 9 : 1);
    const wide = Math.max(1, aspect) * panes;
    const tall = Math.max(1, 1 / aspect);
    const short = Math.min(resolution, MAX_SIDE / wide, MAX_SIDE / tall);
    // Each pane must have an even width too.
    const side = (scale: number, multiple: number) => multiple * Math.round((short * scale) / multiple);
    this.send({
      type: "viewport_set",
      width: side(wide, 2 * panes),
      height: side(tall, 2),
      target_fps: fps,
      quality,
      codec: this.codec(),
    });
  }, 250);

  constructor(private readonly send: (msg: ClientMessage) => void) {
    const saved = { ...DEFAULTS, ...loadPref<Partial<StreamSettings>>("stream", {}) };
    this.settings = {
      resolution: RESOLUTIONS.some(([v]) => v === saved.resolution) ? saved.resolution : DEFAULTS.resolution,
      format: saved.format === "square" ? "square" : "wide",
      fps: FRAME_RATES.includes(saved.fps) ? saved.fps : DEFAULTS.fps,
      quality: clamp(Math.round(saved.quality) || DEFAULTS.quality, QUALITY_MIN, QUALITY_MAX),
      autoQuality: saved.autoQuality !== false,
      codec: saved.codec === "jpeg" ? "jpeg" : "h264",
    };
  }

  /** The codec asked for: H.264 only where this page can decode it. */
  codec(): StreamCodecName {
    return this.settings.codec === "h264" && this.decoderKind && !this.h264Failure ? "h264" : "jpeg";
  }

  /** Why H.264 is not in use although chosen, or null. */
  h264Note(): string | null {
    if (this.settings.codec !== "h264") return null;
    if (!this.decoderKind) return "no H.264 decoder in this browser";
    return this.h264Failure;
  }

  /** The browser failed to decode H.264 with these settings; stream JPEG until they change. */
  h264Failed(reason: string): void {
    this.h264Failure = reason;
    this.announceCodec();
  }

  /** Announces the current settings, e.g. right after connecting. */
  announce(): void {
    this.onDecoder(this.codec() === "h264" ? this.decoderKind : null);
    this.push();
    this.push.flush();
  }

  update(patch: Partial<StreamSettings>): void {
    // Another size or codec may decode where the last one failed.
    if (patch.resolution !== undefined || patch.format !== undefined || patch.codec !== undefined) {
      this.h264Failure = null;
    }
    Object.assign(this.settings, patch);
    savePref("stream", this.settings);
    if (patch.codec !== undefined) this.announceCodec();
    else this.push();
  }

  private announceCodec(): void {
    this.onDecoder(this.codec() === "h264" ? this.decoderKind : null);
    this.push();
    this.push.flush();
  }

  /** Streams a picture of this width over height, or with null one in the chosen format. */
  fill(aspect: number | null): void {
    if (aspect === this.filled) return;
    this.filled = aspect;
    this.push();
  }

  /** Streams two panes of this width over height side by side, or with null a single picture. */
  split(paneAspect: number | null): void {
    const rounded = paneAspect === null ? null : Math.round(paneAspect * 100) / 100;
    if (rounded === this.paneAspect) return;
    this.paneAspect = rounded;
    this.push();
  }

  /**
   * Auto quality (for H.264 the bitrate). The protocol only takes a concrete number, so the
   * client picks it: back off quickly when the link cannot keep up with what the server renders,
   * recover slowly.
   */
  adapt(receivedFps: number, renderFps: number): void {
    if (!this.settings.autoQuality || receivedFps <= 0) return;
    const ratio = receivedFps / this.settings.fps;
    // A slow GPU is not the link's fault; lowering quality would not help.
    const gpuBound = renderFps > 0 && renderFps < this.settings.fps * 0.8 && receivedFps > renderFps * 0.9;
    const step = ratio < 0.75 && !gpuBound ? -4 : ratio > 0.93 ? 1 : 0;
    const max = this.codec() === "h264" ? H264_AUTO_MAX : QUALITY_MAX;
    const quality = clamp(this.settings.quality + step, QUALITY_MIN, max);
    if (quality !== this.settings.quality) this.update({ quality });
  }
}
