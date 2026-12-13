import type { ClientMessage } from "./protocol";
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
export const QUALITY_MIN = 78;
export const QUALITY_MAX = 92;

export interface StreamSettings {
  resolution: (typeof RESOLUTIONS)[number][0];
  format: (typeof FORMATS)[number][0];
  fps: (typeof FRAME_RATES)[number];
  quality: number;
  autoQuality: boolean;
}

const DEFAULTS: StreamSettings = { resolution: 1080, format: "wide", fps: 30, quality: 88, autoQuality: true };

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
  private readonly push = throttle(() => {
    const { resolution, fps, quality } = this.settings;
    // The short side keeps the chosen resolution, and with it the world span the camera shows.
    const aspect = this.filled ?? (this.settings.format === "wide" ? 16 / 9 : 1);
    const long = Math.max(aspect, 1 / aspect);
    const short = Math.min(resolution, MAX_SIDE / long);
    const side = (scale: number) => 2 * Math.round((short * scale) / 2);
    this.send({
      type: "viewport_set",
      width: side(Math.max(1, aspect)),
      height: side(Math.max(1, 1 / aspect)),
      target_fps: fps,
      quality,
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
    };
  }

  /** Announces the current settings, e.g. right after connecting. */
  announce(): void {
    this.push();
    this.push.flush();
  }

  update(patch: Partial<StreamSettings>): void {
    Object.assign(this.settings, patch);
    savePref("stream", this.settings);
    this.push();
  }

  /** Streams a picture of this width over height, or with null one in the chosen format. */
  fill(aspect: number | null): void {
    if (aspect === this.filled) return;
    this.filled = aspect;
    this.push();
  }

  /**
   * Auto quality. The protocol only takes a concrete number, so the client picks it: back off
   * quickly when the link cannot keep up with what the server renders, recover slowly.
   */
  adapt(receivedFps: number, renderFps: number): void {
    if (!this.settings.autoQuality || receivedFps <= 0) return;
    const ratio = receivedFps / this.settings.fps;
    // A slow GPU is not the link's fault; lowering quality would not help.
    const gpuBound = renderFps > 0 && renderFps < this.settings.fps * 0.8 && receivedFps > renderFps * 0.9;
    const step = ratio < 0.75 && !gpuBound ? -4 : ratio > 0.93 ? 1 : 0;
    const quality = clamp(this.settings.quality + step, QUALITY_MIN, QUALITY_MAX);
    if (quality !== this.settings.quality) this.update({ quality });
  }
}
