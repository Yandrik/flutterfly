import type { ClientMessage } from "./protocol";
import { clamp, loadPref, savePref, throttle } from "./util";

/** Short side of the picture in pixels; "auto" matches the screen space the picture gets. */
export const RESOLUTIONS = [
  ["auto", "Auto"],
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

const DEFAULTS: StreamSettings = { resolution: "auto", format: "wide", fps: 30, quality: 88, autoQuality: true };

/** The server clamps either side to this. */
const MAX_SIDE = 3840;
/** Auto resolution moves in steps this big (short side), so resizing the window rarely changes it. */
const AUTO_STEP = 120;
const AUTO_MIN = 360;
const AUTO_MAX = 2160;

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
  /** Device pixels the picture can cover, for auto resolution. */
  private display = { w: 1920, h: 1080 };
  private readonly push = throttle(() => {
    const { fps, quality } = this.settings;
    // The short side keeps the chosen resolution, and with it the world span the camera shows.
    // A side-by-side picture holds two such panes next to each other.
    const panes = this.paneAspect === null ? 1 : 2;
    const aspect = this.paneAspect ?? this.filled ?? (this.settings.format === "wide" ? 16 / 9 : 1);
    const wide = Math.max(1, aspect) * panes;
    const tall = Math.max(1, 1 / aspect);
    const short = Math.min(this.shortSide(wide, tall), MAX_SIDE / wide, MAX_SIDE / tall);
    // Each pane must have an even width too.
    const side = (scale: number, multiple: number) => multiple * Math.round((short * scale) / multiple);
    this.send({
      type: "viewport_set",
      width: side(wide, 2 * panes),
      height: side(tall, 2),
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

  /**
   * The space the picture is shown in, in device pixels. Auto resolution streams no more pixels
   * than that: more cost bandwidth and decoding, and zooming renders afresh on the server anyway.
   */
  setDisplay(width: number, height: number): void {
    const w = Math.round(width);
    const h = Math.round(height);
    if (w === this.display.w && h === this.display.h) return;
    this.display = { w, h };
    if (this.settings.resolution === "auto") this.push();
  }

  /** Short side for a picture `wide` times as wide and `tall` times as tall as it. */
  private shortSide(wide: number, tall: number): number {
    const { resolution } = this.settings;
    if (resolution !== "auto") return resolution;
    // The picture is scaled to fit, so the tighter side decides.
    const fit = Math.min(this.display.w / wide, this.display.h / tall);
    return clamp(Math.ceil(fit / AUTO_STEP) * AUTO_STEP, AUTO_MIN, AUTO_MAX);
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
