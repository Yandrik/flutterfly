import type { ClientMessage } from "./protocol";
import { clamp, loadPref, savePref, throttle } from "./util";

export const RESOLUTIONS = [512, 768, 1024] as const;
export const FRAME_RATES = [15, 24, 30] as const;
export const QUALITY_MIN = 78;
export const QUALITY_MAX = 92;

export interface StreamSettings {
  resolution: (typeof RESOLUTIONS)[number];
  fps: (typeof FRAME_RATES)[number];
  quality: number;
  autoQuality: boolean;
}

const DEFAULTS: StreamSettings = { resolution: 768, fps: 30, quality: 88, autoQuality: true };

/** Owns `viewport_set`. The stream is square, so one whole world period fits at zoom 1. */
export class StreamControl {
  readonly settings: StreamSettings;
  private readonly push = throttle(() => {
    const { resolution, fps, quality } = this.settings;
    this.send({
      type: "viewport_set",
      width: resolution,
      height: resolution,
      target_fps: fps,
      quality,
    });
  }, 250);

  constructor(private readonly send: (msg: ClientMessage) => void) {
    const saved = { ...DEFAULTS, ...loadPref<Partial<StreamSettings>>("stream", {}) };
    this.settings = {
      resolution: RESOLUTIONS.includes(saved.resolution) ? saved.resolution : DEFAULTS.resolution,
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
