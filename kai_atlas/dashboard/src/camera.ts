import type { Camera } from "./protocol";
import { clamp, throttle } from "./util";

// Screen convention (sim-core/src/renderer.rs): world +x right, +y down, the camera sits at the
// viewport centre and min(width, height) spans grid_size / zoom world units.

export const MIN_ZOOM = 0.5;
export const MAX_ZOOM = 200;
const SEND_INTERVAL_MS = 40;
/** After this long without input, the server's camera wins (other viewers, load_job, clamping). */
const ADOPT_AFTER_MS = 1000;
/** Telemetry only bounds the network part; rendering and encoding come on top. */
const RENDER_LATENCY_MS = 15;

export const wrap = (v: number, period: number): number => ((v % period) + period) % period;

/** Shortest signed toroidal displacement equivalent to `d`. */
export const wrapDelta = (d: number, period: number): number => d - period * Math.round(d / period);

interface SentCamera {
  cam: Camera;
  at: number;
}

/**
 * Optimistic local camera. Input moves `current` immediately and is streamed to the server at
 * ~25 Hz; `frameCamera` estimates which of those cameras an arriving frame was rendered with, so
 * the stage can reproject it and the picture stays glued to the cursor despite the round trip.
 */
export class CameraLink {
  current: Camera = { cx: 256, cy: 256, zoom: 1 };
  grid = 512;
  private history: SentCamera[] = [{ cam: this.current, at: -Infinity }];
  private latencyMs = 60;
  private lastInputAt = -Infinity;
  private readonly push = throttle(() => {
    const cam = this.current;
    if (!this.transmit(cam)) return;
    this.history.push({ cam, at: performance.now() });
    if (this.history.length > 200) this.history.shift();
  }, SEND_INTERVAL_MS);

  constructor(private readonly transmit: (cam: Camera) => boolean) {}

  /** Moves the local camera in response to user input. */
  move(next: Camera): void {
    this.current = {
      cx: wrap(next.cx, this.grid),
      cy: wrap(next.cy, this.grid),
      zoom: clamp(next.zoom, MIN_ZOOM, MAX_ZOOM),
    };
    this.lastInputAt = performance.now();
    this.push();
  }

  center(): void {
    this.move({ cx: this.grid / 2, cy: this.grid / 2, zoom: 1 });
    this.push.flush();
  }

  /** Makes sure the server has the latest camera, e.g. before `inspect_pixel`. */
  flush(): void {
    this.push.flush();
  }

  /** Forgets local state: new connection, or a job whose world may have another size. */
  reset(cam: Camera, grid: number): void {
    this.push.cancel();
    this.grid = grid;
    this.current = { ...cam };
    this.history = [{ cam: this.current, at: -Infinity }];
    this.lastInputAt = -Infinity;
  }

  /** Lets the next telemetry camera replace the local one without the idle delay. */
  release(): void {
    this.push.flush();
    this.lastInputAt = -Infinity;
  }

  /** Reconciles with the server's camera. Returns true when the local camera changed. */
  onTelemetry(server: Camera, grid: number): boolean {
    if (grid !== this.grid) {
      this.reset(server, grid);
      return true;
    }
    const now = performance.now();
    const index = this.history.findLastIndex((s) => this.same(s.cam, server));
    if (index > 0) {
      const newer = this.history[index + 1];
      const sent = this.history[index];
      // Only the most recently superseded camera gives a tight bound on the one-way trip.
      if (newer && sent) this.latencyMs += 0.25 * (clamp(now - sent.at, 5, 600) - this.latencyMs);
      this.history.splice(0, index);
    }
    if (now - this.lastInputAt > ADOPT_AFTER_MS && !this.same(this.current, server)) {
      this.reset(server, grid);
      return true;
    }
    return false;
  }

  /** Best estimate of the camera used for a frame arriving now. */
  frameCamera(): Camera {
    const cutoff = performance.now() - this.latencyMs - RENDER_LATENCY_MS;
    const sent = this.history.findLast((s) => s.at <= cutoff) ?? this.history[0];
    return sent?.cam ?? this.current;
  }

  /** The server stores f32, so compare with a tolerance. */
  private same(a: Camera, b: Camera): boolean {
    return (
      Math.abs(wrapDelta(a.cx - b.cx, this.grid)) < 1e-3 &&
      Math.abs(wrapDelta(a.cy - b.cy, this.grid)) < 1e-3 &&
      Math.abs(a.zoom / b.zoom - 1) < 1e-4
    );
  }
}
