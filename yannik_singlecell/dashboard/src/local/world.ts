import init, { World, preset } from "../sim-web/sim_web.js";

/** Telemetry of one tick, as `World.stats` reports it. */
export interface TickStats {
  tick: number;
  live_count: number;
  births: number;
  deaths: number;
  birth_requests: number;
  kills: number;
  non_finite: number;
  mean_speed: number;
  mean_energy: number;
  pop_ema: number;
}

export interface AdapterInfo {
  backend: string;
  max_storage_buffer_binding_size: number;
  max_buffer_size: number;
  max_storage_buffers_per_shader_stage: number;
}

export const PRESETS = [
  ["clonal", "Clonal colonies"],
  ["search", "Uniform soup"],
  ["adhesion", "Adhesion tissues"],
  ["adhesion_colonies", "Adhesion colonies"],
  ["membrane", "Membranes"],
] as const;

export type PresetName = (typeof PRESETS)[number][0];

/** Fraction of a preset's area: 1 is the preset as it is, 1/4 halves the grid's side. */
export type WorldScale = 1 | 0.25 | 0.0625;

/** Some SimConfig fields; the rest pass through untouched. */
interface Config {
  seed: number;
  grid_size: number;
  max_cells: number;
  target_pop: number;
  initial_pop: number;
  [key: string]: unknown;
}

let ready: Promise<unknown> | null = null;

/** Loads the WebAssembly module once; everything else here needs it first. */
export function loadSimulation(): Promise<unknown> {
  ready ??= init();
  return ready;
}

/**
 * Calls `listener` when a GPU device this page opens is lost: a driver reset, the tab running out
 * of GPU memory, or the browser reclaiming it. wgpu 24 drops its own device-lost callback before
 * it can fire, so this listens on the browser's device directly.
 */
export function onDeviceLost(listener: (reason: string) => void): void {
  const adapter = (globalThis as { GPUAdapter?: { prototype: { requestDevice(...args: unknown[]): Promise<unknown> } } })
    .GPUAdapter;
  if (!adapter) return;
  const request = adapter.prototype.requestDevice;
  adapter.prototype.requestDevice = async function (this: unknown, ...args: unknown[]) {
    const device = (await request.apply(this, args)) as { lost?: Promise<{ reason: string; message: string }> };
    // The page never destroys a device itself (wgpu does not either), so every loss is news.
    void device.lost?.then((info) => listener(info.message || info.reason));
    return device;
  };
}

/** Whether this browser offers WebGPU at all; the adapter may still be refused later. */
export const hasWebGpu = (): boolean => "gpu" in navigator;

/**
 * A preset's config at `scale` of its area. Densities stay as they are, so a smaller world has
 * the same look and behaviour, only fewer cells: the way to run on a weaker GPU.
 */
export function configFor(name: PresetName, seed: number, scale: WorldScale): Config {
  return scaled(JSON.parse(preset(name)) as Config, seed, scale);
}

/** The full-size config of a preset, with `seed`. */
export function presetConfig(name: PresetName, seed: number): Config {
  return { ...(JSON.parse(preset(name)) as Config), seed };
}

function scaled(cfg: Config, seed: number, scale: WorldScale): Config {
  cfg.seed = seed;
  if (scale !== 1) {
    const base = cfg.grid_size;
    cfg.grid_size = Math.max(64, Math.round((base * Math.sqrt(scale)) / 8) * 8);
    const area = (cfg.grid_size / base) ** 2;
    cfg.max_cells = Math.max(1024, Math.round(cfg.max_cells * area));
    cfg.target_pop = Math.round(cfg.target_pop * area);
    cfg.initial_pop = Math.min(cfg.max_cells, Math.max(1, Math.round(cfg.initial_pop * area)));
  }
  return cfg;
}

/** A world drawn into `canvas`, or with `null` one only pictured by snapshots. */
export async function createWorld(canvas: HTMLCanvasElement | null, cfg: Record<string, unknown>): Promise<World> {
  await loadSimulation();
  return World.create(canvas, JSON.stringify(cfg));
}

export type { World };
