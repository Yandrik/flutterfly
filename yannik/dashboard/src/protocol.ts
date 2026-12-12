// Wire protocol shared with `sim-server` (spec.md section 6).

export type RenderMode = "stained_glass" | "voronoi_dome" | "brightfield";
export type SensorFrame = "polarity" | "cartesian";

export interface Camera {
  cx: number;
  cy: number;
  zoom: number;
}

export interface RenderStyle {
  mode: RenderMode;
  contours_enabled: boolean;
  contour_opacity: number;
  contour_freq: number;
  bloom_strength: number;
  exposure: number;
  splat_radius_cells: number;
  bokeh_gamma: number;
  seam_strength: number;
  macro_gain: number;
}

export interface Physics {
  sensor_frame: SensorFrame;
  motor_strength: number;
  chirality_scale: number;
  lenia_strength: number;
  oasis_power: number;
  ambient_energy: number;
  mutations_per_genome: number;
}

// --- HTTP -------------------------------------------------------------------------------------

export interface GpuInfo {
  gpu_id: number;
  name: string;
  backend: string;
  driver: string;
  preset_name: string;
  seed: number;
  grid_size: number;
  max_cells: number;
  tick: number;
  live_count: number;
  target_pop: number;
  paused: boolean;
  active_viewers: number;
  ws_path: string;
}

export interface PresetInfo {
  id: string;
  label: string;
  config: Record<string, unknown>;
}

export interface CheckpointInfo {
  id: string;
  meta: {
    preset_name: string;
    seed: number;
    tick: number;
    grid_size: number;
    live_count: number;
    adapter_name: string;
    created_unix_ms: number;
  };
}

// --- Server -> client JSON --------------------------------------------------------------------

export interface Telemetry {
  type: "telemetry";
  gpu_id: number;
  gpu_name: string;
  preset_name: string;
  seed: number;
  grid_size: number;
  tick: number;
  pop: number;
  target_pop: number;
  births: number;
  deaths: number;
  steps_per_sec: number;
  target_steps_per_sec: number;
  render_fps: number;
  jpeg_quality: number;
  stream_kbps: number;
  field_gini: number;
  mean_speed: number;
  mean_energy: number;
  non_finite_count: number;
  paused: boolean;
  camera: Camera;
  render_style: RenderStyle;
  physics: Physics;
}

export interface StatusMessage {
  type: "status";
  ok: boolean;
  message: string;
}

export interface CellInspect {
  type: "cell_inspect";
  slot_id: number;
  alive: boolean;
  lineage_id: number;
  pos: [number, number];
  vel: [number, number];
  polarity: [number, number];
  energy: number;
  age: number;
  affinity: [number, number, number];
  target_density: number;
  hidden: number[];
}

export type ServerMessage = Telemetry | StatusMessage | CellInspect;

// --- Client -> server JSON --------------------------------------------------------------------

export type ClientMessage =
  | { type: "frame_ack"; seq: number }
  | ({ type: "camera_set" } & Camera)
  | { type: "viewport_set"; width: number; height: number; target_fps: number; quality: number }
  | { type: "sim_control"; paused?: boolean; target_steps_per_sec?: number; step_once?: boolean }
  | ({ type: "render_style" } & Partial<RenderStyle>)
  | ({ type: "update_physics" } & Partial<Physics>)
  | { type: "load_job"; preset?: string; seed?: number; checkpoint_id?: string }
  | { type: "save_checkpoint"; name?: string }
  | { type: "inspect_pixel"; px: number; py: number };

// --- Binary frames ----------------------------------------------------------------------------

export const FRAME_MAGIC = 0x52464c46; // "FLFR", little-endian
export const FRAME_HEADER_BYTES = 16;

export interface FrameHeader {
  tick: number;
  seq: number;
  width: number;
  height: number;
}

/** Returns null when the buffer is not a FLFR frame. */
export function parseFrameHeader(buf: ArrayBuffer): FrameHeader | null {
  if (buf.byteLength <= FRAME_HEADER_BYTES) return null;
  const view = new DataView(buf);
  if (view.getUint32(0, true) !== FRAME_MAGIC) return null;
  return {
    tick: view.getUint32(4, true),
    seq: view.getUint32(8, true),
    width: view.getUint16(12, true),
    height: view.getUint16(14, true),
  };
}
