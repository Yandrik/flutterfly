// Wire protocol shared with `sim-server` (spec.md section 6).

export type RenderMode = "stained_glass" | "voronoi_dome" | "brightfield";
export type SensorFrame = "bilateral" | "polar" | "cartesian";
/** What cell colours show: the persistent tissue identity, or momentary network activity. */
export type ColorSource = "identity" | "activity" | "genome";
/** World field shown as a heatmap: food, morphogens M0..M7, cell density or corpses. */
export type FieldView =
  | "off"
  | "energy"
  | "m0"
  | "m1"
  | "m2"
  | "m3"
  | "m4"
  | "m5"
  | "m6"
  | "m7"
  | "density"
  | "corpse";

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
  field_view: FieldView;
  field_opacity: number;
  field_auto_range: boolean;
  /** Field magnitude at the end of the heatmap's colour scale. */
  field_range: number;
}

export interface Physics {
  sensor_frame: SensorFrame;
  motor_strength: number;
  swirl_strength: number;
  turnover_rate: number;
  coarse_diff_passes: number;
  chirality_scale: number;
  lenia_strength: number;
  oasis_power: number;
  ambient_energy: number;
  adhesion_strength: number;
  identity_rate: number;
  color_source: ColorSource;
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

/** Best tracked organism of a run, in world coordinates of its checkpoint. */
export interface ArchiveRoiSummary {
  cx: number;
  cy: number;
  radius: number;
  zoom: number;
  heading_rad: number;
  speed: number;
  persistence: number;
  lineage_purity: number;
  color_regions: number;
  symmetry_score: number;
  target_sim: number;
  target_z: number;
  target_cal?: number;
  crop_isolation?: number;
  void_empty_fraction?: number;
  organism_score?: number;
}

export interface ArchiveEntry {
  exp_id: string;
  generation: number;
  parent_exp_id: string | null;
  status: "active" | "retired";
  preset_name: string;
  seed: number;
  tick: number;
  grid_size: number;
  adapter_name: string;
  shader_hash: string;
  pc1: number;
  pc2: number;
  butterfly_score: number;
  organism_score?: number;
  target_sim: number;
  target_cal?: number;
  target_z: number;
  symmetry_score: number;
  oe_score: number;
  oe_trend: number;
  oe_lag: number;
  oe_pop: number;
  oe_self: number;
  live_count: number;
  target_pop: number;
  field_gini: number;
  mean_speed: number;
  roi_count: number;
  best_roi: ArchiveRoiSummary | null;
  thumb_url: string | null;
  best_crop_url: string | null;
  motion_strip_url: string | null;
  checkpoint_id: string | null;
  genome_hash?: string;
  genome_url?: string | null;
  config: Record<string, unknown>;
  vlm_caption: string | null;
  created_unix_ms: number;
}

export interface ArchiveResponse {
  format_version?: number;
  scoring_version?: number;
  updated_unix_ms: number;
  target_name: string;
  embedder_model?: string;
  calibration?: {
    bank_hash: string;
    butterfly_ref: number;
    distractor_ref: number;
  } | null;
  total_evaluated: number;
  total_early_stopped?: number;
  total_admitted?: number;
  best_genome_path?: string | null;
  entries: ArchiveEntry[];
}

// --- Server -> client JSON --------------------------------------------------------------------

export interface Telemetry {
  type: "telemetry";
  gpu_id: number;
  gpu_name: string;
  preset_name: string;
  seed: number;
  grid_size: number;
  /** Neurons per cell. */
  rnn_hidden: number;
  /** Whether launched presets get fully connected networks (`--dense`). */
  rnn_dense: boolean;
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
  life_mu?: number;
  genome_hash?: string;
  /** Every genome of the world, by genome number. */
  genomes?: GenomeSummary[];
  non_finite_count: number;
  paused: boolean;
  camera: Camera;
  render_style: RenderStyle;
  physics: Physics;
}

/** One genome of the running world. */
export interface GenomeSummary {
  slot: number;
  /** Live cells that run it. */
  cells: number;
  hash: string;
}

/** A genome as stored in a `genome.json` file (`WorldGenome` in sim-core). */
export interface GenomeFile {
  format_version?: number;
  rnn_hidden: number;
  rnn_fan_in: number;
  weights: number[];
}

/** Answer to `export_genome`. */
export interface GenomeMessage {
  type: "genome";
  slot: number;
  genome: GenomeFile;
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
  /** Number of the genome the cell runs. */
  genome?: number;
  /** The cell's persistent identity values. */
  identity?: number[];
}

export type ServerMessage = Telemetry | StatusMessage | CellInspect | GenomeMessage;

// --- Client -> server JSON --------------------------------------------------------------------

/** What to run: a checkpoint, an inline config (archive replays) or a preset, in that priority. */
export interface LoadJob {
  preset?: string;
  seed?: number;
  checkpoint_id?: string;
  config?: Record<string, unknown>;
  /** Shared WorldGenome JSON path (relative to archive folder) to load after world reset. */
  genome_id?: string;
  /** Optional hero upscale grid size and target population. */
  hero_grid_size?: number;
  hero_target_pop?: number;
  /** Neurons per cell of a `preset` world. */
  rnn_hidden?: number;
  /** Genomes of the new world (1 to 16). */
  num_genomes?: number;
}

/** Cuts an organism out of a checkpoint and transplants copies of it into a new, larger world. */
export interface BreedSpecimen {
  checkpoint_id: string;
  cx: number;
  cy: number;
  radius: number;
  copies?: number;
  hero_grid_size?: number;
  hero_target_pop?: number;
  warmup_ticks?: number;
}

export type ClientMessage =
  | { type: "frame_ack"; seq: number }
  | ({ type: "camera_set" } & Camera)
  | { type: "viewport_set"; width: number; height: number; target_fps: number; quality: number }
  | { type: "sim_control"; paused?: boolean; target_steps_per_sec?: number; step_once?: boolean }
  | ({ type: "render_style" } & Partial<RenderStyle>)
  | ({ type: "update_physics" } & Partial<Physics>)
  // Without `slot`, these two act on every genome.
  | { type: "reroll_genome"; seed?: number; slot?: number }
  | { type: "mutate_genome"; sigma?: number; frac?: number; slot?: number }
  | { type: "export_genome"; slot: number }
  | { type: "import_genome"; slot: number; genome: GenomeFile }
  | { type: "inject_genome"; slot: number }
  | ({ type: "load_job" } & LoadJob)
  | ({ type: "breed_specimen" } & BreedSpecimen)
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
