// Wire protocol shared with `sim-server` (spec.md section 6).

export type RenderMode = "stained_glass" | "voronoi_dome" | "brightfield" | "adhesion" | "stress";
export type FoodSpawn = "uniform" | "fixed" | "moving" | "relocating";
export type SensorFrame = "polarity" | "cartesian";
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
  chirality_scale: number;
  lenia_strength: number;
  oasis_power: number;
  food_particles: boolean;
  food_spawn_rate: number;
  food_background_rate: number;
  food_energy: number;
  replace_energy: boolean;
  food_spawn: FoodSpawn;
  food_oasis_count: number;
  food_oasis_radius: number;
  food_oasis_speed: number;
  food_oasis_lifetime: number;
  predation: boolean;
  predation_ratio: number;
  predation_efficiency: number;
  /** Cells stick by contact; takes the place of the Lenia pull. */
  adhesion: boolean;
  adhesion_strength: number;
  adhesion_base: number;
  adhesion_range: number;
  adhesion_repulsion: number;
  adhesion_polarity: number;
  cost_adhesion: number;
  contact_inhibition: number;
  /** Opposites attract on the third adhesion value. */
  adhesion_complement: boolean;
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
  /** How much of a coherent, persistent, structured body the best organism is. Absent in archives from before it. */
  lifeform_score?: number;
  lifeform_breakdown?: Record<string, unknown> | null;
  /** Entries whose DNA founded this run, and how it was combined. */
  dna_parents?: string[];
  dna_merge_op?: string | null;
  used_founder_bank?: boolean | null;
  initial_state_hash?: string | null;
  /** A tag on lifeforms: 0 for anything that fails as a lifeform. */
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
  /** Births and deaths per live cell and tick, averaged over the run's second half. Recorded only by the browser so far. */
  turnover?: number;
  /** Mean share of network weights that differ between two live cells at the end. Browser only so far. */
  genome_diversity?: number;
  /** Effective number of genome strains at the end. Browser only so far. */
  strains?: number;
  roi_count: number;
  best_roi: ArchiveRoiSummary | null;
  thumb_url: string | null;
  best_crop_url: string | null;
  /** Tags of the sweep that made this entry. Absent in archives from before them. */
  run_tags?: string[];
  motion_strip_url: string | null;
  checkpoint_id: string | null;
  /** A second checkpoint from part-way through the run, at `mid_tick`. */
  mid_checkpoint_id?: string | null;
  mid_tick?: number | null;
  /** Tissue metrics digest of the run (`sim-server tissue-metrics --summary`); reported, not scored. */
  tissue?: Record<string, number | string | null> | null;
  /** The whole world at the end of the run in high resolution. */
  hires_url?: string | null;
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
  genome_bank_path?: string | null;
  entries: ArchiveEntry[];
}

// --- Sweeps (`/api/sweep`) ---------------------------------------------------------------------

/** Weights of what a sweep optimizes; a preset name alone stands for that preset's weights. */
export interface ObjectiveSpec {
  name: string;
  lifeform?: number;
  butterfly?: number;
  organism?: number;
  oe?: number;
  oe_share?: number;
}

/** `steer.json` of the archive: read by a running sweep before each trial. `null` means default. */
export interface Steer {
  objective: ObjectiveSpec | null;
  /** Entries every mutation descends from, while any is listed. */
  parents: string[];
  /** Bonus on an entry's merit and selection score. */
  boost: Record<string, number>;
  /** Entries to retire. */
  ban: string[];
  /** Entries whose checkpoints are never deleted to make room. */
  keep: string[];
  explore_fraction: number | null;
  mutation_strength: number | null;
  /** Nutrient supply of new trials, 0 (almost none) to 100 (abundant). */
  resources: number | null;
  /** Trials ending outside this live population are not archived. */
  pop_min: number | null;
  pop_max: number | null;
  /** Live population to breed towards. */
  pop_goal: number | null;
}

export interface SweepRequest {
  trials: number;
  gpus: number[];
  workers_per_gpu: number;
  fast: boolean;
  world: string | null;
  /** A custom world size, instead of `world`. */
  size?: WorldSize | null;
  pause_live: boolean;
  /** Where cells get energy; none keeps the dissolved field alone. */
  energy?: EnergySource;
  /** Search ranges that differ from the defaults of `search_ranges.json`. */
  ranges?: Record<string, SearchRange>;
  /** Ticks per trial, instead of `fast`. */
  ticks?: number;
  /** Hidden neurons per cell; none uses the network of the server's live worlds. */
  neurons?: number;
  /** Entries that keep their full checkpoints. */
  max_checkpoints?: number;
  /** Edge of the final high-resolution image of each trial, 0 for none. */
  final_image_size?: number;
  /** Share of the run after which a second checkpoint is kept, 0 for none. */
  mid_checkpoint?: number;
  /** Tags given to every entry the sweep adds. */
  tags?: string[];
}

export interface WorldSize {
  grid_size: number;
  min_target_pop: number;
  max_target_pop: number;
  /** Fixed cell slots; null sizes them to each trial's target population. */
  max_cells: number | null;
}

/** A world size preset of `run_eval.sh`. */
export interface WorldPreset {
  name: string;
  grid_size: number;
  target_pop: number;
}

export type EnergySource = "fields" | "food" | "mix";
export type ChoiceValue = string | number | boolean;
/** `[low, high]`, chirality also `[low, high, zero_share]`, or the allowed options of a choice. */
export type SearchRange = number[] | ChoiceValue[];

/** One searched lever of `search_ranges.json` (`/api/sweep/space`). */
export interface RangeSpec {
  key: string;
  label: string;
  group: string;
  kind: "linear" | "log" | "int" | "int_log" | "choice" | "chirality" | "scale";
  requires?: "food" | "food_oases" | "predation" | "adhesion";
  options?: { value: ChoiceValue; label: string; weight: number }[];
  default: SearchRange;
  limits?: [number, number];
  digits?: number;
  zero_share?: number;
}

export interface SweepProgress {
  state: "running" | "finished" | "interrupted" | "failed";
  started_unix_ms: number;
  updated_unix_ms: number;
  trials: number;
  started: number;
  finished: number;
  failed: number;
  out_of_range?: number;
  objective?: ObjectiveSpec;
  /** Tags the sweep gives every entry it adds. */
  run_tags?: string[];
  running: { exp_id: string; gpu: number; generation: number; parent_exp_id: string | null }[];
}

export interface SweepStatus {
  /** Whether this server can start sweeps at all. */
  available: boolean;
  running: boolean;
  /** A sweep started from a terminal is writing to this archive. */
  external: boolean;
  stopping: boolean;
  started_unix_ms: number | null;
  exit_code: number | null;
  ended: boolean;
  request: SweepRequest | null;
  progress: SweepProgress | null;
  steer: Partial<Steer>;
  gpus: { index: number; name: string; live: boolean }[];
  /** Neurons per cell a sweep uses unless it asks for another size. */
  neurons?: number;
  worlds: WorldPreset[];
  log: string[];
}

// --- Videos (`/api/videos`) --------------------------------------------------------------------

export type VideoQuality = "compact" | "high" | "master";

export type VideoStart = "now" | "run_start" | "fork_point";
/** `separate` renders two synchronized full-resolution files. */
export type VideoWorld = "main" | "fork" | "side_by_side" | "separate";

export interface VideoOverlays {
  labels: boolean;
  tick: boolean;
  population: boolean;
  graph: boolean;
  highlight: boolean;
  caption: boolean;
}

export interface VideoRequest {
  gpu_id: number;
  /** From tick 0 of the run, or the checkpoint it was loaded from, instead of now. */
  from_start: boolean;
  width: number;
  height: number;
  fps: number;
  seconds: number;
  ticks_per_frame: number;
  quality: VideoQuality;
  follow: boolean;
  /** Overrides `from_start` when present. */
  start?: VideoStart;
  world?: VideoWorld;
  /** Server defaults when left out: on for comparisons, off for single worlds. */
  overlays?: VideoOverlays;
  /** Which world the follow camera tracks; both share it. */
  follow_world?: World;
}

export interface VideoJob {
  id: number;
  gpu_id: number;
  label: string;
  state: "queued" | "rendering" | "cancelling" | "failed";
  frame: number;
  frames: number;
  elapsed_s: number;
  error: string | null;
}

export interface VideoEntry {
  name: string;
  bytes: number;
  created_unix_ms: number;
  /** Missing for files that were not rendered here. */
  info: {
    preset_name: string;
    seed: number;
    width: number;
    height: number;
    fps: number;
    seconds: number;
    start_tick: number;
    end_tick: number;
    /** Which worlds the file shows, as the server words it: "original", "altered", "side by side". */
    world?: string | null;
    description?: string | null;
    fork_tick?: number | null;
    /** The other file of a `separate` pair. */
    pair?: string | null;
  } | null;
}

export interface VideoStatus {
  jobs: VideoJob[];
  videos: VideoEntry[];
}

// --- Butterfly experiments ---------------------------------------------------------------------

export type World = "main" | "fork";
export type ForkView = "both" | "original" | "altered";
export type Keep = "original" | "altered" | "fork_point";

/** The cell an intervention targets, as it was seen; stale ones are rejected. */
export interface Target {
  tick: number;
  slot: number;
  cell_id: number;
}

export type WeightChoice = { kind: "thrust" } | { kind: "random"; seed: number } | { kind: "index"; index: number };

/** Distances are in cell diameters, `move` is in world coordinates, angles counter-clockwise. */
export type Intervention =
  | { kind: "nudge"; dx: number; dy: number }
  | { kind: "move"; to: [number, number] }
  | { kind: "rotate"; degrees: number }
  | { kind: "mutate_weight"; choice: WeightChoice; delta: number }
  | { kind: "mutate_adhesion"; channel: 0 | 1 | 2 | 3; delta: number }
  | { kind: "kill" }
  | { kind: "clone"; dx: number; dy: number };

export type Change =
  | { kind: "moved"; from: [number, number]; to: [number, number] }
  | { kind: "rotated"; from: [number, number]; to: [number, number] }
  | { kind: "weight"; index: number; before: number; after: number }
  | { kind: "removed" }
  | { kind: "added"; slot: number; id: number; pos: [number, number] };

export interface InterventionRecord {
  tick: number;
  slot: number;
  cell_id: number;
  position: [number, number];
  action: Intervention;
  change: Change;
}

export interface PopulationSample {
  tick: number;
  main: number;
  fork: number;
}

export interface ExperimentTelemetry {
  /** Changes with every new experiment and replay. */
  id: number;
  fork_tick: number;
  elapsed: number;
  main_pop: number;
  fork_pop: number;
  description: string;
  record: InterventionRecord;
  view: ForkView;
  max_cells: number;
  capacity_warning: boolean;
  history_len: number;
}

/** `GET /api/experiments`. */
export type TryKind = "nudge" | "move" | "rotate" | "weight" | "adhesion" | "kill" | "clone";

export interface TriesRequest {
  /** The GPU whose live world is forked. */
  gpu_id: number;
  /** The GPUs the tries run on (default: gpu_id). */
  gpus?: number[];
  tries: number;
  samples: number[];
  kinds?: TryKind[];
  workers_per_gpu: number;
  seed?: number;
  pause_live: boolean;
  name?: string;
}

export interface TriesContinue {
  gpu_id: number;
  gpus?: number[];
  tries: number;
  workers_per_gpu: number;
  pause_live: boolean;
}

export interface TriesRun {
  id: string;
  preset_name: string | null;
  fork_tick: number | null;
  fork_live: number | null;
  tries: number;
  done: number;
  samples: number[];
  kinds: TryKind[];
  created_unix_ms: number;
  state: "starting" | "running" | "stopping" | "stopped" | "done" | "failed";
  message: string | null;
  tries_per_min: number | null;
  eta_s: number | null;
  /** GPUs of the running run. */
  gpus: number[];
  warnings: string[];
}

export interface TriesGpu {
  index: number;
  name: string;
  /** It runs a live world, which a run can pause. */
  live: boolean;
}

export interface TriesList {
  runs: TriesRun[];
  gpus: TriesGpu[];
}

export interface TryResult {
  index: number;
  kind: TryKind;
  description: string;
  /** Regional density difference at the last measuring point; null when the change was impossible. */
  score: number | null;
  population_delta: number;
  absorbed_at: number | null;
  extinct_at: number | null;
  capacity_limited: boolean;
  skipped: string | null;
}

export interface TriesKindStats {
  kind: TryKind;
  count: number;
  mean_score: number;
  median_score: number;
  max_score: number;
  absorbed: number;
  extinct: number;
}

export interface TriesDetail {
  run: TriesRun;
  results: TryResult[];
  by_kind: TriesKindStats[];
}

export interface ExperimentListEntry {
  id: string;
  preset_name: string;
  fork_tick: number;
  elapsed: number;
  description: string;
  saved_unix_ms: number;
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
  kills: number;
  pellets_eaten: number;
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
  rewind_tick: number | null;
  camera: Camera;
  render_style: RenderStyle;
  physics: Physics;
  /** Present while two worlds run side by side. */
  experiment?: ExperimentTelemetry | null;
}

export interface StatusMessage {
  type: "status";
  ok: boolean;
  message: string;
}

export interface CellInspect {
  type: "cell_inspect";
  slot_id: number;
  cell_id: number;
  /** Tick the cell was read at. */
  tick: number;
  world: World;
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

export interface ForkPreviewReply {
  type: "fork_preview";
  ok: boolean;
  record: InterventionRecord | null;
  description: string;
}

export interface ForkHistoryReply {
  type: "fork_history";
  id: number;
  fork_tick: number;
  samples: PopulationSample[];
}

export type ServerMessage = Telemetry | StatusMessage | CellInspect | ForkPreviewReply | ForkHistoryReply;

// --- Client -> server JSON --------------------------------------------------------------------

/** What to run: a checkpoint, an inline config (archive replays) or a preset, in that priority. */
export interface LoadJob {
  preset?: string;
  seed?: number;
  checkpoint_id?: string;
  config?: Record<string, unknown>;
  /** Genome bank in the archive folder that seeds the founders of a `preset` or `config` world. */
  genome_bank_id?: string;
  initial_state_hash?: string;
  /** Neurons per cell of a `preset` world. */
  rnn_hidden?: number;
  /** Physics of a `preset` world; the preset's own values when left out. */
  physics?: Physics;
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
  | { type: "rewind" }
  | { type: "sim_control"; paused?: boolean; target_steps_per_sec?: number; step_once?: boolean }
  | ({ type: "render_style" } & Partial<RenderStyle>)
  | ({ type: "update_physics" } & Partial<Physics>)
  | ({ type: "load_job" } & LoadJob)
  | ({ type: "breed_specimen" } & BreedSpecimen)
  | { type: "save_checkpoint"; name?: string }
  | { type: "inspect_pixel"; px: number; py: number }
  | { type: "fork_preview"; target: Target; intervention: Intervention }
  | { type: "fork_create"; target: Target; intervention: Intervention }
  | { type: "fork_replay" }
  | { type: "fork_end"; keep: Keep }
  | { type: "fork_view"; view: ForkView }
  | { type: "fork_history" }
  | { type: "fork_save"; name?: string }
  | { type: "fork_load"; id: string }
  | { type: "fork_open_try"; run: string; index: number };

// --- Binary frames ----------------------------------------------------------------------------

export const FRAME_MAGIC = 0x52464c46; // "FLFR", little-endian
export const FRAME_HEADER_BYTES = 20;
const LEGACY_HEADER_BYTES = 16;
/** The first two bytes of every JPEG, read as a little-endian u16. */
const JPEG_SOI = 0xd8ff;

/** 0: the world (or the original), 1: only the altered world, 2: original left, altered right. */
export type FrameLayout = 0 | 1 | 2;

export interface FrameHeader {
  tick: number;
  seq: number;
  width: number;
  height: number;
  layout: FrameLayout;
  /** 0: the payload is one JPEG. Otherwise that many JPEG strips, stacked top to bottom. */
  strips: number;
  /** Where the payload starts. */
  bytes: number;
}

/** Returns null when the buffer is not a FLFR frame. Also reads the older 16-byte header. */
export function parseFrameHeader(buf: ArrayBuffer): FrameHeader | null {
  if (buf.byteLength <= LEGACY_HEADER_BYTES + 2) return null;
  const view = new DataView(buf);
  if (view.getUint32(0, true) !== FRAME_MAGIC) return null;
  const legacy = view.getUint16(LEGACY_HEADER_BYTES, true) === JPEG_SOI;
  if (!legacy && buf.byteLength <= FRAME_HEADER_BYTES) return null;
  // Bytes 16-19: layout, strips, reserved (once a u32 layout, which reads the same).
  const layout = legacy ? 0 : view.getUint8(16);
  return {
    tick: view.getUint32(4, true),
    seq: view.getUint32(8, true),
    width: view.getUint16(12, true),
    height: view.getUint16(14, true),
    layout: layout === 1 || layout === 2 ? layout : 0,
    strips: legacy ? 0 : view.getUint8(17),
    bytes: legacy ? LEGACY_HEADER_BYTES : FRAME_HEADER_BYTES,
  };
}
