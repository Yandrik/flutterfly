// Wire protocol shared with `sim-server` (spec.md section 6).

export type RenderMode = "stained_glass" | "voronoi_dome" | "brightfield";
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
  | "corpse"
  // Materials worlds (materials_plan.md 8.9): ground minerals, crafted materials, value density,
  // and the material selected in the crafting tree (`RenderStyle.selected_material`).
  | "minerals"
  | "crafted"
  | "material_value"
  | "single_material";

/** Cell colouring (materials_plan.md 4.3, 8.9). `state` is the colouring of every world so far. */
export type CellColor =
  | "state"
  | "best_material"
  | "tier_held"
  | "exchange_role"
  | "can_craft_selected"
  | "enzyme_genotype";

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
  /** Absent from servers older than the materials view. */
  cell_color?: CellColor;
  /** Item id picked in the crafting tree; `null` clears it. */
  selected_material?: number | null;
  show_items?: boolean;
  handover_flashes?: boolean;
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
  ambient_energy: number;
  mutations_per_genome: number;
}

/**
 * `MaterialsConfig` (crates/sim-core/src/config.rs). Live fields are listed in `MaterialsLive`;
 * the rest change the crafting tree or the genome and apply with the next world (`load_job`).
 */
export interface MaterialsConfig extends MaterialsLive {
  enabled: boolean;
  /** Fixed accept/craft/burn/offer policy instead of network outputs. */
  auto: boolean;
  num_minerals: number;
  num_materials: number;
  /** `null` uses the world seed. */
  recipe_seed: number | null;
  /** Relative chances of 2-, 3- and 4-input recipes. */
  arity_probs: [number, number, number];
  /** Raw value factor of 2-, 3- and 4-input recipes. */
  arity_bonus: [number, number, number];
  a_max: number;
  max_tier: number;
  tier_bias: number;
  lock_max_bits: number;
  lock_inherit_share: number;
  lock_forbid: boolean;
  enzyme_founder_density: number;
}

/** Live materials settings (`update_materials`). */
export interface MaterialsLive {
  mineral_spawn_rate: number;
  deposit_count: number;
  /** Percent of the world width. */
  deposit_radius: number;
  craft_cost_base: number;
  energy_per_unit: number;
  max_stack: number;
  share_enabled: boolean;
  /** 0 = materials add energy, 1 = energy-neutral. */
  material_offset: number;
  offset_floor: number;
  enzyme_mutation_rate: number;
  enzyme_cost: number;
}

/** One mineral or material; `id` indexes `CraftingTree.items` and the telemetry arrays. */
export interface CraftingItem {
  id: number;
  name: string;
  /** `#rrggbb`. */
  color: string;
  kind: "mineral" | "material";
  /** 0 for minerals. */
  tier: number;
  /** 0 for minerals. */
  arity: number;
  /** Input ids, ascending. */
  inputs: number[];
  /** Effective value burning uses (1 for minerals, at most `a_max`). */
  a: number;
  a_raw: number;
  /** Crafting steps `ln(a_raw) / ln(1.1)`. */
  steps: number;
  /** Minerals: relative abundance in (0.25, 1]; materials: 0. */
  abundance: number;
  /** Minerals: number of veins; materials: 0. */
  deposits: number;
  /** Enzyme bits that must be on (bit i = gene i). */
  require: number;
  /** Enzyme bits that must be off. */
  forbid: number;
  /** Required bits not required by the highest-tier input. */
  new_genes: number;
}

export interface CraftingTreeSummary {
  num_minerals: number;
  num_materials: number;
  s_max: number;
  max_a_raw: number;
  a_max: number;
  deepest_tier: number;
  /** Effective `a` of a tier-1 2-input recipe. */
  first_step_bonus: number;
  unused_minerals: number;
}

export interface CraftingTree {
  recipe_seed: number;
  items: CraftingItem[];
  summary: CraftingTreeSummary;
}

/** Material economy per item id; sent only in worlds with materials. */
export interface MaterialsTelemetry {
  held: number[];
  ground: number[];
  crafted: number[];
  capable: number[];
  /** `null` while undiscovered. */
  first_tick: (number | null)[];
  crafts_per_tick: number;
  handovers_per_tick: number;
  handovers_kin_per_tick: number;
  material_energy_share: number;
  supply_factor: number;
  deepest_tier: number;
  discovered: number;
  /** Energy ledger of the last tick (materials_plan.md 8.10); absent until the engine fills it. */
  ledger?: EnergyLedger;
}

/** One tick of the `MaterialStats` ledger, in energy units. */
export interface EnergyLedger {
  field_injected: number;
  pellets_spawned: number;
  material_bonus: number;
  uptake: number;
  meals: number;
  predation: number;
  lysis: number;
  cost_basal: number;
  cost_enzyme: number;
  cost_motor: number;
  cost_emit: number;
  cost_adhesion: number;
  cost_divide: number;
  cost_craft: number;
  field_decay: number;
  pellet_decay: number;
}

/** Materials part of `cell_inspect` (materials_plan.md 8.10). */
export interface CellMaterialsInspect {
  /** The 4 slots in order; `null` = empty. */
  slots: ({ id: number; amount: number } | null)[];
  /** Bit i = enzyme gene i. */
  enzymes: number;
  /** > 0.25 accepting, < −0.25 offering. */
  exchange: number;
  selected_slot: number;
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
  roi_count: number;
  best_roi: ArchiveRoiSummary | null;
  thumb_url: string | null;
  best_crop_url: string | null;
  motion_strip_url: string | null;
  checkpoint_id: string | null;
  /** A second checkpoint from part-way through the run, at `mid_tick`. */
  mid_checkpoint_id?: string | null;
  mid_tick?: number | null;
  /** The whole world at the end of the run in high resolution. */
  hires_url?: string | null;
  config: Record<string, unknown>;
  /** Deepest tier crafted; null or absent for worlds without materials. */
  max_tier_crafted?: number | null;
  materials_discovered?: number | null;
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
  requires?: "food" | "food_oases" | "predation" | "adhesion" | "materials";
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
  } | null;
}

export interface VideoStatus {
  jobs: VideoJob[];
  videos: VideoEntry[];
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
  materials_config: MaterialsConfig;
  /** Absent without materials. */
  materials?: MaterialsTelemetry;
}

/**
 * Tree of the running world (`preview: false`, on connect, reset and checkpoint load; `tree: null`
 * without materials), or the answer to `preview_crafting_tree` (`preview: true`).
 */
export interface CraftingTreeMessage {
  type: "crafting_tree";
  preview: boolean;
  tree: CraftingTree | null;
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
  /** Absent without materials. */
  materials?: CellMaterialsInspect;
}

export type ServerMessage = Telemetry | CraftingTreeMessage | StatusMessage | CellInspect;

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
  /** Materials settings of a `preset` world; off when left out. */
  materials?: Partial<MaterialsConfig>;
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
  | ({ type: "update_materials" } & Partial<MaterialsLive>)
  /** `seed`: world seed used when `materials.recipe_seed` is null (default: the running world's). */
  | { type: "preview_crafting_tree"; materials: Partial<MaterialsConfig>; seed?: number | null }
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
