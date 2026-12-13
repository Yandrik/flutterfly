import { Segmented, Select, Slider, Toggle, fillSelect } from "./controls";
import { MaterialsSection } from "./drawer-materials";
import { FIELD_OPTIONS, MATERIAL_FIELDS } from "./field";
import type { MaterialsState } from "./materials";
import type { LinkState } from "./connection";
import type {
  CellColor,
  CheckpointInfo,
  ClientMessage,
  CraftingTree,
  FieldView,
  GpuInfo,
  LoadJob,
  MaterialsConfig,
  Physics,
  PresetInfo,
  RenderMode,
  RenderStyle,
  SensorFrame,
  Telemetry,
} from "./protocol";
import { FORMATS, FRAME_RATES, QUALITY_MAX, QUALITY_MIN, RESOLUTIONS, type StreamControl } from "./stream";
import { clamp, fmtCompact, fmtFixed, fmtInt, h, setText, throttle } from "./util";
import type { VideoPanel } from "./videos";

export const MAX_STEPS = 512;

export interface DrawerActions {
  send(msg: ClientMessage): void;
  selectGpu(id: number): void;
  loadJob(job: LoadJob): void;
  saveCheckpoint(name: string | undefined): void;
  refreshCheckpoints(): void;
  enterCinema(): void;
  /** Opens the crafting tree panel. */
  openTree(): void;
}

const CELL_COLORS = [
  ["state", "State"],
  ["best_material", "Best held material"],
  ["tier_held", "Tier held"],
  ["exchange_role", "Exchange role"],
  ["can_craft_selected", "Can craft selected material"],
  ["enzyme_genotype", "Enzyme genotype"],
] as const satisfies readonly (readonly [CellColor, string])[];

type NumericKey<T> = { [K in keyof T]-?: T[K] extends number ? K : never }[keyof T];

// Ranges match the native sim-viewer sliders. [key, label, min, max, step, decimals]
type Spec<K> = readonly [key: K, label: string, min: number, max: number, step: number, digits: number];

const CONTOUR_SPECS: Spec<NumericKey<RenderStyle>>[] = [
  ["contour_opacity", "Contour opacity", 0, 1.5, 0.01, 2],
  ["contour_freq", "Contour frequency", 0.5, 8, 0.05, 2],
];
const STYLE_SPECS: Spec<NumericKey<RenderStyle>>[] = [
  ["exposure", "Exposure", 0.2, 3.5, 0.01, 2],
  ["bloom_strength", "Bloom", 0, 1.2, 0.01, 2],
  ["splat_radius_cells", "Splat radius", 0.8, 6, 0.05, 2],
  ["bokeh_gamma", "Bokeh gamma", 0.5, 4, 0.05, 2],
  ["seam_strength", "1px seam", 0, 1, 0.01, 2],
  ["macro_gain", "Macro gain", 0.1, 4, 0.05, 2],
];
const PHYSICS_SPECS: Spec<NumericKey<Physics>>[] = [
  ["motor_strength", "Motor strength", 0, 1, 0.005, 3],
  ["chirality_scale", "Chirality", 0, 1, 0.005, 3],
  ["lenia_strength", "Lenia density", 0, 1.5, 0.01, 2],
  ["oasis_power", "Oasis power", 0, 1, 0.005, 3],
  ["ambient_energy", "Ambient energy", 0, 0.03, 0.0001, 4],
  ["mutations_per_genome", "Mutations / genome", 0, 3, 0.05, 2],
];

const ADHESION_KEYS = [
  "adhesion_strength",
  "adhesion_base",
  "adhesion_range",
  "adhesion_repulsion",
  "adhesion_polarity",
  "cost_adhesion",
  "contact_inhibition",
] as const;

// Shown until the first telemetry arrives (RenderConfig / SimConfig defaults in sim-core).
const DEFAULT_STYLE: RenderStyle = {
  mode: "stained_glass",
  contours_enabled: true,
  contour_opacity: 0.38,
  contour_freq: 1.85,
  bloom_strength: 0.32,
  exposure: 1.15,
  splat_radius_cells: 2.6,
  bokeh_gamma: 1.85,
  seam_strength: 0.85,
  macro_gain: 0.95,
  field_view: "off",
  field_opacity: 0.55,
  field_auto_range: true,
  field_range: 1,
  cell_color: "state",
  selected_material: null,
  show_items: true,
  handover_flashes: false,
};
/** How long a local pick in the tree wins over the server's echo. */
const SELECT_HOLD_MS = 900;
const DEFAULT_PHYSICS: Physics = {
  sensor_frame: "polarity",
  motor_strength: 0.28,
  chirality_scale: 0,
  lenia_strength: 0.34,
  oasis_power: 0.08,
  food_particles: false,
  food_spawn_rate: 0.002,
  food_background_rate: 0.00002,
  food_energy: 1.5,
  replace_energy: false,
  food_spawn: "uniform",
  food_oasis_count: 4,
  food_oasis_radius: 12,
  food_oasis_speed: 0.1,
  food_oasis_lifetime: 1200,
  predation: false,
  predation_ratio: 1.5,
  predation_efficiency: 0.7,
  adhesion: false,
  adhesion_strength: 0.3,
  adhesion_base: 0.25,
  adhesion_range: 1.5,
  adhesion_repulsion: 2,
  adhesion_polarity: 1,
  cost_adhesion: 0.0005,
  contact_inhibition: 2,
  ambient_energy: 0.0035,
  mutations_per_genome: 0.6,
};

/** Network sizes the engine accepts: multiples of 8 (crates/sim-core/src/rnn.rs). */
const NEURON_STEP = 8;
const MAX_NEURONS = 256;
/** Other neurons each neuron listens to, unless the server runs with `--dense`. */
const DEFAULT_FAN_IN = 32;
/** Genomes live in two GPU buffers of at most 2 GiB each. */
const MAX_GENOME_BYTES = 2 * 2 ** 31;

const RENDER_MODES = [
  ["stained_glass", "Stained Glass"],
  ["voronoi_dome", "Voronoi Dome"],
  ["brightfield", "Brightfield"],
] as const satisfies readonly (readonly [RenderMode, string])[];

/** Right-hand control drawer. Every control mirrors telemetry and sends partial updates. */
export class Drawer {
  readonly mode: Segmented<RenderMode>;
  readonly contours: Toggle;
  private readonly field: Select<FieldView>;
  private readonly fieldOpacity: Slider;
  private readonly fieldAuto: Toggle;
  private readonly fieldRange: Slider;
  /** Settings that only matter while a field is shown. */
  private readonly fieldOptions = h("div", { class: "subgroup" });
  /** Field that `toggleField` brings back. */
  private lastField: FieldView = "m0";
  readonly steps: Slider;
  private readonly materialsSection: MaterialsSection;
  private readonly cellColor: Select<CellColor>;
  private readonly showItems: Toggle;
  private readonly flashes: Toggle;
  /** View settings that only exist in worlds with materials. */
  private readonly materialsView = h("div", { class: "subgroup" });
  private readonly selectedNote = h("p", { class: "note" });
  private materialsWorld = false;
  private selectHeldUntil = 0;
  private paused = false;
  private pausedHeldUntil = 0;

  private readonly gpuPills = h("div", { class: "pills", role: "group", "aria-label": "GPU" });
  private readonly gpuDetail = h("p", { class: "note" }, "Waiting for the GPU list…");
  private readonly rewindButton = h("button", { type: "button" }, "Rewind");
  private readonly playButton = h("button", { type: "button", class: "primary" }, "Pause");
  /** Everything that needs a live stream. */
  private readonly live: HTMLFieldSetElement[] = [];
  private readonly styleSliders = new Map<NumericKey<RenderStyle>, Slider>();
  private readonly particles = new Toggle("Food particles", false, (food_particles) =>
    this.setPhysics({ food_particles }));
  private readonly replaceEnergy = new Toggle("Replace field energy", false, (replace_energy) => {
    this.paintFeeding();
    this.setPhysics({ replace_energy });
  });
  private readonly foodSpawn = new Select<Physics["food_spawn"]>(
    "Pellet distribution",
    [["uniform", "Uniform"], ["fixed", "Fixed oases"], ["moving", "Moving oases"],
      ["relocating", "Fade and relocate"]],
    "uniform",
    (food_spawn) => {
      this.paintFeeding();
      this.setPhysics({ food_spawn });
    },
  );
  private readonly energyNote = h("p", { class: "note" },
    "Field uptake is off. Cells need pellets or prey to replenish energy.");

  private readonly predation = new Toggle("Predation", false, (predation) =>
    this.setPhysics({ predation }));
  private readonly adhesion = new Toggle("Contact adhesion", false, (adhesion) => {
    this.setPhysics({ adhesion });
    this.paintAdhesion();
  });
  private readonly physicsSliders = new Map<NumericKey<Physics>, Slider>();
  private readonly sensor: Segmented<SensorFrame>;
  private readonly quality: Slider;

  private readonly preset = h("select", { id: "preset" });
  private readonly presetDetail = h("p", { class: "note" });
  private readonly neurons = new Slider({
    label: "Neurons per cell",
    min: NEURON_STEP,
    max: MAX_NEURONS,
    step: NEURON_STEP,
    value: NEURON_STEP,
    format: String,
    onInput: () => {
      this.jobTouched = true;
      this.paintNeurons();
    },
  });
  private dense = false;
  private readonly neuronsDetail = h("p", { class: "note" });
  private readonly seed = h("input", { id: "seed", type: "number", min: 0, step: 1, value: "42" });
  private readonly checkpoint = h("select", { id: "checkpoint" });
  private readonly checkpointDetail = h("p", { class: "note" });
  private readonly checkpointName = h("input", {
    id: "checkpoint-name",
    type: "text",
    placeholder: "Name (optional)",
    maxLength: 80,
    autocomplete: "off",
    "aria-label": "Checkpoint name",
  });
  private readonly loadButton = h("button", { type: "button" }, "Load Checkpoint");
  private presets: PresetInfo[] = [];
  private checkpoints: CheckpointInfo[] = [];
  private jobTouched = false;
  private runningPreset = "";

  private stylePatch: Partial<RenderStyle> = {};
  private physicsPatch: Partial<Physics> = {};
  /** Physics the server last reported, carried over when a new seed is launched. */
  private livePhysics: Physics | null = null;
  private readonly pushStyle = throttle(() => {
    this.actions.send({ type: "render_style", ...this.stylePatch });
    this.stylePatch = {};
  }, 60);
  private readonly pushPhysics = throttle(() => {
    this.actions.send({ type: "update_physics", ...this.physicsPatch });
    this.physicsPatch = {};
  }, 60);

  constructor(
    private readonly root: HTMLElement,
    private readonly actions: DrawerActions,
    private readonly stream: StreamControl,
    private readonly videos: VideoPanel,
    private readonly materials: MaterialsState,
  ) {
    this.materialsSection = new MaterialsSection({
      send: (msg) => actions.send(msg),
      restart: (m) => this.launch(m),
      openTree: () => actions.openTree(),
    });
    this.cellColor = new Select<CellColor>("Cell colouring", CELL_COLORS, "state", (cell_color) => {
      this.paintMaterialsView();
      this.setStyle({ cell_color });
    });
    this.showItems = new Toggle("Draw minerals and materials", true, (show_items) => this.setStyle({ show_items }));
    this.flashes = new Toggle("Hand-over flashes", false, (handover_flashes) => this.setStyle({ handover_flashes }));
    this.materialsView.append(this.cellColor.el, this.selectedNote, this.showItems.el, this.flashes.el);
    materials.listen({
      onSelect: (id) => {
        this.selectHeldUntil = performance.now() + SELECT_HOLD_MS;
        this.setStyle({ selected_material: id });
        this.paintMaterialsView();
      },
      onTree: (graph) => {
        this.materialsSection.setTree(graph?.tree ?? null);
        this.paintMaterialsView();
      },
    });
    const pushSteps = throttle((v: number) => {
      actions.send({ type: "sim_control", target_steps_per_sec: v });
    }, 60);
    this.steps = new Slider({
      label: "Target steps/s",
      min: 0,
      max: Math.log2(MAX_STEPS),
      step: 1,
      value: 60,
      format: (v) => fmtFixed(v, v < 1 ? 2 : 0),
      toPosition: (v) => Math.log2(Math.max(v, 1)),
      fromPosition: (p) => 2 ** p,
      onInput: pushSteps,
    });
    this.mode = new Segmented("Render mode", RENDER_MODES, DEFAULT_STYLE.mode, (mode) =>
      this.setStyle({ mode }),
    );
    this.contours = new Toggle("Field contours", DEFAULT_STYLE.contours_enabled, (on) =>
      this.setStyle({ contours_enabled: on }),
    );
    this.field = new Select("Field heatmap", FIELD_OPTIONS, DEFAULT_STYLE.field_view, (field_view) => {
      this.paintField();
      this.setStyle({ field_view });
    });
    this.fieldOpacity = new Slider({
      label: "Field opacity",
      min: 0,
      max: 1,
      step: 0.01,
      value: DEFAULT_STYLE.field_opacity,
      onInput: (field_opacity) => this.setStyle({ field_opacity }),
    });
    this.fieldAuto = new Toggle("Auto range", DEFAULT_STYLE.field_auto_range, (field_auto_range) => {
      this.paintField();
      this.setStyle({ field_auto_range });
    });
    this.fieldRange = new Slider({
      label: "Field range",
      min: -2,
      max: 2.5,
      step: 0.01,
      value: DEFAULT_STYLE.field_range,
      format: (v) => fmtFixed(v, v < 1 ? 3 : v < 10 ? 2 : 1),
      toPosition: (v) => Math.log10(Math.max(v, 0.01)),
      fromPosition: (p) => 10 ** p,
      onInput: (field_range) => this.setStyle({ field_range }),
    });
    this.fieldOptions.append(
      this.fieldOpacity.el,
      this.fieldAuto.el,
      this.fieldRange.el,
      h("p", { class: "note" }, "Turn off Auto range to hold the scale and compare over time. Contours are hidden while a field is shown."),
    );
    this.paintField();
    this.sensor = new Segmented<SensorFrame>(
      "Sensor frame",
      [
        ["polarity", "Polarity"],
        ["cartesian", "Cartesian"],
      ],
      DEFAULT_PHYSICS.sensor_frame,
      (sensor_frame) => this.setPhysics({ sensor_frame }),
    );
    this.quality = new Slider({
      label: "JPEG quality",
      min: QUALITY_MIN,
      max: QUALITY_MAX,
      step: 1,
      value: stream.settings.quality,
      format: (v) => v.toFixed(0),
      onInput: (quality) => stream.update({ quality }),
    });

    const cinema = h(
      "button",
      { type: "button", class: "cinema-button", title: "Hide every overlay (K)" },
      "Cinema Mode",
      h("kbd", {}, "K"),
    );
    cinema.addEventListener("click", () => actions.enterCinema());

    root.append(
      this.section("GPU", false, this.gpuPills, this.gpuDetail),
      this.playback(),
      this.streamSection(),
      this.visualization(),
      this.section("Video", true, ...videos.order),
      videos.list,
      this.section(
        "Physics",
        true,
        this.sensor.el,
        ...PHYSICS_SPECS.map((spec) => this.physicsSlider(spec)),
      ),
      this.section(
        "Feeding",
        true,
        this.particles.el,
        this.replaceEnergy.el,
        this.energyNote,
        this.foodSpawn.el,
        this.physicsSlider(["food_background_rate", "Background / tick", 0, 0.002, 0.00001, 5]),
        this.physicsSlider(["food_oasis_count", "Oases", 1, 8, 1, 0]),
        this.physicsSlider(["food_oasis_radius", "Radius (% of width)", 2, 50, 1, 0]),
        this.physicsSlider(["food_oasis_speed", "Speed (texels/tick)", 0, 2, 0.01, 2]),
        this.physicsSlider(["food_oasis_lifetime", "Lifetime (ticks)", 50, 10000, 50, 0]),
        this.physicsSlider(["food_spawn_rate", "Spawn chance / tick", 0, 0.01, 0.0001, 4]),
        this.physicsSlider(["food_energy", "Energy per pellet", 0.1, 5, 0.1, 1]),
        this.predation.el,
        this.physicsSlider(["predation_ratio", "Required energy ratio", 1.01, 4, 0.01, 2]),
        this.physicsSlider(["predation_efficiency", "Energy retained", 0, 1, 0.01, 2]),
        h("p", { class: "note" }, "Energy applies to new pellets. Cells can eat other lineages on contact."),
        this.resetButton(),
      ),
      this.section("Materials", true, ...this.materialsSection.children),
      this.section(
        "Adhesion",
        true,
        this.adhesion.el,
        this.physicsSlider(["adhesion_strength", "Strongest pull", 0, 2, 0.01, 2]),
        this.physicsSlider(["adhesion_base", "Stickiness of every pair", -1, 1, 0.01, 2]),
        this.physicsSlider(["adhesion_range", "Reach (cell diameters)", 1.1, 2, 0.01, 2]),
        this.physicsSlider(["adhesion_repulsion", "Contact stiffness", 0.1, 8, 0.1, 1]),
        this.physicsSlider(["adhesion_polarity", "Poles vs sides", 0, 1, 0.01, 2]),
        this.physicsSlider(["cost_adhesion", "Energy cost", 0, 0.01, 0.0001, 4]),
        this.physicsSlider(["contact_inhibition", "Contact inhibition", 0, 16, 0.1, 1]),
        h("p", { class: "note" },
          "Cells hold on to the neighbours they touch, as their networks decide. Takes the place of Lenia."),
      ),
      this.world(),
      this.checkpointSection(),
      cinema,
      shortcuts(),
    );
    this.paintFeeding();
    this.paintAdhesion();
    this.paintMaterialsView();
    this.setLink("idle");
  }

  // --- State in ---------------------------------------------------------------------------------

  setLink(state: LinkState): void {
    for (const fieldset of this.live) fieldset.disabled = state !== "open";
    const selected = this.gpuPills.querySelector<HTMLElement>('[aria-pressed="true"] .dot');
    if (selected) selected.dataset.state = state;
  }

  setGpus(gpus: GpuInfo[], selected: number | null, link: LinkState): void {
    // Keyboard focus would be lost on every poll if the pills were rebuilt unconditionally.
    const key = gpus.map((g) => g.gpu_id).join();
    if (this.gpuPills.dataset.key !== key) {
      this.gpuPills.dataset.key = key;
      this.gpuPills.replaceChildren(
        ...gpus.map((g) => {
          const pill = h(
            "button",
            { type: "button", "data-gpu": g.gpu_id },
            h("span", { class: "dot", "aria-hidden": "true" }),
            `GPU ${g.gpu_id}`,
          );
          pill.addEventListener("click", () => this.actions.selectGpu(g.gpu_id));
          return pill;
        }),
      );
    }
    for (const g of gpus) {
      const pill = this.gpuPills.querySelector<HTMLElement>(`[data-gpu="${g.gpu_id}"]`);
      const dot = pill?.querySelector<HTMLElement>(".dot");
      if (!pill || !dot) continue;
      const active = g.gpu_id === selected;
      pill.setAttribute("aria-pressed", String(active));
      dot.dataset.state = active ? link : g.paused ? "available-paused" : "available";
      pill.title = `${g.name} · ${g.backend} · ${g.preset_name}${g.paused ? " · paused" : ""}`;
    }
    const current = gpus.find((g) => g.gpu_id === selected);
    if (current) {
      const viewers = `${current.active_viewers} viewer${current.active_viewers === 1 ? "" : "s"}`;
      setText(this.gpuDetail, `${current.name} · ${current.backend} · ${current.driver} · ${viewers}`);
    }
  }

  setGpuError(message: string): void {
    setText(this.gpuDetail, message);
  }

  /** On a new stream or job, take its preset and seed as the starting point again. */
  adoptJob(): void {
    this.rewindButton.disabled = true;
    this.jobTouched = false;
    this.runningPreset = "";
    this.neurons.release();
    this.materialsSection.adoptJob();
  }

  /** Answer to `preview_crafting_tree`. */
  setTreePreview(tree: CraftingTree | null): void {
    this.materialsSection.setPreview(tree);
  }

  /** Heatmap and cell colouring follow material `id`. */
  showOnMap(id: number): void {
    this.materials.select(id);
    this.field.commit("single_material");
    this.cellColor.commit("can_craft_selected");
  }

  setTelemetry(t: Telemetry): void {
    if (performance.now() > this.pausedHeldUntil && this.paused !== t.paused) {
      this.paused = t.paused;
      this.paintPlay();
    }
    this.rewindButton.disabled = t.rewind_tick == null;
    this.rewindButton.title = t.rewind_tick == null
      ? "No earlier snapshot"
      : `Pause at tick ${t.rewind_tick} (,)`;
    this.videos.setTelemetry(t);
    this.steps.sync(t.target_steps_per_sec);
    if (this.stream.settings.autoQuality) this.quality.sync(this.stream.settings.quality);

    this.mode.sync(t.render_style.mode);
    this.contours.sync(t.render_style.contours_enabled);
    for (const [key, slider] of this.styleSliders) slider.sync(t.render_style[key]);
    this.field.sync(t.render_style.field_view);
    this.fieldOpacity.sync(t.render_style.field_opacity);
    this.fieldAuto.sync(t.render_style.field_auto_range);
    this.fieldRange.sync(t.render_style.field_range);
    this.paintField();
    const rs = t.render_style;
    if (rs.cell_color !== undefined) this.cellColor.sync(rs.cell_color);
    if (rs.show_items !== undefined) this.showItems.sync(rs.show_items);
    if (rs.handover_flashes !== undefined) this.flashes.sync(rs.handover_flashes);
    // Another viewer may pick a material; a local pick wins for a moment.
    if (rs.selected_material !== undefined && performance.now() > this.selectHeldUntil && rs.selected_material !== this.materials.selected) {
      if (rs.selected_material === null || this.materials.graph?.item(rs.selected_material)) {
        this.materials.select(rs.selected_material);
      }
    }
    this.materialsSection.setTelemetry(t);
    if (this.materialsWorld !== t.materials_config.enabled) {
      this.materialsWorld = t.materials_config.enabled;
      this.paintMaterialsView();
    }
    this.livePhysics = t.physics;
    this.particles.sync(t.physics.food_particles);
    this.replaceEnergy.sync(t.physics.replace_energy);
    this.foodSpawn.sync(t.physics.food_spawn);
    this.paintFeeding();
    this.predation.sync(t.physics.predation);
    this.adhesion.sync(t.physics.adhesion);
    this.paintAdhesion();
    this.sensor.sync(t.physics.sensor_frame);
    for (const [key, slider] of this.physicsSliders) slider.sync(t.physics[key]);

    if (t.rnn_dense !== this.dense) {
      this.dense = t.rnn_dense;
      this.paintNeurons();
    }
    const job = `${t.preset_name}/${t.seed}/${t.rnn_hidden}`;
    if (!this.jobTouched && job !== this.runningPreset && this.presets.length) {
      this.runningPreset = job;
      const match = this.presets.find(
        (p) => p.id === t.preset_name || p.config["preset_name"] === t.preset_name,
      );
      if (match) this.preset.value = match.id;
      this.seed.value = String(t.seed);
      this.neurons.sync(t.rnn_hidden);
      this.paintPreset();
    }
  }

  get hasPresets(): boolean {
    return this.presets.length > 0;
  }

  setPresets(presets: PresetInfo[]): void {
    this.presets = presets;
    fillSelect(
      this.preset,
      presets.map((p) => ({ value: p.id, label: p.label })),
      "No presets available",
    );
    this.paintPreset();
  }

  setCheckpoints(list: CheckpointInfo[]): void {
    this.checkpoints = [...list].sort((a, b) => b.meta.created_unix_ms - a.meta.created_unix_ms);
    fillSelect(
      this.checkpoint,
      this.checkpoints.map((c) => ({ value: c.id, label: c.id })),
      "No checkpoints saved yet",
    );
    this.paintCheckpoint();
  }

  // --- Actions also used by keyboard shortcuts --------------------------------------------------

  togglePause(): void {
    this.paused = !this.paused;
    this.pausedHeldUntil = performance.now() + 900;
    this.paintPlay();
    this.actions.send({ type: "sim_control", paused: this.paused });
  }

  /** Shows the last field again, or hides the current one. */
  toggleField(): void {
    this.field.commit(this.field.current === "off" ? this.lastField : "off");
  }

  rewind(): void {
    if (this.rewindButton.disabled) return;
    this.pausedHeldUntil = 0;
    this.actions.send({ type: "rewind" });
  }

  stepOnce(): void {
    this.actions.send({ type: "sim_control", step_once: true });
  }

  scaleSteps(factor: number): void {
    this.steps.commit(clamp(this.steps.current * factor, 1, MAX_STEPS));
  }

  // --- Sections ---------------------------------------------------------------------------------

  private playback(): HTMLElement {
    const step = h("button", { type: "button" }, "Step");
    this.playButton.addEventListener("click", () => this.togglePause());
    this.rewindButton.disabled = true;
    this.rewindButton.addEventListener("click", () => this.rewind());
    step.addEventListener("click", () => this.stepOnce());
    return this.section(
      "Playback",
      true,
      h("div", { class: "row" }, this.playButton, this.rewindButton, step),
      this.steps.el,
    );
  }

  private streamSection(): HTMLElement {
    const { settings } = this.stream;
    const resolution = new Segmented(
      "Resolution",
      RESOLUTIONS,
      settings.resolution,
      (v) => this.stream.update({ resolution: v }),
    );
    const format = new Segmented("Format", FORMATS, settings.format, (v) =>
      this.stream.update({ format: v }),
    );
    const fps = new Segmented(
      "Max FPS",
      FRAME_RATES.map((r) => [r, `${r}`] as const),
      settings.fps,
      (v) => this.stream.update({ fps: v }),
    );
    const auto = new Toggle("Auto quality", settings.autoQuality, (autoQuality) => {
      this.quality.disabled = autoQuality;
      this.stream.update({ autoQuality });
    });
    this.quality.disabled = settings.autoQuality;
    return this.section("Stream", false, format.el, resolution.el, fps.el, auto.el, this.quality.el);
  }

  private visualization(): HTMLElement {
    const slider = (spec: Spec<NumericKey<RenderStyle>>) => {
      const [key] = spec;
      const control = makeSlider(spec, DEFAULT_STYLE[key], (v) => this.setStyle({ [key]: v }));
      this.styleSliders.set(key, control);
      return control.el;
    };
    return this.section(
      "Visualization",
      true,
      this.mode.el,
      this.field.el,
      this.fieldOptions,
      this.materialsView,
      this.contours.el,
      ...CONTOUR_SPECS.map(slider),
      ...STYLE_SPECS.map(slider),
    );
  }

  private world(): HTMLElement {
    const random = h("button", { type: "button" }, "Random");
    const launch = h("button", { type: "button", class: "primary" }, "Launch Seed");
    random.addEventListener("click", () => {
      this.jobTouched = true;
      this.seed.value = String(Math.floor(Math.random() * 2 ** 31));
    });
    launch.addEventListener("click", () => this.launch(this.materialsSection.runningConfig));
    this.preset.addEventListener("change", () => {
      this.jobTouched = true;
      this.paintPreset();
    });
    this.seed.addEventListener("input", () => {
      this.jobTouched = true;
      this.seed.setCustomValidity("");
    });
    return this.section(
      "World",
      true,
      h("div", { class: "field" }, h("label", { for: "preset" }, "Preset"), this.preset),
      this.presetDetail,
      this.neurons.el,
      this.neuronsDetail,
      h(
        "div",
        { class: "field" },
        h("label", { for: "seed" }, "Seed"),
        h("div", { class: "row" }, this.seed, random),
      ),
      launch,
    );
  }

  /** Launches the selected preset and seed with the current physics and these materials settings. */
  private launch(materials: MaterialsConfig | undefined): void {
    const seed = this.seed.valueAsNumber;
    if (!Number.isSafeInteger(seed) || seed < 0) {
      this.seed.setCustomValidity("Enter a whole number, 0 or larger.");
      this.seed.reportValidity();
      return;
    }
    this.actions.loadJob({
      preset: this.preset.value || undefined,
      seed,
      rnn_hidden: this.neurons.current,
      // Keep the current physics, including tweaks not yet echoed back by telemetry.
      physics: this.livePhysics ? { ...this.livePhysics, ...this.physicsPatch } : undefined,
      materials,
    });
  }

  /** Puts Physics and Feeding back to the selected preset's values. Launching a seed keeps them. */
  private resetButton(): HTMLElement {
    const reset = h(
      "button",
      { type: "button", title: "Physics and Feeding back to the selected preset's values" },
      "Reset Settings",
    );
    reset.addEventListener("click", () => {
      const config = this.presets.find((p) => p.id === this.preset.value)?.config;
      if (!config) return;
      const patch: Record<string, unknown> = {};
      for (const key of Object.keys(DEFAULT_PHYSICS)) {
        if (key in config) patch[key] = config[key];
      }
      this.physicsPatch = {};
      this.actions.send({ type: "update_physics", ...(patch as Partial<Physics>) });
    });
    return reset;
  }

  private checkpointSection(): HTMLElement {
    const save = h("button", { type: "button" }, "Save Checkpoint");
    const refresh = h("button", { type: "button" }, "Refresh");
    const saveNow = () => {
      this.actions.saveCheckpoint(this.checkpointName.value.trim() || undefined);
      this.checkpointName.value = "";
    };
    save.addEventListener("click", saveNow);
    this.checkpointName.addEventListener("keydown", (e) => {
      if (e.key === "Enter") saveNow();
    });
    refresh.addEventListener("click", () => this.actions.refreshCheckpoints());
    this.loadButton.addEventListener("click", () => {
      if (this.checkpoint.value) this.actions.loadJob({ checkpoint_id: this.checkpoint.value });
    });
    this.checkpoint.addEventListener("change", () => this.paintCheckpoint());
    this.paintCheckpoint();
    return this.section(
      "Checkpoints",
      true,
      h("div", { class: "row" }, this.checkpointName, save),
      h("div", { class: "field" }, h("label", { for: "checkpoint" }, "Saved states"), this.checkpoint),
      this.checkpointDetail,
      h("div", { class: "row" }, this.loadButton, refresh),
    );
  }

  private section(title: string, needsStream: boolean, ...children: HTMLElement[]): HTMLElement {
    const fieldset = h("fieldset", {}, h("legend", {}, title), ...children);
    if (needsStream) this.live.push(fieldset);
    return fieldset;
  }

  // --- Painting and sending ---------------------------------------------------------------------

  private paintFeeding(): void {
    const mode = this.foodSpawn.current;
    this.physicsSliders.get("food_background_rate")!.el.hidden = mode === "uniform";
    this.physicsSliders.get("food_oasis_count")!.el.hidden = mode === "uniform";
    this.physicsSliders.get("food_oasis_radius")!.el.hidden = mode === "uniform";
    this.physicsSliders.get("food_oasis_speed")!.el.hidden = mode !== "moving";
    this.physicsSliders.get("food_oasis_lifetime")!.el.hidden = mode !== "relocating";
    this.energyNote.hidden = !this.replaceEnergy.current;
    this.physicsSliders.get("ambient_energy")!.disabled = this.replaceEnergy.current;
    this.physicsSliders.get("oasis_power")!.disabled = this.replaceEnergy.current;
  }

  private paintAdhesion(): void {
    const on = this.adhesion.current;
    for (const key of ADHESION_KEYS) this.physicsSliders.get(key)!.el.hidden = !on;
    this.physicsSliders.get("lenia_strength")!.disabled = on;
  }

  private paintMaterialsView(): void {
    const on = this.materialsWorld || this.materials.active;
    this.materialsView.hidden = !on;
    this.field.showOptions((v) => on || !MATERIAL_FIELDS.has(v));
    const sel = this.materials.selected;
    const needsSelection = this.field.current === "single_material" || this.cellColor.current === "can_craft_selected";
    setText(
      this.selectedNote,
      sel !== null
        ? `Selected material: ${this.materials.graph?.name(sel) ?? `#${sel}`}`
        : needsSelection
          ? "Click a material in the crafting tree to choose which one is shown."
          : "",
    );
  }

  private paintField(): void {
    const field = this.field.current;
    if (field !== "off") this.lastField = field;
    this.fieldOptions.hidden = field === "off";
    this.fieldRange.disabled = this.fieldAuto.current;
    if (this.materialsView) this.paintMaterialsView();
  }

  private setStyle(patch: Partial<RenderStyle>): void {
    Object.assign(this.stylePatch, patch);
    this.pushStyle();
  }

  private physicsSlider(spec: Spec<NumericKey<Physics>>): HTMLElement {
    const [key] = spec;
    const slider = makeSlider(spec, DEFAULT_PHYSICS[key], (v) => this.setPhysics({ [key]: v }));
    this.physicsSliders.set(key, slider);
    return slider.el;
  }

  private setPhysics(patch: Partial<Physics>): void {
    Object.assign(this.physicsPatch, patch);
    this.pushPhysics();
  }

  private paintPlay(): void {
    setText(this.playButton, this.paused ? "Play" : "Pause");
    this.root.classList.toggle("is-paused", this.paused);
  }

  private paintPreset(): void {
    const config = this.presets.find((p) => p.id === this.preset.value)?.config;
    const num = (key: string) => Number(config?.[key] ?? NaN);
    setText(
      this.presetDetail,
      config
        ? `${num("grid_size")}² grid · ${fmtCompact(num("target_pop"))} target · ${fmtCompact(num("max_cells"))} max cells`
        : "",
    );
    this.paintNeurons();
  }

  /** Genome memory of the world that would be launched; the server has the last word on it. */
  private paintNeurons(): void {
    const n = this.neurons.current;
    const cells = Number(this.presets.find((p) => p.id === this.preset.value)?.config["max_cells"]);
    // One byte per weight: 24 inputs, fanIn recurrent, 16 outputs, bias and leak per neuron; 16 output biases.
    const fanIn = this.dense ? n : Math.min(n, DEFAULT_FAN_IN);
    const bytes = cells * (n * (24 + fanIn + 16 + 2) + 16);
    const hint = bytes > MAX_GENOME_BYTES ? "Too large for this preset." : "Applies on launch.";
    setText(
      this.neuronsDetail,
      Number.isFinite(bytes) ? `${(bytes / 1e9).toFixed(2)} GB of genomes, ${fanIn < n ? `fan-in ${fanIn}` : "fully connected"}. ${hint}` : "",
    );
  }

  private paintCheckpoint(): void {
    const meta = this.checkpoints.find((c) => c.id === this.checkpoint.value)?.meta;
    this.loadButton.disabled = !meta;
    setText(
      this.checkpointDetail,
      meta
        ? `${meta.preset_name} · seed ${meta.seed} · tick ${fmtInt(meta.tick)} · ${fmtCompact(meta.live_count)} cells · ${new Date(meta.created_unix_ms).toLocaleString()}`
        : "",
    );
  }
}

function makeSlider<K>(spec: Spec<K>, value: number, onInput: (v: number) => void): Slider {
  const [, label, min, max, step, digits] = spec;
  return new Slider({ label, min, max, step, value, format: (v) => fmtFixed(v, digits), onInput });
}

function shortcuts(): HTMLElement {
  const rows: [string[], string][] = [
    [["Drag"], "Pan"],
    [["Wheel"], "Zoom at cursor"],
    [["Right-click"], "Inspect cell"],
    [["R", "Double-click"], "Reset view"],
    [["Space"], "Play or pause"],
    [[","], "Rewind to previous snapshot"],
    [["."], "Single step"],
    [["[", "]"], "Halve or double steps/s"],
    [["M"], "Next render mode"],
    [["C"], "Toggle contours"],
    [["F"], "Toggle field heatmap"],
    [["A"], "Discovery Atlas or Live Microscope"],
    [["Tab"], "Toggle this drawer"],
    [["H"], "Toggle telemetry"],
    [["T"], "Crafting tree (materials worlds)"],
    [["K"], "Cinema mode: picture only"],
  ];
  return h(
    "details",
    { class: "shortcuts" },
    h("summary", {}, "Shortcuts"),
    h(
      "dl",
      {},
      ...rows.flatMap(([keys, what]) => [
        h("dt", {}, ...keys.map((k) => h("kbd", {}, k))),
        h("dd", {}, what),
      ]),
    ),
  );
}
