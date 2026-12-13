import { Segmented, Select, Slider, Toggle, fillSelect } from "./controls";
import { GenomePanel } from "./genomes";
import { FIELD_OPTIONS } from "./field";
import type { LinkState } from "./connection";
import type {
  CheckpointInfo,
  ClientMessage,
  FieldView,
  GpuInfo,
  LoadJob,
  Physics,
  PresetInfo,
  RenderMode,
  RenderStyle,
  SensorFrame,
  ColorSource,
  Telemetry,
} from "./protocol";
import { FRAME_RATES, QUALITY_MAX, QUALITY_MIN, RESOLUTIONS, type StreamControl } from "./stream";
import { clamp, fmtCompact, fmtFixed, fmtInt, h, setText, throttle } from "./util";

export const MAX_STEPS = 512;

export interface DrawerActions {
  send(msg: ClientMessage): void;
  /** Shows a problem to the user. */
  error(message: string): void;
  selectGpu(id: number): void;
  loadJob(job: LoadJob): void;
  saveCheckpoint(name: string | undefined): void;
  refreshCheckpoints(): void;
  enterCinema(): void;
}

type NumericKey<T> = { [K in keyof T]: T[K] extends number ? K : never }[keyof T];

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
  ["swirl_strength", "Swirl", 0, 1.5, 0.01, 2],
  ["turnover_rate", "Turnover rate", 0, 0.06, 0.001, 3],
  ["coarse_diff_passes", "Coarse passes", 1, 8, 1, 0],
  ["chirality_scale", "Chirality", 0, 1, 0.005, 3],
  ["lenia_strength", "Lenia density", 0, 1.5, 0.01, 2],
  ["oasis_power", "Oasis power", 0, 1, 0.005, 3],
  ["ambient_energy", "Ambient energy", 0, 0.03, 0.0001, 4],
  ["adhesion_strength", "Tissue adhesion", 0, 2, 0.01, 2],
  ["identity_rate", "Identity change rate", 0, 0.2, 0.001, 3],
];

// Shown until the first telemetry arrives (RenderConfig / SimConfig defaults in sim-core).
const DEFAULT_STYLE: RenderStyle = {
  mode: "stained_glass",
  contours_enabled: true,
  contour_opacity: 0.28,
  contour_freq: 1.85,
  bloom_strength: 0.24,
  exposure: 1.15,
  splat_radius_cells: 1.25,
  bokeh_gamma: 1.45,
  seam_strength: 0.9,
  macro_gain: 1.05,
  field_view: "off",
  field_opacity: 0.55,
  field_auto_range: true,
  field_range: 1,
};
const DEFAULT_PHYSICS: Physics = {
  sensor_frame: "bilateral",
  motor_strength: 0.28,
  swirl_strength: 0.45,
  turnover_rate: 0.015,
  coarse_diff_passes: 2,
  chirality_scale: 0,
  lenia_strength: 0,
  oasis_power: 0.08,
  ambient_energy: 0.0035,
  adhesion_strength: 0.8,
  identity_rate: 0.03,
  color_source: "identity",
};

/** Most genomes one world can hold (MAX_GENOMES in sim-core). */
const MAX_GENOMES = 16;
/** Network sizes the engine accepts: multiples of 8 (crates/sim-core/src/rnn.rs). */
const NEURON_STEP = 8;
const MAX_NEURONS = 4096;
/** Other neurons each neuron listens to, unless the server runs with `--dense`. */
const DEFAULT_FAN_IN = 32;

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
  private paused = false;
  private pausedHeldUntil = 0;

  private readonly gpuPills = h("div", { class: "pills", role: "group", "aria-label": "GPU" });
  private readonly gpuDetail = h("p", { class: "note" }, "Waiting for the GPU list…");
  private readonly playButton = h("button", { type: "button", class: "primary" }, "Pause");
  /** Everything that needs a live stream. */
  private readonly live: HTMLFieldSetElement[] = [];
  private readonly styleSliders = new Map<NumericKey<RenderStyle>, Slider>();
  private readonly physicsSliders = new Map<NumericKey<Physics>, Slider>();
  private readonly sensor: Segmented<SensorFrame>;
  private readonly colorSource: Segmented<ColorSource>;
  private readonly quality: Slider;

  private readonly preset = h("select", { id: "preset" });
  private readonly presetDetail = h("p", { class: "note" });
  private readonly neurons = new Slider({
    label: "Neurons per cell",
    // Logarithmic track: fine steps for small networks, coarse ones towards 4096.
    min: Math.log2(NEURON_STEP),
    max: Math.log2(MAX_NEURONS),
    step: 0.01,
    value: 16,
    toPosition: Math.log2,
    fromPosition: (p) =>
      Math.min(MAX_NEURONS, Math.max(NEURON_STEP, Math.round(2 ** p / NEURON_STEP) * NEURON_STEP)),
    format: String,
    onInput: () => {
      this.jobTouched = true;
      this.paintNeurons();
    },
  });
  private dense = false;
  private readonly neuronsDetail = h("p", { class: "note" });
  private readonly genomeCount = new Slider({
    label: "Genomes",
    min: 1,
    max: MAX_GENOMES,
    step: 1,
    value: 1,
    format: String,
    onInput: () => {
      this.jobTouched = true;
    },
  });
  readonly genomes: GenomePanel;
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
  ) {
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
        ["bilateral", "Bilateral"],
        ["polar", "Polar"],
        ["cartesian", "Cartesian"],
      ],
      DEFAULT_PHYSICS.sensor_frame,
      (sensor_frame) => this.setPhysics({ sensor_frame }),
    );
    this.genomes = new GenomePanel(actions);
    this.colorSource = new Segmented<ColorSource>(
      "Cell colour",
      [
        ["identity", "Tissue"],
        ["activity", "Activity"],
        ["genome", "Genome"],
      ],
      DEFAULT_PHYSICS.color_source,
      (color_source) => this.setPhysics({ color_source }),
    );
    const rerollDna = h("button", { type: "button", title: "New random DNA for every genome" }, "Reroll DNA");
    const mutateDna = h("button", { type: "button", title: "Small changes to every genome" }, "Mutate DNA");
    rerollDna.addEventListener("click", () => actions.send({ type: "reroll_genome" }));
    mutateDna.addEventListener("click", () => actions.send({ type: "mutate_genome", sigma: 0.16, frac: 0.25 }));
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
      this.section(
        "Physics",
        true,
        this.sensor.el,
        this.colorSource.el,
        h("div", { class: "row" }, rerollDna, mutateDna),
        ...PHYSICS_SPECS.map((spec) => {
          const [key] = spec;
          const slider = makeSlider(spec, DEFAULT_PHYSICS[key], (v) => this.setPhysics({ [key]: v }));
          this.physicsSliders.set(key, slider);
          return slider.el;
        }),
      ),
      this.section(
        "Genomes",
        true,
        this.genomes.el,
        h("p", { class: "note" }, "Swatches match Cell colour → Genome. Pick a genome, then act on it; Plant hands it a patch of living cells."),
      ),
      this.world(),
      this.checkpointSection(),
      cinema,
      shortcuts(),
    );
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
    this.jobTouched = false;
    this.runningPreset = "";
    this.neurons.release();
    this.genomeCount.release();
  }

  setTelemetry(t: Telemetry): void {
    if (performance.now() > this.pausedHeldUntil && this.paused !== t.paused) {
      this.paused = t.paused;
      this.paintPlay();
    }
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
    const frame = (t.physics.sensor_frame as string) === "polarity" ? "bilateral" : t.physics.sensor_frame;
    this.sensor.sync(frame);
    this.colorSource.sync(t.physics.color_source);
    for (const [key, slider] of this.physicsSliders) slider.sync(t.physics[key]);

    if (t.rnn_dense !== this.dense) {
      this.dense = t.rnn_dense;
      this.paintNeurons();
    }
    const genomes = t.genomes ?? [];
    this.genomes.setGenomes(genomes);
    const job = `${t.preset_name}/${t.seed}/${t.rnn_hidden}/${genomes.length}`;
    if (!this.jobTouched && job !== this.runningPreset && this.presets.length) {
      this.runningPreset = job;
      const match = this.presets.find(
        (p) => p.id === t.preset_name || p.config["preset_name"] === t.preset_name,
      );
      if (match) this.preset.value = match.id;
      this.seed.value = String(t.seed);
      this.neurons.sync(t.rnn_hidden);
      this.genomeCount.sync(Math.max(1, genomes.length));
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
    step.addEventListener("click", () => this.stepOnce());
    return this.section(
      "Playback",
      true,
      h("div", { class: "row" }, this.playButton, step),
      this.steps.el,
    );
  }

  private streamSection(): HTMLElement {
    const { settings } = this.stream;
    const resolution = new Segmented(
      "Resolution",
      RESOLUTIONS.map((r) => [r, `${r}`] as const),
      settings.resolution,
      (v) => this.stream.update({ resolution: v }),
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
    return this.section("Stream", false, resolution.el, fps.el, auto.el, this.quality.el);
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
    launch.addEventListener("click", () => {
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
        num_genomes: this.genomeCount.current,
      });
    });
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
      this.genomeCount.el,
      h("p", { class: "note" }, "Every cell runs one genome and passes it to its daughters. Applies on launch."),
      h(
        "div",
        { class: "field" },
        h("label", { for: "seed" }, "Seed"),
        h("div", { class: "row" }, this.seed, random),
      ),
      launch,
    );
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

  private paintField(): void {
    const field = this.field.current;
    if (field !== "off") this.lastField = field;
    this.fieldOptions.hidden = field === "off";
    this.fieldRange.disabled = this.fieldAuto.current;
  }

  private setStyle(patch: Partial<RenderStyle>): void {
    Object.assign(this.stylePatch, patch);
    this.pushStyle();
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

  /** Shared developmental DNA uniform size; applies when launching a new world. */
  private paintNeurons(): void {
    const n = this.neurons.current;
    // Shared f32 WorldGenome: per neuron 56 inputs, fanIn recurrent, 40 outputs, bias and leak;
    // then 40 output biases, the identity gain and bias maps (24 x 16 each) and a 4 x 4 adhesion matrix.
    const fanIn = this.dense ? n : Math.min(n, DEFAULT_FAN_IN);
    const floats = n * (56 + fanIn + 40 + 2) + 40 + 2 * 24 * 16 + 16;
    const kib = (floats * 4) / 1024;
    const dna = kib < 1024 ? `${kib.toFixed(1)} KiB` : `${(kib / 1024).toFixed(1)} MiB`;
    // Each cell keeps 2 bytes of state per neuron.
    const state = n >= 512 ? ` ${(n * 2) / 1024} KiB state per cell; slower ticks and start-up.` : "";
    setText(
      this.neuronsDetail,
      `${dna} of DNA per genome, ${fanIn < n ? `fan-in ${fanIn}` : "fully connected"}.${state} Applies on launch.`,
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
    [["."], "Single step"],
    [["[", "]"], "Halve or double steps/s"],
    [["M"], "Next render mode"],
    [["C"], "Toggle contours"],
    [["F"], "Toggle field heatmap"],
    [["A"], "Discovery Atlas or Live Microscope"],
    [["Tab"], "Toggle this drawer"],
    [["H"], "Toggle telemetry"],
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
