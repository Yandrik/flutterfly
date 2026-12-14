import { fetchSweep, putSteer, startSweep, stopSweep } from "./api";
import { Segmented, Slider, Toggle } from "./controls";
import type { EnergySource, ObjectiveSpec, SearchRange, Steer, SweepRequest, SweepStatus } from "./protocol";
import { OutputControls, type OutputSettings } from "./sweep-output";
import { SearchRanges } from "./sweep-ranges";
import { TagEditor } from "./tags";
import { WorldControls, type WorldSettings } from "./sweep-world";
import { clamp, fmtCompact, fmtInt, h, loadPref, savePref, setText } from "./util";

const POLL_SHOWN_MS = 2000;
const POLL_HIDDEN_MS = 15_000;
/** Edits are sent this long after the last one, so a dragged slider is one request. */
const PUSH_DELAY_MS = 450;
const BOOST_STEP = 0.25;
const MAX_BOOST = 5;

type Weights = Required<Omit<ObjectiveSpec, "name">>;
type ObjectiveName = "lifeform" | "butterfly" | "organism" | "open_ended" | "custom";

/** Mirrors `OBJECTIVES` in the evaluator's `steering.py`. */
const OBJECTIVES: Record<Exclude<ObjectiveName, "custom">, Weights> = {
  lifeform: { lifeform: 1, butterfly: 0, organism: 0, oe: 1.8, oe_share: 0.25 },
  butterfly: { lifeform: 0.6, butterfly: 1, organism: 0, oe: 1.8, oe_share: 0.4 },
  organism: { lifeform: 0, butterfly: 0, organism: 1, oe: 1.8, oe_share: 0.4 },
  open_ended: { lifeform: 0.3, butterfly: 0, organism: 0, oe: 3, oe_share: 0.8 },
};
/** What a sweep optimizes unless it is told otherwise. */
const DEFAULT_OBJECTIVE = "lifeform";
/** Weights a custom objective leaves out, as in `parse_objective` of `steering.py`. */
const CUSTOM_BASE: Weights = { lifeform: 0, butterfly: 0, organism: 0, oe: 1.8, oe_share: 0.25 };
const DEFAULT_EXPLORE = 0.2;
const DEFAULT_MUTATION = 0.15;
const DEFAULT_RESOURCES = 50;

const emptySteer = (): Steer => ({
  objective: null,
  parents: [],
  boost: {},
  ban: [],
  keep: [],
  explore_fraction: null,
  mutation_strength: null,
  resources: null,
  pop_min: null,
  pop_max: null,
  pop_goal: null,
});

interface LaunchPrefs {
  trials: number;
  workers: number;
  world: string;
  /** Older dashboards: the "Fast trials" toggle, now the ticks slider. */
  fast?: boolean;
  pause: boolean;
  gpus: number[] | null;
}

export interface SweepActions {
  onError(message: string): void;
  onInfo(message: string): void;
  /** The steering of an archive entry changed, or the sweep status first arrived. */
  onSteer(): void;
  /** Tags already in use, to suggest for a new sweep. */
  knownTags(): readonly string[];
}

export interface EntrySteer {
  pinned: boolean;
  boost: number;
  banned: boolean;
  /** Its checkpoints are never deleted to make room. */
  kept: boolean;
}

/** The atlas panel's Sweep tab: starts and stops sweeps and steers what they breed. */
export class SweepPanel {
  readonly el = h("div", {
    id: "panel-sweep",
    class: "panel-body sweep",
    role: "tabpanel",
    "aria-labelledby": "tab-sweep",
    hidden: true,
  });
  /** Shown on the tab while a sweep runs. */
  readonly badge = h("span", { class: "badge badge-live", hidden: true });

  private status: SweepStatus | null = null;
  private steer = emptySteer();
  private shown = false;
  private visible = false;
  private timer: number | undefined;
  private pushTimer: number | undefined;
  private pushing = false;
  private loading = false;
  private busy = false;

  private readonly headline = h("p", { class: "sweep-headline", role: "status" }, "Loading…");
  private readonly detail = h("p", { class: "panel-note" });
  private readonly bar = h("progress", { max: 1, value: 0, hidden: true });
  private readonly stopButton = h("button", { type: "button" }, "Stop");
  private readonly startButton = h("button", { type: "button", class: "primary" }, "Start Sweep");

  private readonly launchBox: HTMLElement;
  private readonly launchNote = h("p", { class: "panel-note" });
  private readonly trials = h("input", { type: "number", min: 1, max: 1_000_000, step: 1 });
  private readonly workers = h("input", { type: "number", min: 1, max: 16, step: 1 });
  private readonly world: WorldControls;
  private readonly fileInput = h("input", { type: "file", accept: ".json,application/json", hidden: true });
  private readonly gpuPills = h("div", { class: "segmented", role: "group", "aria-label": "Sweep GPUs" });
  private readonly pause: Toggle;
  private readonly searchRanges = new SearchRanges();
  private readonly output: OutputControls;
  /** Given to every world the next sweep adds; starts empty each time. */
  private readonly runTags: TagEditor;
  private gpus: Set<number> | null;

  private readonly steerBox: HTMLFieldSetElement;
  private readonly objective: Segmented<ObjectiveName>;
  private readonly weights: Record<keyof Weights, Slider>;
  private readonly pinResources: Toggle;
  private readonly resources: Slider;
  private readonly explore: Slider;
  private readonly mutation: Slider;
  private readonly pop: Record<"pop_min" | "pop_max" | "pop_goal", HTMLInputElement>;
  private readonly chips = h("div", { class: "sweep-chips" });
  private readonly resetButton = h("button", { type: "button" }, "Reset Steering");
  private readonly log = h("pre", { class: "sweep-log", tabIndex: 0, "aria-label": "Sweep log" });

  constructor(private readonly actions: SweepActions) {
    const prefs = loadPref<LaunchPrefs>("sweep.launch", {
      trials: 300,
      workers: 1,
      world: "",
      pause: true,
      gpus: null,
    });
    this.output = new OutputControls(prefs.fast === true);
    this.trials.valueAsNumber = prefs.trials;
    this.workers.valueAsNumber = prefs.workers;
    this.world = new WorldControls(prefs.world);
    this.gpus = prefs.gpus ? new Set(prefs.gpus) : null;
    this.pause = new Toggle("Pause live worlds on those GPUs", prefs.pause, () => this.saveLaunch());
    for (const el of [this.trials, this.workers]) {
      el.addEventListener("change", () => this.saveLaunch());
    }
    this.runTags = new TagEditor("Tags for every world of this sweep", () => actions.knownTags(), () => undefined);
    this.startButton.addEventListener("click", () => void this.start());
    this.stopButton.addEventListener("click", () => void this.stop());

    this.launchBox = h(
      "div",
      { class: "sweep-section" },
      h("h3", {}, "New sweep"),
      h("div", { class: "row" }, field("Trials", this.trials), field("Workers per GPU", this.workers)),
      h("div", { class: "field" }, h("span", { class: "field-label" }, "GPUs"), this.gpuPills),
      this.world.el,
      this.pause.el,
      this.runTags.el,
      h("h4", {}, "Trials, network and saved results"),
      this.output.el,
      this.searchRanges.el,
      this.settingsButtons(),
      this.startButton,
      this.launchNote,
    );

    // --- Steering ---
    const slider = (
      label: string,
      min: number,
      max: number,
      step: number,
      value: number,
      onInput: (v: number) => void,
      format?: (v: number) => string,
    ) => new Slider({ label, min, max, step, value, onInput, format });
    const weight = (key: keyof Weights, label: string, max: number) =>
      slider(label, 0, max, 0.05, OBJECTIVES[DEFAULT_OBJECTIVE][key], () => this.customObjective(), key === "oe_share" ? percent : undefined);
    this.objective = new Segmented<ObjectiveName>(
      "Optimize for",
      [
        ["lifeform", "Lifeform"],
        ["butterfly", "Butterfly"],
        ["organism", "Organism"],
        ["open_ended", "Open-ended"],
        ["custom", "Custom"],
      ],
      DEFAULT_OBJECTIVE,
      (name) => {
        if (name === "custom") this.customObjective();
        else {
          this.showWeights(OBJECTIVES[name]);
          this.edit({ objective: { name } });
        }
      },
    );
    this.weights = {
      lifeform: weight("lifeform", "Lifeform quality", 2),
      butterfly: weight("butterfly", "Butterfly likeness", 2),
      organism: weight("organism", "Isolated organism (older score)", 2),
      oe: weight("oe", "Open-endedness (niche merit)", 5),
      oe_share: weight("oe_share", "Parents chosen by open-endedness", 1),
    };
    this.pinResources = new Toggle("Set resource level", false, (on) => {
      this.resources.disabled = !on;
      this.edit({ resources: on ? this.resources.current : null });
    });
    this.resources = slider(
      "Resources (scarce → abundant)",
      0,
      100,
      1,
      DEFAULT_RESOURCES,
      (v) => this.edit({ resources: this.pinResources.current ? v : null }),
      (v) => `${v.toFixed(0)}${v <= 15 ? " · scarce" : v >= 85 ? " · abundant" : ""}`,
    );
    this.resources.disabled = true;
    this.explore = slider("Exploration (random worlds)", 0, 1, 0.05, DEFAULT_EXPLORE, (v) => this.edit({ explore_fraction: v }), percent);
    this.mutation = slider("Mutation strength", 0.05, 0.6, 0.01, DEFAULT_MUTATION, (v) => this.edit({ mutation_strength: v }));
    const popInput = (key: "pop_min" | "pop_max" | "pop_goal") => {
      const input = h("input", { type: "number", min: 0, step: 1000, placeholder: "off" });
      input.addEventListener("change", () => {
        const value = input.value.trim() === "" ? null : Math.max(0, Math.round(input.valueAsNumber));
        this.edit({ [key]: Number.isFinite(value) && value !== 0 ? value : null });
      });
      return input;
    };
    this.pop = { pop_min: popInput("pop_min"), pop_max: popInput("pop_max"), pop_goal: popInput("pop_goal") };
    this.resetButton.addEventListener("click", () => {
      window.clearTimeout(this.pushTimer);
      this.steer = emptySteer();
      this.paintSteer(true);
      this.actions.onSteer();
      void this.push();
    });
    this.steerBox = h(
      "fieldset",
      { class: "sweep-section" },
      h("h3", {}, "Steering"),
      h("p", { class: "panel-note" }, "Applies to every trial that starts from now on, and to the next sweep."),
      this.objective.el,
      ...Object.values(this.weights).map((s) => s.el),
      h("h4", {}, "Environment"),
      this.pinResources.el,
      this.resources.el,
      h("p", { class: "panel-note" }, "While set, overrides Ambient energy and Oasis power of the search ranges."),
      h("h4", {}, "Live population at the end of a trial"),
      h(
        "div",
        { class: "row" },
        field("Minimum", this.pop.pop_min),
        field("Maximum", this.pop.pop_max),
        field("Goal", this.pop.pop_goal),
      ),
      h("p", { class: "panel-note" }, "Worlds outside minimum and maximum are not archived. A goal lowers the merit of worlds far from it (half at ½× or 2×)."),
      h("h4", {}, "Search"),
      this.explore.el,
      this.mutation.el,
      this.chips,
      this.resetButton,
    );

    this.el.append(
      h(
        "div",
        { class: "sweep-section" },
        h("div", { class: "sweep-head" }, this.headline, this.stopButton),
        this.bar,
        this.detail,
      ),
      this.launchBox,
      this.steerBox,
      h("details", { class: "sweep-section" }, h("summary", {}, "Log"), this.log),
    );
    this.paint();
    void this.poll();
    document.addEventListener("visibilitychange", () => {
      if (!document.hidden) void this.poll();
    });
  }

  // --- State in ---------------------------------------------------------------------------------

  /** `shown`: the Sweep tab is the open one. `visible`: the atlas is on screen. */
  setShown(shown: boolean, visible = this.visible): void {
    const before = this.shown && this.visible;
    this.shown = shown;
    this.visible = visible;
    if (shown && visible && !before) void this.poll();
  }

  get canControl(): boolean {
    return this.status !== null;
  }

  entry(id: string): EntrySteer {
    return {
      pinned: this.steer.parents.includes(id),
      boost: this.steer.boost[id] ?? 0,
      banned: this.steer.ban.includes(id),
      kept: this.steer.keep.includes(id),
    };
  }

  /** Keeps the entry's checkpoints, or lets the sweep clear them again when it needs room. */
  toggleKeep(id: string): void {
    const keep = this.steer.keep.filter((k) => k !== id);
    if (keep.length === this.steer.keep.length) keep.push(id);
    this.edit({ keep });
  }

  togglePin(id: string): void {
    const parents = this.steer.parents.filter((p) => p !== id);
    if (parents.length === this.steer.parents.length) parents.push(id);
    this.edit({ parents });
  }

  addBoost(id: string, delta: number): void {
    const boost = { ...this.steer.boost };
    const value = clamp(Math.round(((boost[id] ?? 0) + delta) * 100) / 100, -MAX_BOOST, MAX_BOOST);
    if (value === 0) delete boost[id];
    else boost[id] = value;
    this.edit({ boost });
  }

  /** Retires the entry in the running or the next sweep. */
  ban(id: string, on: boolean): void {
    const ban = this.steer.ban.filter((b) => b !== id);
    if (on) ban.push(id);
    this.edit({ ban, parents: on ? this.steer.parents.filter((p) => p !== id) : this.steer.parents });
  }

  // --- Server -----------------------------------------------------------------------------------

  private async poll(): Promise<void> {
    window.clearTimeout(this.timer);
    if (!document.hidden) await this.load();
    window.clearTimeout(this.timer);
    this.timer = window.setTimeout(
      () => void this.poll(),
      this.shown && this.visible ? POLL_SHOWN_MS : POLL_HIDDEN_MS,
    );
  }

  private async load(): Promise<void> {
    if (this.loading) return;
    this.loading = true;
    try {
      this.take(await fetchSweep());
    } catch (err) {
      console.warn("Sweep status failed", err);
      if (!this.status) setText(this.headline, "The sweep status is not loading right now.");
    } finally {
      this.loading = false;
    }
  }

  private take(status: SweepStatus): void {
    const could = this.canControl;
    this.status = status;
    // A local edit that is not sent yet outranks what the server still has.
    const editing = this.pushTimer !== undefined || this.pushing;
    if (!editing) {
      const next = { ...emptySteer(), ...status.steer };
      const changed = JSON.stringify(next) !== JSON.stringify(this.steer);
      this.steer = next;
      if (changed) {
        this.paintSteer(false);
        this.actions.onSteer();
      }
    }
    if (could !== this.canControl) this.actions.onSteer();
    this.paint();
  }

  private edit(change: Partial<Steer>): void {
    this.steer = { ...this.steer, ...change };
    this.searchRanges.setResourcesSet(this.steer.resources !== null);
    this.paintChips();
    this.actions.onSteer();
    window.clearTimeout(this.pushTimer);
    this.pushTimer = window.setTimeout(() => void this.push(), PUSH_DELAY_MS);
  }

  private async push(): Promise<void> {
    this.pushTimer = undefined;
    if (this.pushing) {
      // The request in flight carries an older state; send again once it is back.
      this.pushTimer = window.setTimeout(() => void this.push(), PUSH_DELAY_MS);
      return;
    }
    this.pushing = true;
    const sent = JSON.stringify(this.steer);
    try {
      const status = await putSteer(this.steer);
      this.pushing = false;
      if (this.pushTimer === undefined && sent === JSON.stringify(this.steer)) this.take(status);
    } catch (err) {
      this.pushing = false;
      this.actions.onError(`Steering was not saved: ${message(err)}`);
      // Fall back to what the server has, unless the user is already editing again.
      if (this.pushTimer === undefined) await this.load();
    }
  }

  private async start(): Promise<void> {
    const gpus = [...(this.gpus ?? [])].filter((g) => this.status?.gpus.some((a) => a.index === g));
    const request: SweepRequest = {
      trials: Math.round(this.trials.valueAsNumber),
      gpus,
      workers_per_gpu: Math.round(this.workers.valueAsNumber),
      fast: false,
      ...this.world.request(),
      pause_live: this.pause.current,
      ...this.searchRanges.request(),
      ...this.output.request(),
      tags: [...this.runTags.current],
    };
    if (!(request.trials >= 1) || !(request.workers_per_gpu >= 1)) {
      this.actions.onError("Trials and workers per GPU must be at least 1.");
      return;
    }
    if (!gpus.length) {
      this.actions.onError("Choose at least one GPU for the sweep.");
      return;
    }
    await this.run(async () => {
      // Steering edits still on their way must reach the file before the first proposal.
      if (this.pushTimer !== undefined) {
        window.clearTimeout(this.pushTimer);
        await this.push();
      }
      this.take(await startSweep(request));
      this.actions.onInfo(`Sweep started: ${fmtInt(request.trials)} trials on GPU ${gpus.join(", ")}.`);
      this.runTags.set([]);
    });
  }

  private async stop(): Promise<void> {
    const force = this.status?.stopping === true;
    await this.run(async () => this.take(await stopSweep(force)));
  }

  private async run(job: () => Promise<void>): Promise<void> {
    if (this.busy) return;
    this.busy = true;
    this.paint();
    try {
      await job();
    } catch (err) {
      this.actions.onError(message(err));
      await this.load();
    } finally {
      this.busy = false;
      this.paint();
    }
  }

  // --- Settings files ---------------------------------------------------------------------------

  private settingsButtons(): HTMLElement {
    const exportButton = h("button", { type: "button", title: "Save energy source, search ranges, world size, trial length, network and saved results as a JSON file" }, "Export Settings");
    const importButton = h("button", { type: "button", title: "Load settings from an exported JSON file" }, "Import Settings");
    exportButton.addEventListener("click", () => this.exportSettings());
    importButton.addEventListener("click", () => this.fileInput.click());
    this.fileInput.addEventListener("change", () => {
      const file = this.fileInput.files?.[0];
      this.fileInput.value = "";
      if (file) void this.importSettings(file);
    });
    return h("div", { class: "row" }, exportButton, importButton, this.fileInput);
  }

  private exportSettings(): void {
    const settings: SweepSettings = {
      format: SETTINGS_FORMAT,
      version: 1,
      ...this.searchRanges.settings(),
      world: this.world.settings(),
      output: this.output.settings(),
    };
    const blob = new Blob([`${JSON.stringify(settings, null, 2)}\n`], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const stamp = new Date().toISOString().slice(0, 16).replace(/[-:]/g, "").replace("T", "-");
    const a = h("a", { href: url, download: `sweep-settings-${stamp}.json` });
    document.body.append(a);
    a.click();
    a.remove();
    window.setTimeout(() => URL.revokeObjectURL(url), 10_000);
  }

  private async importSettings(file: File): Promise<void> {
    let data: Partial<SweepSettings>;
    try {
      data = JSON.parse(await file.text()) as Partial<SweepSettings>;
    } catch {
      this.actions.onError(`${file.name} is not a JSON file.`);
      return;
    }
    if (!data || typeof data !== "object" || data.format !== SETTINGS_FORMAT) {
      this.actions.onError(`${file.name} is not a sweep settings file.`);
      return;
    }
    const dropped = this.searchRanges.apply(data);
    const worldOk = data.world === undefined || this.world.apply(data.world);
    const outputOk = data.output === undefined || this.output.apply(data.output);
    const problems = [
      ...(dropped.length ? [`ignored ranges: ${dropped.join(", ")}`] : []),
      ...(worldOk ? [] : ["the world size is invalid and was kept"]),
      ...(outputOk ? [] : ["the network and saved-results settings are invalid and were kept"]),
    ];
    if (problems.length) this.actions.onError(`Imported ${file.name}, but ${problems.join("; ")}.`);
    else this.actions.onInfo(`Imported sweep settings from ${file.name}.`);
  }

  // --- Painting ---------------------------------------------------------------------------------

  private saveLaunch(): void {
    const prefs: LaunchPrefs = {
      trials: this.trials.valueAsNumber || 300,
      workers: this.workers.valueAsNumber || 1,
      world: "",
      pause: this.pause.current,
      gpus: this.gpus ? [...this.gpus] : null,
    };
    savePref("sweep.launch", prefs);
  }

  private customObjective(): void {
    this.objective.release();
    this.objective.sync("custom");
    const { lifeform, butterfly, organism, oe, oe_share } = this.weights;
    this.edit({
      objective: {
        name: "custom",
        lifeform: lifeform.current,
        butterfly: butterfly.current,
        organism: organism.current,
        oe: oe.current,
        oe_share: oe_share.current,
      },
    });
  }

  private showWeights(weights: Weights): void {
    for (const key of Object.keys(this.weights) as (keyof Weights)[]) {
      this.weights[key].release();
      this.weights[key].sync(weights[key]);
    }
  }

  /** Brings every steering control in line with `this.steer`. `force` also overrides fresh edits. */
  private paintSteer(force: boolean): void {
    const { steer } = this;
    const set = <T>(control: { release(): void; sync(v: T): void }, value: T) => {
      if (force) control.release();
      control.sync(value);
    };
    const spec = steer.objective;
    const name = (spec && spec.name in OBJECTIVES ? spec.name : spec ? "custom" : DEFAULT_OBJECTIVE) as ObjectiveName;
    const base = name === "custom" ? CUSTOM_BASE : OBJECTIVES[name];
    set(this.objective, name);
    for (const key of Object.keys(this.weights) as (keyof Weights)[]) {
      set(this.weights[key], spec?.[key] ?? base[key]);
    }
    set(this.pinResources, steer.resources !== null);
    this.searchRanges.setResourcesSet(steer.resources !== null);
    set(this.resources, steer.resources ?? DEFAULT_RESOURCES);
    this.resources.disabled = steer.resources === null;
    set(this.explore, steer.explore_fraction ?? DEFAULT_EXPLORE);
    set(this.mutation, steer.mutation_strength ?? DEFAULT_MUTATION);
    for (const key of Object.keys(this.pop) as (keyof typeof this.pop)[]) {
      const input = this.pop[key];
      if (force || document.activeElement !== input) input.value = steer[key] === null ? "" : String(steer[key]);
    }
    this.paintChips();
  }

  private paintChips(): void {
    const { parents, boost, ban, keep } = this.steer;
    const chip = (label: string, title: string, remove: () => void) => {
      const button = h("button", { type: "button", class: "chip", title }, label, h("span", { "aria-hidden": "true" }, "×"));
      button.addEventListener("click", remove);
      return button;
    };
    const group = (title: string, chips: HTMLElement[]) =>
      chips.length ? [h("div", { class: "field" }, h("span", { class: "field-label" }, title), h("div", { class: "chip-row" }, ...chips))] : [];
    this.chips.replaceChildren(
      ...group(
        "Breeding only from",
        parents.map((id) => chip(id, `Stop breeding from ${id}`, () => this.togglePin(id))),
      ),
      ...group(
        "Boosted",
        Object.entries(boost).map(([id, value]) =>
          chip(`${id} ${value > 0 ? "+" : "−"}${Math.abs(value).toFixed(2)}`, `Remove the boost of ${id}`, () =>
            this.addBoost(id, -value),
          ),
        ),
      ),
      ...group(
        "Banned (retired by the sweep)",
        ban.map((id) => chip(id, `Remove ${id} from the ban list`, () => this.ban(id, false))),
      ),
      ...group(
        "Checkpoints kept",
        keep.map((id) => chip(id, `Let the sweep clear the checkpoints of ${id} when it needs room`, () => this.toggleKeep(id))),
      ),
    );
    this.chips.hidden = this.chips.childElementCount === 0;
  }

  private paint(): void {
    const s = this.status;
    const p = s?.progress ?? null;
    const active = s !== null && (s.running || s.external);
    const controllable = this.canControl;

    let headline = "Loading…";
    let detail = "";
    if (s) {
      if (active && p?.state === "running") {
        headline = `${fmtInt(p.finished)} of ${fmtInt(p.trials)} trials done`;
        const parts = [`${p.running.length} running`];
        if (p.failed) parts.push(`${fmtInt(p.failed)} failed`);
        if (p.out_of_range) parts.push(`${fmtInt(p.out_of_range)} outside the population range`);
        if (p.objective) parts.push(`optimizing ${p.objective.name.replace("_", "-")}`);
        if (p.run_tags?.length) parts.push(`tagging ${p.run_tags.map((t) => `“${t}”`).join(", ")}`);
        if (p.running.length) parts.push(p.running.map((t) => `${t.exp_id} on GPU ${t.gpu}`).join(", "));
        detail = parts.join(" · ");
      } else if (s.running) headline = s.stopping ? "Stopping…" : "Starting: loading models…";
      else if (s.ended) {
        headline =
          s.exit_code === 0 ? "The last sweep finished." : s.exit_code === 130 ? "The last sweep was stopped." : "The last sweep failed.";
        if (s.exit_code !== 0 && s.exit_code !== 130) detail = "See the log below.";
      } else headline = "No sweep is running.";
      if (s.stopping && p?.state === "running") detail = `Stopping… ${detail}`;
      if (s.external) detail = `Started from a terminal: it can be steered here, but not stopped. ${detail}`;
    }
    setText(this.headline, headline);
    setText(this.detail, detail);
    this.detail.hidden = detail === "";
    this.bar.hidden = !(active && p?.state === "running");
    if (p) {
      this.bar.max = Math.max(1, p.trials);
      this.bar.value = p.finished;
    }
    this.badge.hidden = !active;
    setText(this.badge, active && p?.state === "running" ? `${p.finished}/${fmtCompact(p.trials)}` : "…");

    this.stopButton.hidden = !s?.running || !controllable;
    this.stopButton.disabled = this.busy;
    setText(this.stopButton, s?.stopping ? "Kill" : "Stop");
    this.stopButton.title = s?.stopping
      ? "End the sweep at once, without its bookkeeping"
      : "Let the sweep stop its trials and exit. It can be continued later.";

    this.launchBox.hidden = !s || active;
    this.startButton.disabled = this.busy || !controllable || !s?.available;
    setText(
      this.launchNote,
      !s
        ? ""
        : !s.available
          ? "This server cannot start sweeps: run_eval.sh was not found next to it. Sweeps started in a terminal can still be steered here."
          : "Continues the archive shown here. Trials appear in the atlas as they are admitted.",
    );
    this.steerBox.disabled = !controllable;
    if (s) this.paintLaunch(s);

    const log = this.log;
    const text = s?.log.join("\n") ?? "";
    if (log.textContent !== text) {
      const pinned = log.scrollTop + log.clientHeight >= log.scrollHeight - 8;
      log.textContent = text;
      if (pinned) log.scrollTop = log.scrollHeight;
    }
  }

  private paintLaunch(s: SweepStatus): void {
    const key = s.gpus.map((g) => `${g.index}:${g.name}`).join("|");
    if (this.gpuPills.dataset.key !== key) {
      this.gpuPills.dataset.key = key;
      // First visit: the GPUs with a live world, which are the ones this dashboard shows.
      this.gpus ??= new Set((s.gpus.some((g) => g.live) ? s.gpus.filter((g) => g.live) : s.gpus.slice(0, 1)).map((g) => g.index));
      this.gpuPills.replaceChildren(
        ...s.gpus.map((g) => {
          const pill = h("button", { type: "button", "data-gpu": g.index, title: g.name }, `GPU ${g.index}`);
          pill.addEventListener("click", () => {
            if (!this.gpus?.delete(g.index)) this.gpus?.add(g.index);
            this.saveLaunch();
            this.paintLaunch(s);
          });
          return pill;
        }),
      );
    }
    for (const pill of this.gpuPills.querySelectorAll("button")) {
      pill.setAttribute("aria-pressed", String(this.gpus?.has(Number(pill.dataset.gpu)) ?? false));
    }
    this.world.setPresets(s.worlds);
    this.output.setServerNeurons(s.neurons);
  }
}

/** `format` of an exported settings file; `flutterfly-eval sweep --ranges` reads it too. */
const SETTINGS_FORMAT = "flutterfly-sweep-settings";

interface SweepSettings {
  format: typeof SETTINGS_FORMAT;
  version: 1;
  energy: EnergySource;
  ranges: Record<string, SearchRange>;
  world: WorldSettings;
  /** Absent in files from before network and saved-results settings. */
  output?: OutputSettings;
}

const percent = (v: number): string => `${Math.round(v * 100)}%`;
const message = (err: unknown): string => (err instanceof Error ? err.message : String(err));

function field(label: string, control: HTMLElement): HTMLElement {
  return h("label", { class: "field" }, h("span", { class: "field-label" }, label), control);
}

export { BOOST_STEP };
