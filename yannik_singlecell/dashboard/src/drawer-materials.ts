// Drawer section "Materials" (materials_plan.md 4.1): restart settings collected and applied with
// one button, live settings sent as they change, and a preview line of the tree a seed would grow.
import { Slider, Toggle } from "./controls";
import type { ClientMessage, CraftingTree, MaterialsConfig, MaterialsLive, Telemetry } from "./protocol";
import { fmtFixed, h, setText, throttle } from "./util";

type NumKey<T> = { [K in keyof T]: T[K] extends number ? K : never }[keyof T];
type RestartNum = Exclude<NumKey<MaterialsConfig>, NumKey<MaterialsLive>>;

/** `MaterialsConfig::default()` in sim-core; shown until telemetry arrives. */
export const DEFAULT_MATERIALS: MaterialsConfig = {
  enabled: false,
  auto: false,
  num_minerals: 8,
  num_materials: 16,
  recipe_seed: null,
  arity_probs: [0.7, 0.25, 0.05],
  arity_bonus: [1.1, 1.2, 1.3],
  a_max: 2,
  max_tier: 6,
  tier_bias: 1,
  lock_max_bits: 6,
  lock_inherit_share: 0.5,
  lock_forbid: true,
  enzyme_founder_density: 0.2,
  mineral_spawn_rate: 0.002,
  deposit_count: 2,
  deposit_radius: 4,
  craft_cost_base: 0.05,
  energy_per_unit: 1,
  max_stack: 4,
  share_enabled: true,
  material_offset: 1,
  offset_floor: 0.05,
  enzyme_mutation_rate: 1 / 64,
  enzyme_cost: 0.0003,
};

const PREVIEW_MS = 250;

export interface MaterialsSectionActions {
  send(msg: ClientMessage): void;
  /** Relaunches the current preset and seed with these materials settings. */
  restart(materials: MaterialsConfig): void;
  openTree(): void;
}

const pct = (v: number) => `${Math.round(v * 100)} %`;
const logSlider = (label: string, lo: number, hi: number, value: number, digits: number, onInput: (v: number) => void) =>
  new Slider({
    label,
    min: Math.log10(lo),
    max: Math.log10(hi),
    step: 0.01,
    value,
    format: (v) => fmtFixed(v, digits),
    toPosition: (v) => Math.log10(Math.max(v, lo)),
    fromPosition: (p) => Number((10 ** p).toPrecision(2)),
    onInput,
  });

export class MaterialsSection {
  readonly children: HTMLElement[];
  private pending: MaterialsConfig = structuredClone(DEFAULT_MATERIALS);
  private running: MaterialsConfig = structuredClone(DEFAULT_MATERIALS);
  private touched = false;
  private worldSeed: number | null = null;
  private hasTree = false;

  private readonly enabled = new Toggle("Enabled (restarts world)", false, (enabled) => this.edit({ enabled }));
  private readonly auto = new Toggle("Automatic behaviour", false, (auto) => this.edit({ auto }));
  private readonly lockForbid = new Toggle("Sibling branches exclude each other", true, (lock_forbid) => this.edit({ lock_forbid }));
  private readonly share = new Toggle("Cells can hand items to touching cells", true, (share_enabled) => this.setLive({ share_enabled }));
  private readonly restartSliders = new Map<RestartNum, Slider>();
  private readonly aritySliders: Slider[] = [];
  private readonly bonusSliders: Slider[] = [];
  private readonly liveSliders = new Map<NumKey<MaterialsLive>, Slider>();
  private readonly recipeSeed = h("input", { type: "number", min: 0, step: 1, placeholder: "World seed", "aria-label": "Recipe seed" });
  private readonly treeLine = h("p", { class: "note materials-tree-line" });
  private readonly applyButton = h("button", { type: "button", class: "primary" }, "Apply & Restart");
  private readonly showTree = h("button", { type: "button" }, "Show Tree");
  private readonly restartGroup = h("div", { class: "subgroup" });
  private readonly applyRow = h("div", { class: "row" }, this.applyButton, this.showTree);
  private readonly liveGroup = h("div", { class: "subgroup" });
  private readonly offNote = h("p", { class: "note" }, "Turn on and press Apply & Restart to give this world minerals, materials and a crafting tree.");

  private livePatch: Partial<MaterialsLive> = {};
  private readonly pushLive = throttle(() => {
    this.actions.send({ type: "update_materials", ...this.livePatch });
    this.livePatch = {};
  }, 60);
  private readonly preview = throttle(() => {
    this.actions.send({ type: "preview_crafting_tree", materials: this.pending, seed: this.worldSeed });
  }, PREVIEW_MS);

  constructor(private readonly actions: MaterialsSectionActions) {
    const restart = (key: RestartNum, label: string, min: number, max: number, step: number, digits: number) => {
      const slider = new Slider({ label, min, max, step, value: DEFAULT_MATERIALS[key], format: (v) => fmtFixed(v, digits), onInput: (v) => this.edit({ [key]: v }) });
      this.restartSliders.set(key, slider);
      return slider.el;
    };
    const triple = (target: Slider[], key: "arity_probs" | "arity_bonus", labels: string[], min: number, max: number, step: number, format: (v: number) => string) =>
      labels.map((label, i) => {
        const slider = new Slider({
          label,
          min,
          max,
          step,
          value: DEFAULT_MATERIALS[key][i]!,
          format,
          onInput: (v) => {
            const next = [...this.pending[key]] as [number, number, number];
            next[i] = v;
            this.edit({ [key]: next });
          },
        });
        target.push(slider);
        return slider.el;
      });
    const live = (key: NumKey<MaterialsLive>, slider: Slider) => {
      this.liveSliders.set(key, slider);
      return slider.el;
    };
    const liveLinear = (key: NumKey<MaterialsLive>, label: string, min: number, max: number, step: number, digits: number) =>
      live(key, new Slider({ label, min, max, step, value: DEFAULT_MATERIALS[key], format: (v) => fmtFixed(v, digits), onInput: (v) => this.setLive({ [key]: v }) }));

    const reroll = h("button", { type: "button", title: "New random recipe seed" }, "Re-roll");
    reroll.addEventListener("click", () => {
      const seed = Math.floor(Math.random() * 2 ** 31);
      this.recipeSeed.value = String(seed);
      this.edit({ recipe_seed: seed });
    });
    this.recipeSeed.addEventListener("input", () => {
      const v = this.recipeSeed.valueAsNumber;
      this.edit({ recipe_seed: Number.isSafeInteger(v) && v >= 0 ? v : null });
    });
    this.applyButton.addEventListener("click", () => {
      this.touched = false;
      this.actions.restart(structuredClone(this.pending));
      this.paint();
    });
    this.showTree.addEventListener("click", () => this.actions.openTree());

    this.restartGroup.append(
      this.auto.el,
      restart("num_minerals", "Minerals", 1, 15, 1, 0),
      restart("num_materials", "Materials", 0, 48, 1, 0),
      ...triple(this.aritySliders, "arity_probs", ["Chance of 2 inputs", "Chance of 3 inputs", "Chance of 4 inputs"], 0, 1, 0.01, pct),
      ...triple(this.bonusSliders, "arity_bonus", ["Bonus, 2 inputs", "Bonus, 3 inputs", "Bonus, 4 inputs"], 1.01, 2, 0.01, (v) => fmtFixed(v, 2)),
      restart("a_max", "a max (cap)", 1, 4, 0.05, 2),
      restart("max_tier", "Max tier", 1, 8, 1, 0),
      restart("tier_bias", "Ingredient tier bias", -4, 8, 0.1, 1),
      restart("lock_max_bits", "Largest lock (genes)", 0, 32, 1, 0),
      restart("lock_inherit_share", "Lock inherited from input", 0, 1, 0.05, 2),
      this.lockForbid.el,
      restart("enzyme_founder_density", "Founder gene density", 0, 1, 0.01, 2),
      h("div", { class: "field" }, h("label", {}, "Recipe seed"), h("div", { class: "row" }, this.recipeSeed, reroll)),
      this.treeLine,
    );
    this.liveGroup.append(
      h("p", { class: "note materials-live-label" }, "Live"),
      live("mineral_spawn_rate", logSlider("Mineral spawn / tick", 1e-5, 0.05, DEFAULT_MATERIALS.mineral_spawn_rate, 5, (mineral_spawn_rate) => this.setLive({ mineral_spawn_rate }))),
      liveLinear("deposit_count", "Deposits per mineral", 1, 8, 1, 0),
      liveLinear("deposit_radius", "Deposit radius (% of width)", 0.5, 50, 0.5, 1),
      liveLinear("craft_cost_base", "Craft cost per input", 0, 0.5, 0.005, 3),
      live("energy_per_unit", logSlider("Energy per unit", 0.05, 10, 1, 2, (energy_per_unit) => this.setLive({ energy_per_unit }))),
      liveLinear("max_stack", "Stack size", 1, 16, 1, 0),
      this.share.el,
      liveLinear("enzyme_cost", "Gene cost / bit", 0, 0.005, 0.00005, 5),
      liveLinear("enzyme_mutation_rate", "Gene mutation rate", 0, 0.25, 0.0025, 4),
      live("material_offset", new Slider({ label: "Material energy offset", min: 0, max: 1, step: 0.01, value: 1, format: pct, onInput: (material_offset) => this.setLive({ material_offset }) })),
      liveLinear("offset_floor", "Lowest supply factor", 0, 1, 0.01, 2),
      h("p", { class: "note" }, "Offset 100 %: the bonus from burning materials is taken off the nutrient supply, so materials move energy instead of adding it."),
    );
    this.children = [this.enabled.el, this.offNote, this.restartGroup, this.applyRow, this.liveGroup];
    this.paint();
  }

  /** Materials settings to relaunch with when only the seed changes; off stays off. */
  get runningConfig(): MaterialsConfig | undefined {
    return this.running.enabled ? structuredClone(this.running) : undefined;
  }

  /** A new world or stream: its settings are the starting point again. */
  adoptJob(): void {
    this.touched = false;
  }

  setTelemetry(t: Telemetry): void {
    this.worldSeed = t.seed;
    this.running = t.materials_config;
    this.hasTree = t.materials !== undefined || this.hasTree;
    if (!this.touched) {
      this.pending = structuredClone(t.materials_config);
      this.syncRestart();
    }
    const m = t.materials_config;
    this.share.sync(m.share_enabled);
    for (const [key, slider] of this.liveSliders) slider.sync(m[key]);
    this.paint();
  }

  /** The running world's tree changed (`null` without materials). */
  setTree(tree: CraftingTree | null): void {
    this.hasTree = tree !== null;
    if (!this.touched) this.paintTree(tree);
    this.paint();
  }

  /** Answer to `preview_crafting_tree`. */
  setPreview(tree: CraftingTree | null): void {
    if (this.touched) this.paintTree(tree);
  }

  private paintTree(tree: CraftingTree | null): void {
    if (!tree) {
      setText(this.treeLine, "");
      return;
    }
    const s = tree.summary;
    setText(
      this.treeLine,
      `Tree: ${s.num_materials} materials · deepest tier ${s.deepest_tier} (${fmtFixed(s.s_max, 0)} steps) · first-step bonus ${fmtFixed(s.first_step_bonus, 2)}` +
        (s.num_materials < this.pending.num_materials ? ` · ${this.pending.num_materials - s.num_materials} recipes did not fit` : ""),
    );
  }

  private syncRestart(): void {
    const p = this.pending;
    this.enabled.sync(p.enabled);
    this.auto.sync(p.auto);
    this.lockForbid.sync(p.lock_forbid);
    for (const [key, slider] of this.restartSliders) slider.sync(p[key]);
    this.aritySliders.forEach((s, i) => s.sync(p.arity_probs[i]!));
    this.bonusSliders.forEach((s, i) => s.sync(p.arity_bonus[i]!));
    if (document.activeElement !== this.recipeSeed) this.recipeSeed.value = p.recipe_seed === null ? "" : String(p.recipe_seed);
  }

  private edit(patch: Partial<MaterialsConfig>): void {
    this.pending = { ...this.pending, ...patch };
    this.touched = true;
    this.paint();
    if (this.pending.enabled) this.preview();
  }

  private setLive(patch: Partial<MaterialsLive>): void {
    Object.assign(this.livePatch, patch);
    this.pushLive();
  }

  private paint(): void {
    const on = this.pending.enabled;
    const liveWorld = this.running.enabled;
    this.restartGroup.hidden = !on;
    this.liveGroup.hidden = !liveWorld;
    this.offNote.hidden = on || liveWorld;
    const dirty = JSON.stringify(this.pending) !== JSON.stringify(this.running);
    this.applyButton.disabled = !dirty;
    this.applyButton.title = dirty ? "Restart the world with these settings" : "Nothing changed";
    this.showTree.hidden = !this.hasTree;
    this.applyRow.hidden = !on && !dirty && !this.hasTree;
    this.applyButton.hidden = !on && !dirty;
    if (!on) setText(this.treeLine, "");
  }
}
