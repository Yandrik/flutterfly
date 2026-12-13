import { RangeSlider, Slider, Toggle } from "./controls";
import type { WorldPreset, WorldSize } from "./protocol";
import { fmtCompact, h, loadPref, savePref, setText } from "./util";

/** Hard fixed-slot capacity of `SimConfig::validate` (crates/sim-core/src/config.rs). */
const MAX_CELLS = 4_194_304;
const MIN_POP = 1000;
const MIN_GRID = 128;
const MAX_GRID = 4096;
const GRID_STEP = 64;
/** `max_cells` of a trial without a fixed cap: this times its target population. */
const AUTO_CAP_FACTOR = 1.28;
/** The default worlds of a sweep without a preset (`search_space.py`). */
const SMALL: WorldSize = { grid_size: 512, min_target_pop: 30_000, max_target_pop: 90_000, max_cells: null };
/** Preset select value of a world sized by the sliders. */
const CUSTOM = "custom";

/** What a settings file and the saved preferences hold. */
export interface WorldSettings extends WorldSize {
  /** "" for the default small worlds, a preset name, or "custom". */
  preset: string;
}

/** Rounds a population to 2–3 significant digits, so the sliders land on readable numbers. */
const snapPop = (v: number): number => {
  const unit = 10 ** Math.max(0, Math.floor(Math.log10(Math.max(v, 1))) - 2);
  return Math.round(v / unit) * unit;
};
const popScale = Math.log(MAX_CELLS / MIN_POP);
const fromPop = (p: number) => MIN_POP * Math.exp(p * popScale);
const toPop = (v: number) => Math.log(Math.max(v, MIN_POP) / MIN_POP) / popScale;
const capScale = Math.log(MAX_CELLS / 1024);

/** World size of a new sweep: a `run_eval.sh` preset, or grid, population and cell cap of its own. */
export class WorldControls {
  readonly el: HTMLElement;
  private presets: WorldPreset[] = [];
  private state: WorldSettings;

  private readonly select = h("select", { "aria-label": "World size" });
  private readonly grid: Slider;
  private readonly pop: RangeSlider;
  private readonly fixedCap: Toggle;
  private readonly cap: Slider;
  private readonly note = h("p", { class: "panel-note" });

  /** `legacyPreset`: the preset an older dashboard saved, before world sizes had sliders. */
  constructor(legacyPreset = "") {
    const saved = loadPref<Partial<WorldSettings> | null>("sweep.world", null);
    this.state = valid(saved) ? (saved as WorldSettings) : { ...SMALL, preset: saved ? "" : legacyPreset };

    this.select.addEventListener("change", () => this.choosePreset(this.select.value));
    this.grid = new Slider({
      label: "Grid size",
      min: MIN_GRID,
      max: MAX_GRID,
      step: GRID_STEP,
      value: this.state.grid_size,
      format: (v) => `${v}²`,
      onInput: (grid_size) => this.edit({ grid_size }),
    });
    this.pop = new RangeSlider({
      label: "Target population",
      value: [this.state.min_target_pop, this.state.max_target_pop],
      min: MIN_POP,
      max: MAX_CELLS,
      digits: 0,
      snap: snapPop,
      fromPosition: fromPop,
      toPosition: toPop,
      onInput: ([lo, hi]) => {
        // The cap holds every target: raising the top raises a fixed cap with it.
        const cap = this.state.max_cells;
        this.edit({ min_target_pop: lo, max_target_pop: hi, max_cells: cap === null ? null : Math.max(cap, hi) });
      },
    });
    this.fixedCap = new Toggle("Fixed cell cap", this.state.max_cells !== null, (on) =>
      this.edit({ max_cells: on ? capFor(this.state.max_target_pop) : null }),
    );
    this.cap = new Slider({
      label: "Cell cap (slots per world)",
      min: 0,
      max: 1,
      // Coarser than the 3-digit rounding of the values, so every arrow key press moves.
      step: 0.0025,
      value: this.state.max_cells ?? capFor(this.state.max_target_pop),
      format: (v) => fmtCompact(v),
      toPosition: (v) => Math.log(Math.max(v, 1024) / 1024) / capScale,
      fromPosition: (p) => Math.min(MAX_CELLS, snapPop(1024 * Math.exp(p * capScale))),
      onInput: (cap) => {
        // A lower cap pulls the target population down under it.
        const hi = Math.min(this.state.max_target_pop, cap);
        this.edit({ max_cells: cap, max_target_pop: hi, min_target_pop: Math.min(this.state.min_target_pop, hi) });
      },
    });

    this.el = h(
      "div",
      { class: "sweep-world" },
      h("label", { class: "field" }, h("span", { class: "field-label" }, "World size"), this.select),
      this.grid.el,
      this.pop.el,
      this.fixedCap.el,
      this.cap.el,
      this.note,
    );
    this.fillSelect();
    this.paint();
  }

  /** The presets this server knows, from the sweep status. */
  setPresets(presets: WorldPreset[]): void {
    const key = presets.map((p) => p.name).join();
    if (key === this.presets.map((p) => p.name).join()) return;
    this.presets = presets;
    const { preset } = this.state;
    this.fillSelect();
    if (preset !== "" && preset !== CUSTOM) {
      // A preset shows its own size; one this server lacks keeps its numbers as a custom size.
      if (presets.some((p) => p.name === preset)) this.choosePreset(preset);
      else this.edit({});
    } else this.paint();
  }

  settings(): WorldSettings {
    return { ...this.state };
  }

  /** Takes over imported settings; false if they are not a world size. */
  apply(settings: unknown): boolean {
    if (!valid(settings)) return false;
    const s = settings as WorldSettings;
    this.state = { ...s, preset: s.preset === "" || this.presets.some((p) => p.name === s.preset) ? s.preset : CUSTOM };
    this.save();
    return true;
  }

  /** `world` or `size` of a `SweepRequest`. */
  request(): { world: string | null; size: WorldSize | null } {
    const { preset, grid_size, min_target_pop, max_target_pop, max_cells } = this.state;
    if (preset === CUSTOM) return { world: null, size: { grid_size, min_target_pop, max_target_pop, max_cells } };
    return { world: preset || null, size: null };
  }

  private choosePreset(name: string): void {
    if (name === CUSTOM) {
      this.edit({});
      return;
    }
    const preset = this.presets.find((p) => p.name === name);
    this.state = preset
      ? { preset: name, grid_size: preset.grid_size, min_target_pop: preset.target_pop, max_target_pop: preset.target_pop, max_cells: null }
      : { preset: "", ...SMALL };
    this.save();
  }

  /** A slider moved: the world is no longer a preset. */
  private edit(change: Partial<WorldSize>): void {
    this.state = { ...this.state, ...change, preset: CUSTOM };
    this.save();
  }

  private save(): void {
    savePref("sweep.world", this.state);
    this.paint();
  }

  private fillSelect(): void {
    this.select.replaceChildren(
      h("option", { value: "" }, "Small (30k–90k cells, 512²)"),
      ...this.presets.map((p) =>
        h(
          "option",
          { value: p.name },
          `${fmtCompact(p.target_pop)} cells, ${p.grid_size}²${p.name.endsWith("-big") ? " (larger grid)" : ""}`,
        ),
      ),
      h("option", { value: CUSTOM }, "Custom"),
    );
  }

  private paint(): void {
    const s = this.state;
    this.select.value = s.preset;
    for (const control of [this.grid, this.cap, this.fixedCap]) control.release();
    this.grid.sync(s.grid_size);
    this.pop.show([s.min_target_pop, s.max_target_pop]);
    this.fixedCap.sync(s.max_cells !== null);
    this.cap.sync(s.max_cells ?? capFor(s.max_target_pop));
    this.cap.disabled = s.max_cells === null;
    this.cap.el.hidden = s.max_cells === null;
    const density = s.max_target_pop / s.grid_size ** 2;
    const parts = [
      s.max_cells === null
        ? `Cell slots follow each trial's target (${AUTO_CAP_FACTOR}×).`
        : `Every trial gets ${fmtCompact(s.max_cells)} cell slots.`,
      `Up to ${density.toFixed(2)} cells per texel${density > 0.9 ? ": crowded, the presets stay near 0.6" : ""}.`,
    ];
    if (s.preset === CUSTOM) parts.push(`Clonal trials start from ${fmtCompact(Math.max(1000, Math.round(s.max_target_pop * 0.15)))} founders.`);
    setText(this.note, parts.join(" "));
  }
}

const capFor = (target: number): number =>
  Math.min(MAX_CELLS, Math.max(1024, Math.ceil((target * AUTO_CAP_FACTOR) / 1024) * 1024));

function valid(value: unknown): boolean {
  if (!value || typeof value !== "object") return false;
  const s = value as Partial<WorldSettings>;
  const int = (v: unknown): v is number => typeof v === "number" && Number.isInteger(v);
  return (
    typeof s.preset === "string" &&
    int(s.grid_size) && s.grid_size >= MIN_GRID && s.grid_size <= MAX_GRID && s.grid_size % 8 === 0 &&
    int(s.min_target_pop) && int(s.max_target_pop) &&
    MIN_POP <= s.min_target_pop && s.min_target_pop <= s.max_target_pop && s.max_target_pop <= MAX_CELLS &&
    (s.max_cells === null || (int(s.max_cells) && s.max_cells >= Math.max(1024, s.max_target_pop) && s.max_cells <= MAX_CELLS))
  );
}
