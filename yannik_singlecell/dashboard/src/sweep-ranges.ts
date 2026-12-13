import { fetchSweepSpace } from "./api";
import { RangeSlider, Segmented, Slider } from "./controls";
import type { ChoiceValue, EnergySource, RangeSpec, SearchRange } from "./protocol";
import { h, loadPref, savePref, setText } from "./util";

/** Groups of `search_ranges.json`, the microscope's own controls first. */
const GROUP_ORDER = [
  "Physics",
  "Feeding",
  "Predation",
  "Energy",
  "Fields",
  "Lenia and crowding",
  "Motion",
  "Cells and signalling",
  "World",
  "Materials",
];
/** Fields that the Steering tab's resource level sets (`resource_overrides` in `steering.py`). */
const RESOURCE_KEYS = new Set(["ambient_energy", "oasis_power"]);
/** `MIN_AMBIENT_WITHOUT_OASES` of the evaluator's `search_space.py`. */
const MIN_AMBIENT_WITHOUT_OASES = 0.004;

const ENERGY_NOTES: Record<EnergySource, string> = {
  fields: "Cells take up energy from the dissolved nutrient field, as before.",
  food: "No dissolved nutrients: cells live on pellets and prey. The Energy ranges have no effect.",
  mix: "Pellets on top of the dissolved nutrient field.",
};

interface Prefs {
  energy: EnergySource;
  ranges: Record<string, SearchRange>;
}

interface Row {
  spec: RangeSpec;
  el: HTMLElement;
  /** Shows the current range and notes. */
  paint(): void;
}

/** The ranges a new sweep searches, from `search_ranges.json`, and where its cells get energy. */
export class SearchRanges {
  readonly el: HTMLElement;
  private specs: RangeSpec[] = [];
  private ranges: Record<string, SearchRange>;
  private energy: EnergySource;
  private resourcesSet = false;
  private rows: Row[] = [];
  private readonly groups = new Map<string, HTMLElement>();

  private readonly energyControl: Segmented<EnergySource>;
  private readonly energyNote = h("p", { class: "panel-note" });
  private readonly summary = h("summary", {}, "Search ranges");
  private readonly body = h("div", { class: "range-body" });
  private readonly details: HTMLDetailsElement;
  private readonly resetButton = h("button", { type: "button" }, "Reset Ranges");

  constructor() {
    const prefs = loadPref<Prefs>("sweep.ranges", { energy: "fields", ranges: {} });
    this.energy = ["fields", "food", "mix"].includes(prefs.energy) ? prefs.energy : "fields";
    this.ranges = prefs.ranges && typeof prefs.ranges === "object" ? { ...prefs.ranges } : {};
    this.energyControl = new Segmented<EnergySource>(
      "Energy source",
      [
        ["fields", "Energy fields"],
        ["food", "Food"],
        ["mix", "Mix"],
      ],
      this.energy,
      (energy) => {
        this.energy = energy;
        this.changed();
      },
    );
    this.resetButton.addEventListener("click", () => {
      this.ranges = {};
      this.changed();
    });
    this.details = h(
      "details",
      { class: "range-groups", hidden: true },
      this.summary,
      h(
        "p",
        { class: "panel-note" },
        "Each trial draws its values from these ranges, and mutations stay inside them. Older archive entries are pulled in when they breed. Fixed once the sweep starts.",
      ),
      this.body,
      this.resetButton,
    );
    this.el = h("div", { class: "sweep-ranges" }, this.energyControl.el, this.energyNote, this.details);
    this.paint();
    void this.load();
  }

  /** What `SweepRequest` carries. Nothing but the energy source until the ranges are shown. */
  request(): { energy: EnergySource; ranges: Record<string, SearchRange> } {
    return { energy: this.energy, ranges: this.specs.length ? structuredClone(this.ranges) : {} };
  }

  /** Energy source and changed ranges, for a settings file. */
  settings(): { energy: EnergySource; ranges: Record<string, SearchRange> } {
    return { energy: this.energy, ranges: structuredClone(this.ranges) };
  }

  /** Takes over imported settings. Returns the keys of ranges that were not valid. */
  apply(settings: { energy?: unknown; ranges?: unknown }): string[] {
    const dropped: string[] = [];
    if (settings.energy === "fields" || settings.energy === "food" || settings.energy === "mix") {
      this.energy = settings.energy;
    } else if (settings.energy !== undefined) dropped.push("energy");
    const ranges: Record<string, SearchRange> = {};
    if (settings.ranges && typeof settings.ranges === "object") {
      for (const [key, value] of Object.entries(settings.ranges)) {
        const spec = this.specs.find((s) => s.key === key);
        // Before the specs arrive, `load` checks the ranges instead.
        if (this.specs.length && (!spec || !valid(spec, value))) dropped.push(key);
        else ranges[key] = value as SearchRange;
      }
    }
    this.ranges = ranges;
    this.changed();
    return dropped;
  }

  /** The Steering tab's resource level overrides ambient energy and oasis power while set. */
  setResourcesSet(on: boolean): void {
    if (on === this.resourcesSet) return;
    this.resourcesSet = on;
    this.paint();
  }

  private async load(): Promise<void> {
    try {
      this.specs = await fetchSweepSpace();
    } catch (err) {
      console.warn("Search ranges did not load", err);
      return;
    }
    // Saved ranges of parameters that are gone or whose limits moved are dropped.
    for (const [key, value] of Object.entries(this.ranges)) {
      const spec = this.specs.find((s) => s.key === key);
      if (!spec || !valid(spec, value)) delete this.ranges[key];
    }
    this.rows = this.specs.map((spec) => (spec.kind === "choice" ? this.choiceRow(spec) : this.rangeRow(spec)));
    const groups = [...new Set(this.specs.map((s) => s.group))].sort(
      (a, b) => rank(a) - rank(b),
    );
    for (const group of groups) {
      const el = h("div", { class: "range-group" }, h("h4", {}, group));
      for (const row of this.rows) if (row.spec.group === group) el.append(row.el);
      this.groups.set(group, el);
      this.body.append(el);
    }
    this.details.hidden = false;
    this.changed();
  }

  private current(spec: RangeSpec): SearchRange {
    return this.ranges[spec.key] ?? spec.default;
  }

  private set(spec: RangeSpec, value: SearchRange): void {
    if (same(spec, value, spec.default)) delete this.ranges[spec.key];
    else this.ranges[spec.key] = value;
    this.changed();
  }

  private changed(): void {
    savePref("sweep.ranges", { energy: this.energy, ranges: this.ranges } satisfies Prefs);
    this.paint();
  }

  private paint(): void {
    this.energyControl.sync(this.energy);
    setText(this.energyNote, ENERGY_NOTES[this.energy]);
    const n = Object.keys(this.ranges).length;
    setText(this.summary, n ? `Search ranges · ${n} changed` : "Search ranges");
    this.resetButton.disabled = n === 0;
    for (const row of this.rows) {
      row.el.hidden = !this.active(row.spec);
      row.el.classList.toggle("changed", row.spec.key in this.ranges);
      row.paint();
    }
    for (const group of this.groups.values()) {
      group.hidden = ![...group.querySelectorAll<HTMLElement>(".range-row")].some((r) => !r.hidden);
    }
  }

  /** Whether the lever can matter under the chosen energy source and choices. */
  private active(spec: RangeSpec): boolean {
    const food = this.energy !== "fields";
    const allowed = (key: string) => {
      const s = this.specs.find((x) => x.key === key);
      return s ? (this.current(s) as ChoiceValue[]) : [];
    };
    switch (spec.requires) {
      case "food":
        return food;
      case "food_oases":
        return food && allowed("food_spawn").some((v) => v !== "uniform");
      case "predation":
        return allowed("predation").includes(true);
      case "adhesion":
        return allowed("adhesion").includes(true);
      default:
        return true;
    }
  }

  private note(spec: RangeSpec): string {
    if (RESOURCE_KEYS.has(spec.key) && this.resourcesSet) {
      return "Overridden: the resource level set under Steering decides this value.";
    }
    if (spec.key === "ambient_energy") {
      return spec.key in this.ranges
        ? "Used as set, also in worlds without nutrient oases."
        : `Worlds without nutrient oases get at least ${MIN_AMBIENT_WITHOUT_OASES} unless you change this range.`;
    }
    if (spec.key === "predation") {
      return (this.current(spec) as ChoiceValue[]).length > 1
        ? "Each trial is drawn with or without predation."
        : "Select both to search with and without predation.";
    }
    if (spec.requires === "materials" && spec.key in this.ranges) {
      return "Changed materials ranges turn materials on for the sweep.";
    }
    if (spec.key === "adhesion") {
      return (this.current(spec) as ChoiceValue[]).length > 1
        ? "Each trial is drawn with contact adhesion or with Lenia."
        : "On: cells stick by contact, and the Lenia and crowding levers move nothing.";
    }
    return "";
  }

  private choiceRow(spec: RangeSpec): Row {
    const options = spec.options ?? [];
    const note = h("p", { class: "panel-note" });
    const buttons = options.map((option) => {
      const button = h("button", { type: "button" }, option.label);
      button.addEventListener("click", () => {
        const chosen = this.current(spec) as ChoiceValue[];
        const next = chosen.includes(option.value)
          ? chosen.filter((v) => v !== option.value)
          : options.map((o) => o.value).filter((v) => v === option.value || chosen.includes(v));
        if (next.length) this.set(spec, next);
      });
      return [option.value, button] as const;
    });
    const el = h(
      "div",
      { class: "range-row field" },
      h("span", { class: "field-label" }, spec.label),
      h("div", { class: "segmented", role: "group", "aria-label": spec.label }, ...buttons.map(([, b]) => b)),
      note,
    );
    return {
      spec,
      el,
      paint: () => {
        const chosen = this.current(spec) as ChoiceValue[];
        for (const [value, button] of buttons) {
          const on = chosen.includes(value);
          button.setAttribute("aria-pressed", String(on));
          button.title = on && chosen.length === 1 ? "At least one option stays selected" : "";
        }
        setText(note, this.note(spec));
        note.hidden = note.textContent === "";
      },
    };
  }

  private rangeRow(spec: RangeSpec): Row {
    const [min, max] = spec.limits ?? [0, 1];
    const digits = spec.kind === "int" || spec.kind === "int_log" ? 0 : (spec.digits ?? 2);
    const { from, to } = scale(spec, min, max);
    const chirality = spec.kind === "chirality";
    const zeroDefault = spec.zero_share ?? 0.6;
    const values = () => this.current(spec) as number[];
    const zero = () => values()[2] ?? zeroDefault;
    const slider = new RangeSlider({
      label: spec.label,
      value: [values()[0] ?? min, values()[1] ?? max],
      min,
      max,
      digits,
      fromPosition: from,
      toPosition: to,
      onInput: ([lo, hi]) => this.set(spec, chirality ? [lo, hi, zero()] : [lo, hi]),
    });
    const share = chirality
      ? new Slider({
          label: "Share at exactly 0 (mirror-symmetric)",
          min: 0,
          max: 1,
          step: 0.05,
          value: zeroDefault,
          format: (v) => `${Math.round(v * 100)}%`,
          onInput: (v) => this.set(spec, [values()[0]!, values()[1]!, v]),
        })
      : null;
    const note = h("p", { class: "panel-note" });
    const el = h("div", { class: "range-row" }, slider.el, ...(share ? [share.el] : []), note);
    return {
      spec,
      el,
      paint: () => {
        const [lo, hi] = values();
        slider.show([lo!, hi!]);
        const overridden = RESOURCE_KEYS.has(spec.key) && this.resourcesSet;
        slider.disabled = overridden;
        el.classList.toggle("overridden", overridden);
        if (share) {
          share.release();
          share.sync(zero());
          share.disabled = !(lo! <= 0 && hi! >= 0) || lo === hi;
        }
        setText(note, this.note(spec));
        note.hidden = note.textContent === "";
      },
    };
  }
}

function rank(group: string): number {
  const i = GROUP_ORDER.indexOf(group);
  return i < 0 ? GROUP_ORDER.length : i;
}

/** Slider positions: logarithmic where the sweep samples on a log scale. */
function scale(spec: RangeSpec, min: number, max: number): { from: (p: number) => number; to: (v: number) => number } {
  const log = spec.kind === "log" || spec.kind === "int_log" || spec.kind === "scale";
  if (log && min > 0) {
    const r = Math.log(max / min);
    return { from: (p) => min * Math.exp(p * r), to: (v) => Math.log(Math.max(v, min) / min) / r };
  }
  if (log) {
    // A log scale cannot reach 0, so a cubic one gives small values room instead.
    return { from: (p) => min + (max - min) * p ** 3, to: (v) => Math.cbrt((v - min) / (max - min)) };
  }
  return { from: (p) => min + (max - min) * p, to: (v) => (v - min) / (max - min) };
}

function same(spec: RangeSpec, a: SearchRange, b: SearchRange): boolean {
  if (spec.kind === "choice") {
    return a.length === b.length && a.every((v) => (b as ChoiceValue[]).includes(v));
  }
  const fill = (r: SearchRange) => (spec.kind === "chirality" ? [r[0], r[1], r[2] ?? spec.zero_share ?? 0.6] : r);
  const x = fill(a);
  const y = fill(b);
  return x.length === y.length && x.every((v, i) => v === y[i]);
}

/** Mirrors `validate_range` in the evaluator's `search_space.py`. */
function valid(spec: RangeSpec, value: unknown): value is SearchRange {
  if (!Array.isArray(value) || value.length === 0) return false;
  if (spec.kind === "choice") {
    const options = (spec.options ?? []).map((o) => o.value);
    return value.every((v) => options.includes(v));
  }
  if (value.length !== 2 && !(spec.kind === "chirality" && value.length === 3)) return false;
  if (!value.every((v) => typeof v === "number" && Number.isFinite(v))) return false;
  const [lo, hi, share] = value as number[];
  const [min, max] = spec.limits ?? [-Infinity, Infinity];
  if (!(min <= lo! && lo! <= hi! && hi! <= max)) return false;
  if ((spec.kind === "int" || spec.kind === "int_log") && !(Number.isInteger(lo) && Number.isInteger(hi))) return false;
  return share === undefined || (share >= 0 && share <= 1);
}
