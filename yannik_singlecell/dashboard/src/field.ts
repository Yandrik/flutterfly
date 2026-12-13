import type { FieldView, RenderStyle } from "./protocol";
import { h, setText } from "./util";

/** Fields the heatmap can show. `signed` ones may be negative. Order and labels match sim-core. */
const FIELDS: readonly { id: FieldView; label: string; signed: boolean }[] = [
  { id: "energy", label: "Food", signed: false },
  { id: "m0", label: "M0 (short range)", signed: true },
  { id: "m1", label: "M1 (short range)", signed: true },
  { id: "m2", label: "M2 (short range)", signed: true },
  { id: "m3", label: "M3 (medium range)", signed: true },
  { id: "m4", label: "M4 (medium range)", signed: true },
  { id: "m5", label: "M5 (medium range)", signed: true },
  { id: "m6", label: "M6 (long range)", signed: true },
  { id: "m7", label: "M7 (long range)", signed: true },
  { id: "density", label: "Cell density", signed: false },
  { id: "corpse", label: "Corpses", signed: false },
  // Materials worlds only (materials_plan.md 8.9).
  { id: "minerals", label: "Minerals", signed: false },
  { id: "crafted", label: "Crafted materials", signed: false },
  { id: "material_value", label: "Material value", signed: false },
  { id: "single_material", label: "Selected material", signed: false },
];

export const MATERIAL_FIELDS: ReadonlySet<FieldView> = new Set(["minerals", "crafted", "material_value", "single_material"]);

export const FIELD_OPTIONS: readonly (readonly [FieldView, string])[] = [
  ["off", "Off"],
  ...FIELDS.map((f) => [f.id, f.label] as const),
];

/** Compression of the colour scale; same as HEAT_CURVE in field_contours.wgsl. */
const CURVE = 20;
/** Value in the middle of a half scale, relative to the range. */
const MIDDLE = Math.sinh(Math.asinh(CURVE) / 2) / CURVE;

// The colour stops of field_contours.wgsl: [-range, -middle, 0, middle, range] and [0, middle, range].
const RAMPS = {
  dark: {
    signed: ["#a5dcff", "#216bd0", "#07090d", "#ce5d14", "#ffd98e"],
    positive: ["#07090d", "#1b8666", "#e9f9ad"],
  },
  light: {
    signed: ["#0e3a8a", "#73a9e6", "#f0f2ed", "#eda062", "#8e3204"],
    positive: ["#f0f2ed", "#5db58f", "#094736"],
  },
} as const;

function fmtLevel(v: number): string {
  const size = Math.abs(v);
  const text = size === 0 ? "0" : size.toFixed(size >= 10 ? 0 : size >= 1 ? 1 : size >= 0.1 ? 2 : 3);
  return v < 0 ? `−${text}` : text;
}

/** Name, colour bar and values of the field on screen. */
export class FieldLegend {
  private readonly name = h("strong", {});
  private readonly mode = h("span", { class: "note" });
  private readonly bar = h("div", { class: "legend-bar", "aria-hidden": "true" });
  private readonly ticks = Array.from({ length: 5 }, () => h("span", {}));

  constructor(private readonly root: HTMLElement) {
    root.append(
      h("header", {}, this.name, this.mode),
      this.bar,
      h("div", { class: "legend-ticks" }, ...this.ticks),
    );
  }

  update(style: RenderStyle): void {
    const field = FIELDS.find((f) => f.id === style.field_view);
    this.root.hidden = !field;
    if (!field) return;
    const ramps = RAMPS[style.mode === "brightfield" ? "light" : "dark"];
    const levels = field.signed ? [-1, -MIDDLE, 0, MIDDLE, 1] : [0, MIDDLE, 1];
    setText(this.name, field.label);
    setText(this.mode, style.field_auto_range ? "auto range" : "locked range");
    const gradient = `linear-gradient(to right, ${ramps[field.signed ? "signed" : "positive"].join(", ")})`;
    if (this.bar.dataset.gradient !== gradient) {
      this.bar.dataset.gradient = gradient;
      this.bar.style.background = gradient;
    }
    this.ticks.forEach((tick, i) => {
      const level = levels[i];
      tick.hidden = level === undefined;
      if (level !== undefined) setText(tick, fmtLevel(level * style.field_range));
    });
  }
}
