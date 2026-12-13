// Charts of the material economy over time (materials_plan.md 4.4): stock per tier, energy share of
// materials, and the energy budget from the ledger. Plain SVG, redrawn from `MaterialsState.samples`.
import { tierColor, type MaterialsState, type Sample } from "./materials";
import { fmtCompact, fmtFixed, fmtInt, h, setText } from "./util";

const SVG = "http://www.w3.org/2000/svg";
const HEIGHT = 150;
const M = { top: 8, right: 10, bottom: 18, left: 44 };

interface Series {
  label: string;
  color: string;
  values: number[];
}

interface ChartSpec {
  /** Stacked areas (signed: positive ones up, negative ones down) or a single line. */
  kind: "stack" | "line";
  format: (v: number) => string;
}

function el<K extends keyof SVGElementTagNameMap>(tag: K, attrs: Record<string, string | number> = {}): SVGElementTagNameMap[K] {
  const e = document.createElementNS(SVG, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, String(v));
  return e;
}

class Chart {
  readonly el: HTMLElement;
  private readonly svg = el("svg", { class: "mchart-svg", height: HEIGHT });
  private readonly legend = h("div", { class: "mchart-legend" });
  private readonly note = h("span", { class: "mchart-note" });
  private readonly empty = h("p", { class: "panel-note mchart-empty", hidden: true });
  private readonly tip = h("div", { class: "mchart-tip", hidden: true });
  private ticks: number[] = [];
  private series: Series[] = [];
  private width = 300;
  private x = (_i: number) => 0;
  private hoverAt: number | null = null;

  constructor(title: string, private readonly spec: ChartSpec) {
    this.el = h(
      "figure",
      { class: "mchart" },
      h("figcaption", {}, h("strong", {}, title), this.note),
      h("div", { class: "mchart-plot" }, this.svg, this.tip, this.empty),
      this.legend,
    );
    this.svg.addEventListener("pointermove", (e) => {
      const box = this.svg.getBoundingClientRect();
      const px = e.clientX - box.left;
      const n = this.ticks.length;
      if (n < 2) return;
      const i = Math.round(((px - M.left) / (this.width - M.left - M.right)) * (n - 1));
      this.hoverAt = Math.max(0, Math.min(n - 1, i));
      this.draw();
    });
    this.svg.addEventListener("pointerleave", () => {
      this.hoverAt = null;
      this.draw();
    });
  }

  setNote(text: string): void {
    setText(this.note, text);
  }

  setEmpty(text: string | null): void {
    this.empty.hidden = text === null;
    if (text !== null) setText(this.empty, text);
    this.svg.style.visibility = text === null ? "" : "hidden";
    this.legend.hidden = text !== null;
  }

  set(ticks: number[], series: Series[]): void {
    this.ticks = ticks;
    this.series = series;
    const key = series.map((s) => `${s.label}:${s.color}`).join("|");
    if (this.legend.dataset.key !== key) {
      this.legend.dataset.key = key;
      this.legend.replaceChildren(
        ...(series.length > 1
          ? series.map((s) => h("span", {}, h("i", { style: `background:${s.color}` }), s.label))
          : []),
      );
    }
    this.draw();
  }

  private draw(): void {
    this.width = Math.max(200, this.svg.parentElement?.clientWidth ?? 300);
    const { width } = this;
    this.svg.setAttribute("width", String(width));
    this.svg.setAttribute("viewBox", `0 0 ${width} ${HEIGHT}`);
    this.svg.replaceChildren();
    const n = this.ticks.length;
    if (n < 2) {
      this.tip.hidden = true;
      return;
    }
    const plotW = width - M.left - M.right;
    const plotH = HEIGHT - M.top - M.bottom;
    this.x = (i: number) => M.left + (i / (n - 1)) * plotW;
    const stacked = this.spec.kind === "stack";
    // Stacks: cumulative sums, positives up and negatives down.
    const up = new Array<number>(n).fill(0);
    const down = new Array<number>(n).fill(0);
    const bands = this.series.map((s) => {
      const lo: number[] = [];
      const hi: number[] = [];
      s.values.forEach((v, i) => {
        if (!stacked) {
          lo.push(0);
          hi.push(v);
        } else if (v >= 0) {
          lo.push(up[i]!);
          up[i]! += v;
          hi.push(up[i]!);
        } else {
          lo.push(down[i]!);
          down[i]! += v;
          hi.push(down[i]!);
        }
      });
      return { s, lo, hi };
    });
    const top = Math.max(1e-9, ...(stacked ? up : this.series.flatMap((s) => s.values)));
    const bottom = Math.min(0, ...down);
    const y = (v: number) => M.top + ((top - v) / (top - bottom)) * plotH;

    const grid = el("g", { class: "mchart-grid" });
    for (const v of niceTicks(bottom, top)) {
      grid.append(el("line", { x1: M.left, x2: width - M.right, y1: y(v), y2: y(v), class: v === 0 ? "is-zero" : "" }));
      const label = el("text", { x: M.left - 6, y: y(v) + 3.5, "text-anchor": "end" });
      label.textContent = this.spec.format(v);
      grid.append(label);
    }
    const first = el("text", { x: M.left, y: HEIGHT - 4 });
    first.textContent = `tick ${fmtCompact(this.ticks[0]!)}`;
    const last = el("text", { x: width - M.right, y: HEIGHT - 4, "text-anchor": "end" });
    last.textContent = fmtCompact(this.ticks[n - 1]!);
    grid.append(first, last);
    this.svg.append(grid);

    for (const { s, lo, hi } of bands) {
      if (stacked) {
        const pts = hi.map((v, i) => `${this.x(i).toFixed(1)},${y(v).toFixed(1)}`);
        const back = lo.map((v, i) => `${this.x(i).toFixed(1)},${y(v).toFixed(1)}`).reverse();
        this.svg.append(el("polygon", { points: [...pts, ...back].join(" "), fill: s.color, class: "mchart-area" }));
      } else {
        const pts = hi.map((v, i) => `${this.x(i).toFixed(1)},${y(v).toFixed(1)}`).join(" ");
        this.svg.append(el("polyline", { points: pts, stroke: s.color, class: "mchart-line" }));
      }
    }

    const i = this.hoverAt;
    this.tip.hidden = i === null;
    if (i === null) return;
    const x = this.x(i);
    this.svg.append(el("line", { x1: x, x2: x, y1: M.top, y2: HEIGHT - M.bottom, class: "mchart-cross" }));
    this.tip.replaceChildren(
      h("strong", {}, `Tick ${fmtInt(this.ticks[i]!)}`),
      ...this.series
        .slice()
        .reverse()
        .map((s) =>
          h("span", {}, h("i", { style: `background:${s.color}` }), s.label, h("b", {}, this.spec.format(s.values[i] ?? 0))),
        ),
    );
    const tipW = this.tip.offsetWidth || 150;
    this.tip.style.left = `${x + 10 + tipW > width ? x - tipW - 10 : x + 10}px`;
  }
}

function niceTicks(lo: number, hi: number): number[] {
  const span = hi - lo;
  if (!(span > 0)) return [0];
  const raw = span / 3;
  const decade = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 5, 10].map((m) => m * decade).find((s) => s >= raw) ?? raw;
  const out: number[] = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-6; v += step) out.push(Math.abs(v) < step * 1e-6 ? 0 : v);
  return out;
}

const fmtUnits = (v: number) => fmtCompact(v);
const fmtPct = (v: number) => `${fmtFixed(v, v >= 10 ? 0 : 1)}%`;
const fmtEnergy = (v: number) => {
  const a = Math.abs(v);
  if (a === 0) return "0";
  const text = a >= 100 ? fmtCompact(a) : a >= 1 ? a.toFixed(1) : a.toFixed(2);
  return v < 0 ? `−${text}` : text;
};

// Inflows warm, outflows cool; the material bonus is the lamp colour.
const INFLOWS = [
  ["field_injected", "Field injection", "#c98a2e"],
  ["pellets_spawned", "Pellets spawned", "#e0a95a"],
  ["material_bonus", "Material bonus", "#f2e07f"],
] as const;
const OUTFLOWS = [
  ["costs", "Cell costs", "#4a8fd6"],
  ["field_decay", "Field decay", "#3a6aa8"],
  ["pellet_decay", "Pellet decay", "#7fb0e6"],
] as const;

/** The Charts tab. */
export class MaterialCharts {
  readonly el: HTMLElement;
  private readonly stock = new Chart("Stock per tier", { kind: "stack", format: fmtUnits });
  private readonly share = new Chart("Energy from materials", { kind: "line", format: fmtPct });
  private readonly budget = new Chart("Energy budget per tick", { kind: "stack", format: fmtEnergy });

  constructor() {
    this.el = h("div", { class: "mcharts" }, this.stock.el, this.share.el, this.budget.el);
  }

  update(state: MaterialsState): void {
    const samples = state.samples;
    const graph = state.graph;
    const ticks = samples.map((s) => s.tick);
    const none = samples.length < 2 ? "Collecting telemetry…" : null;
    for (const c of [this.stock, this.share, this.budget]) c.setEmpty(none);
    if (!graph || none) return;

    const tiers = graph.maxTier + 1;
    this.stock.set(
      ticks,
      Array.from({ length: tiers }, (_, t) => ({
        label: t === 0 ? "Minerals" : `Tier ${t}`,
        color: tierColor(t),
        values: samples.map((s) => s.stockByTier[t] ?? 0),
      })),
    );
    const last = samples[samples.length - 1]!;
    this.stock.setNote(`${fmtCompact(last.stockByTier.reduce((a, b) => a + b, 0))} units`);
    this.share.set(ticks, [{ label: "Share", color: "#f2c77f", values: samples.map((s) => s.share * 100) }]);
    this.share.setNote(`now ${fmtPct(last.share * 100)} · supply ×${fmtFixed(last.supply, 2)}`);

    const withLedger = samples.filter((s): s is Sample & { ledger: NonNullable<Sample["ledger"]> } => s.ledger !== null);
    if (withLedger.length < 2) {
      this.budget.setEmpty("The server does not send the energy ledger yet.");
      return;
    }
    const lt = withLedger.map((s) => s.tick);
    const series = [
      ...INFLOWS.map(([key, label, color]) => ({ label, color, values: withLedger.map((s) => s.ledger[key]) })),
      ...OUTFLOWS.map(([key, label, color]) => ({
        label,
        color,
        values: withLedger.map((s) => {
          const l = s.ledger;
          const v = key === "costs"
            ? l.cost_basal + l.cost_enzyme + l.cost_motor + l.cost_emit + l.cost_adhesion + l.cost_divide + l.cost_craft
            : l[key];
          return -v;
        }),
      })),
    ];
    this.budget.set(lt, series);
    const l = withLedger[withLedger.length - 1]!.ledger;
    const inflow = l.field_injected + l.pellets_spawned + l.material_bonus;
    this.budget.setNote(`bonus ${inflow > 0 ? fmtPct((l.material_bonus / inflow) * 100) : "–"} of inflow`);
  }
}
