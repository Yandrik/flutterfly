import type { ArchiveEntry } from "./protocol";
import { fmtCompact, fmtFixed, fmtInt } from "./util";

/** Entry fields the atlas can place worlds by. */
export type AxisKey =
  | "pc1"
  | "pc2"
  | "live_count"
  | "mean_speed"
  | "turnover"
  | "genome_diversity"
  | "strains"
  | "field_gini"
  | "lifeform_score"
  | "butterfly_score"
  | "oe_score"
  | "symmetry_score"
  | "generation";

export interface AxisSpec {
  key: AxisKey;
  label: string;
  /** Spread over orders of magnitude, so plotted as log10(1 + v). */
  log?: boolean;
  /** Only the browser version records it so far. */
  browserOnly?: boolean;
  format(v: number): string;
}

export const AXES: Record<AxisKey, AxisSpec> = {
  pc1: { key: "pc1", label: "Similarity PC1", format: (v) => fmtFixed(v, 2) },
  pc2: { key: "pc2", label: "Similarity PC2", format: (v) => fmtFixed(v, 2) },
  live_count: { key: "live_count", label: "Live cells", log: true, format: fmtCompact },
  mean_speed: { key: "mean_speed", label: "Mean speed", format: (v) => fmtFixed(v, 3) },
  turnover: { key: "turnover", label: "Turnover ‰", browserOnly: true, format: (v) => fmtFixed(v * 1000, 2) },
  genome_diversity: { key: "genome_diversity", label: "Genome diversity %", browserOnly: true, format: (v) => fmtFixed(v * 100, 1) },
  strains: { key: "strains", label: "Strains", log: true, browserOnly: true, format: (v) => fmtFixed(v, v < 10 ? 1 : 0) },
  field_gini: { key: "field_gini", label: "Density Gini", format: (v) => fmtFixed(v, 2) },
  lifeform_score: { key: "lifeform_score", label: "Lifeform", format: (v) => fmtFixed(v, 2) },
  butterfly_score: { key: "butterfly_score", label: "Butterfly", format: (v) => fmtFixed(v, 2) },
  oe_score: { key: "oe_score", label: "Open-endedness", format: (v) => fmtFixed(v, 3) },
  symmetry_score: { key: "symmetry_score", label: "Symmetry", format: (v) => fmtFixed(v, 3) },
  generation: { key: "generation", label: "Generation", format: fmtInt },
};

export const isAxisKey = (key: string): key is AxisKey => key in AXES;

export interface Tick {
  /** Position in plot units. */
  at: number;
  label: string;
  /** Data value zero, drawn a little stronger. */
  zero: boolean;
}

/** Shortest distance between grid lines, in screen pixels. */
const MIN_TICK_PX = 96;

/**
 * Maps one entry field to a plot coordinate.
 *
 * In `raw` mode the value is used as it is, so the two similarity components keep one shared
 * scale and distances still mean visual similarity. Otherwise the range of the entries is
 * stretched over 0..1, on a log scale for counts, so that two unrelated measures share the plot.
 */
export class Axis {
  private readonly lo: number;
  private readonly span: number;

  constructor(
    readonly spec: AxisSpec,
    entries: readonly ArchiveEntry[],
    private readonly raw: boolean,
  ) {
    let lo = Infinity;
    let hi = -Infinity;
    for (const entry of entries) {
      const v = this.curve(entry[spec.key]);
      if (!Number.isFinite(v)) continue;
      lo = Math.min(lo, v);
      hi = Math.max(hi, v);
    }
    if (raw || !Number.isFinite(lo)) [lo, hi] = [0, 1];
    // A single value, or all the same: centre it instead of dividing by zero.
    if (hi - lo < 1e-12) [lo, hi] = [lo - 0.5, hi + 0.5];
    this.lo = lo;
    this.span = hi - lo;
  }

  /** NaN for entries without a usable value. */
  pos(entry: ArchiveEntry): number {
    return this.toPlot(entry[this.spec.key]);
  }

  /** Grid lines between plot positions `from` and `to`, at `k` screen pixels per plot unit. */
  ticks(from: number, to: number, k: number): Tick[] {
    if (this.spec.log) return this.logTicks(from, to, k);
    // Data units per plot unit.
    const scale = this.raw ? 1 : this.span;
    const step = niceStep((MIN_TICK_PX / k) * scale);
    const [d0, d1] = [this.toData(from), this.toData(to)];
    const digits = Math.max(0, -Math.floor(Math.log10(step) + 1e-9));
    const ticks: Tick[] = [];
    for (let i = Math.ceil(d0 / step); i * step <= d1 && ticks.length < 500; i++) {
      const v = i * step;
      ticks.push({ at: this.toPlot(v), label: i === 0 ? "0" : v.toFixed(digits).replace("-", "−"), zero: i === 0 });
    }
    return ticks;
  }

  private logTicks(from: number, to: number, k: number): Tick[] {
    const decadePx = k / this.span;
    const [d0, d1] = [Math.max(0, this.toData(from)), this.toData(to)];
    if (!(d1 > d0)) return [];
    // Zoomed in far enough that the curve is nearly straight: plain steps in data units.
    if (decadePx > 8 * MIN_TICK_PX) {
      const middle = this.toData((from + to) / 2);
      const pxPerUnit = decadePx / ((1 + middle) * Math.LN10);
      const step = niceStep(MIN_TICK_PX / pxPerUnit);
      const digits = Math.max(0, -Math.floor(Math.log10(step) + 1e-9));
      const ticks: Tick[] = [];
      for (let i = Math.ceil(d0 / step); i * step <= d1 && ticks.length < 500; i++) {
        const v = i * step;
        ticks.push({ at: this.toPlot(v), label: digits ? v.toFixed(digits) : this.spec.format(v), zero: i === 0 });
      }
      return ticks;
    }
    const mantissas = decadePx > 3 * MIN_TICK_PX ? [1, 2, 5] : decadePx > MIN_TICK_PX ? [1] : [];
    const every = mantissas.length ? 1 : Math.ceil(MIN_TICK_PX / decadePx);
    const ticks: Tick[] = d0 <= 0 ? [{ at: this.toPlot(0), label: "0", zero: true }] : [];
    const first = Math.floor(Math.log10(Math.max(1, d0)));
    for (let e = first; 10 ** e <= d1 && e < 30; e++) {
      for (const m of mantissas.length ? mantissas : e % every ? [] : [1]) {
        const v = m * 10 ** e;
        if (v >= d0 && v <= d1) ticks.push({ at: this.toPlot(v), label: this.spec.format(v), zero: false });
      }
    }
    return ticks;
  }

  private curve(v: unknown): number {
    if (typeof v !== "number" || !Number.isFinite(v)) return NaN;
    if (!this.spec.log) return v;
    return v > -1 ? Math.log10(1 + v) : NaN;
  }

  private toPlot(v: unknown): number {
    return (this.curve(v) - this.lo) / this.span;
  }

  private toData(p: number): number {
    const c = this.lo + p * this.span;
    return this.spec.log ? 10 ** c - 1 : c;
  }
}

/** Both axes for a choice of fields; the similarity plane keeps its shared, unstretched scale. */
export function axesFor(x: AxisKey, y: AxisKey, entries: readonly ArchiveEntry[]): [Axis, Axis] {
  const raw = (x === "pc1" || x === "pc2") && (y === "pc1" || y === "pc2");
  return [new Axis(AXES[x], entries, raw), new Axis(AXES[y], entries, raw)];
}

/** Smallest 1, 2 or 5 times a power of ten that is at least `min`. */
export function niceStep(min: number): number {
  const decade = 10 ** Math.floor(Math.log10(min));
  const ratio = min / decade;
  return decade * (ratio <= 1 ? 1 : ratio <= 2 ? 2 : ratio <= 5 ? 5 : 10);
}
