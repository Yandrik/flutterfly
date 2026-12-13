import type { ArchiveEntry } from "./protocol";
import { clamp, fmtFixed, fmtInt, fmtSigned } from "./util";

export type MetricKey =
  | "lifeform_score"
  | "butterfly_score"
  | "oe_score"
  | "symmetry_score"
  | "generation"
  /** Deepest crafted tier of worlds with materials; absent in other archives. */
  | "max_tier_crafted";

export interface Metric {
  key: MetricKey;
  label: string;
  /** Low to high. Even the low end keeps about 3:1 contrast on the dark ground. */
  ramp: readonly string[];
  format(v: number): string;
}

export const METRICS: Record<MetricKey, Metric> = {
  lifeform_score: {
    key: "lifeform_score",
    label: "Lifeform",
    ramp: ["#3f6b55", "#3f8f63", "#4fb36a", "#7fd070", "#b7e77a", "#f1f7a0"],
    format: (v) => fmtFixed(v, 2),
  },
  butterfly_score: {
    key: "butterfly_score",
    label: "Butterfly",
    ramp: ["#6f45c0", "#a43fb2", "#d3508f", "#f0756a", "#fba650", "#f8e67e"],
    format: (v) => fmtSigned(v, 2),
  },
  oe_score: {
    key: "oe_score",
    label: "Open-endedness",
    ramp: ["#4a5aa8", "#31809f", "#2ba59a", "#57c878", "#a8dd52", "#f6ee66"],
    format: (v) => fmtFixed(v, 3),
  },
  symmetry_score: {
    key: "symmetry_score",
    label: "Symmetry",
    ramp: ["#465c92", "#3f78b4", "#4aa0d0", "#7accdf", "#d3f4f1"],
    format: (v) => fmtFixed(v, 3),
  },
  generation: {
    key: "generation",
    label: "Generation",
    ramp: ["#77604a", "#a37d4c", "#d1a05c", "#f2c77f", "#fff1d6"],
    format: fmtInt,
  },
  max_tier_crafted: {
    key: "max_tier_crafted",
    label: "Max tier crafted",
    ramp: ["#56657a", "#4f9fb8", "#4dbca6", "#7fd08a", "#c3dc72", "#f2c77f", "#f59d62"],
    format: fmtInt,
  },
};

/** Whether any entry has a crafted-tier value, i.e. the archive has materials worlds. */
export const hasMaterials = (entries: readonly ArchiveEntry[]): boolean =>
  entries.some((e) => typeof e.max_tier_crafted === "number");

const MISSING_COLOR = "#5b6475";
const STEPS = 64;

/** Finite values as they are, anything else as the lowest rank. */
export const rankValue = (v: unknown): number =>
  typeof v === "number" && Number.isFinite(v) ? v : -Infinity;

/** The score an archive is led by: the lifeform score, or Butterfly in archives from before it. */
export const leadMetric = (entries: readonly ArchiveEntry[]): Metric =>
  METRICS[entries.some((e) => Number.isFinite(e.lifeform_score)) ? "lifeform_score" : "butterfly_score"];

/** `key`, except that an archive without lifeform scores is shown by Butterfly instead. */
export const usableMetric = <K extends string>(key: K, entries: readonly ArchiveEntry[]): K | "butterfly_score" =>
  key === "lifeform_score" || (key === "max_tier_crafted" && !hasMaterials(entries))
    ? (leadMetric(entries).key as K | "butterfly_score")
    : key;

export const isActive = (e: ArchiveEntry): boolean => e.status !== "retired";

/** Maps a metric to colour over the range of the active entries; filters never change it. */
export class ColorScale {
  readonly lo: number;
  readonly hi: number;
  private readonly lut: string[];

  constructor(
    readonly metric: Metric,
    entries: readonly ArchiveEntry[],
  ) {
    const finite = (list: readonly ArchiveEntry[]) =>
      list.map((e) => rankValue(e[metric.key])).filter(Number.isFinite);
    let values = finite(entries.filter(isActive));
    if (!values.length) values = finite(entries);
    this.lo = values.reduce((a, b) => Math.min(a, b), Infinity);
    this.hi = values.reduce((a, b) => Math.max(a, b), -Infinity);
    this.lut = Array.from({ length: STEPS }, (_, i) => mix(metric.ramp, i / (STEPS - 1)));
  }

  get empty(): boolean {
    return this.lo > this.hi;
  }

  /** Position in the range, 0 to 1. A single value sits at the top. */
  position(e: ArchiveEntry): number {
    const v = rankValue(e[this.metric.key]);
    if (!Number.isFinite(v) || this.empty) return 0;
    return this.hi === this.lo ? 1 : clamp((v - this.lo) / (this.hi - this.lo), 0, 1);
  }

  color(e: ArchiveEntry): string {
    if (!Number.isFinite(rankValue(e[this.metric.key]))) return MISSING_COLOR;
    return this.lut[Math.round(this.position(e) * (STEPS - 1))] ?? MISSING_COLOR;
  }

  get gradient(): string {
    return `linear-gradient(90deg, ${this.metric.ramp.join(", ")})`;
  }
}

function mix(ramp: readonly string[], t: number): string {
  const p = t * (ramp.length - 1);
  const i = Math.min(Math.floor(p), ramp.length - 2);
  const a = channels(ramp[i] ?? MISSING_COLOR);
  const b = channels(ramp[i + 1] ?? MISSING_COLOR);
  return `#${a.map((v, c) => hex(v + ((b[c] ?? v) - v) * (p - i))).join("")}`;
}

const channels = (color: string): number[] =>
  [1, 3, 5].map((i) => Number.parseInt(color.slice(i, i + 2), 16));
const hex = (v: number): string => Math.round(v).toString(16).padStart(2, "0");
