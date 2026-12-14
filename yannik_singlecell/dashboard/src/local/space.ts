/**
 * The levers a sweep searches and how they are drawn and mutated: a port of the evaluator's
 * `search_space.py` over its default ranges (`search_ranges.json`, shared with it), for the
 * browser's own random tries and evolution.
 */
import RANGES from "../../../evaluator/src/flutterfly_eval/search_ranges.json";

type Value = string | number | boolean | number[];
export type SimConfig = Record<string, unknown>;

interface Spec {
  key: string;
  kind: "linear" | "log" | "int" | "int_log" | "choice" | "chirality" | "scale";
  default: (string | number | boolean)[];
  options?: { value: string | number | boolean; weight: number }[];
  requires?: "food" | "food_oases" | "predation" | "adhesion";
  zero_share?: number;
}

interface Param {
  key: string;
  decode(u: number): Value;
  /** Unit position of a value; NaN when the value is not in the range. */
  encode(v: Value): number;
  discrete: boolean;
  fixed: boolean;
  requires?: Spec["requires"];
}

/** Defaults of the eight morphogen decay rates, scaled together by `decay_morphogens`. */
const MORPHOGEN_DECAY = [0.06, 0.03, 0.014, 0.018, 0.008, 0.0038, 0.005, 0.002];
/** The thermostat scales ambient energy up to 10x, so a modest floor keeps life going without oases. */
const MIN_AMBIENT_WITHOUT_OASES = 0.004;
const SIM_MAX_CELLS = 4_194_304;

/** A sweep's world at full size; smaller worlds keep the densities. */
const FULL = { grid: 512, minPop: 30_000, maxPop: 90_000, founders: 12_000 };

const sig = (x: number): number => Number(x.toPrecision(5));

function linear(lo: number, hi: number): Pick<Param, "decode" | "encode"> {
  return { decode: (u) => sig(lo + u * (hi - lo)), encode: (v) => ((v as number) - lo) / (hi - lo) };
}

function build(spec: Spec): Param {
  const base = { key: spec.key, requires: spec.requires, discrete: false, fixed: false };
  if (spec.kind === "choice") {
    const options = (spec.options ?? [])
      .filter((o) => spec.default.some((d) => d === o.value))
      .flatMap((o) => Array<Value>(o.weight).fill(o.value));
    const n = options.length;
    return {
      ...base,
      discrete: true,
      fixed: new Set(options.map((o) => JSON.stringify(o))).size === 1,
      decode: (u) => options[Math.min(Math.floor(u * n), n - 1)] as Value,
      encode: (v) => {
        const i = options.findIndex((o) => o === v);
        return i < 0 ? NaN : (i + 0.5) / n;
      },
    };
  }
  const [lo, hi] = spec.default as [number, number];
  if (lo === hi) return { ...base, fixed: true, decode: () => lo, encode: () => 0.5 };
  switch (spec.kind) {
    case "linear":
      return { ...base, ...linear(lo, hi) };
    case "log": {
      if (lo <= 0) return { ...base, ...linear(lo, hi) };
      const ratio = Math.log(hi / lo);
      return { ...base, decode: (u) => sig(lo * Math.exp(u * ratio)), encode: (v) => Math.log((v as number) / lo) / ratio };
    }
    case "int": {
      const span = hi - lo + 1;
      return { ...base, decode: (u) => Math.min(hi, lo + Math.floor(u * span)), encode: (v) => ((v as number) - lo + 0.5) / span };
    }
    case "int_log": {
      const ratio = Math.log(hi / lo);
      return {
        ...base,
        decode: (u) => Math.max(lo, Math.min(hi, Math.round(lo * Math.exp(u * ratio)))),
        encode: (v) => Math.log(Math.max(v as number, 1e-9) / lo) / ratio,
      };
    }
    case "scale": {
      const ratio = Math.log(hi / lo);
      return {
        ...base,
        decode: (u) => MORPHOGEN_DECAY.map((d) => sig(d * lo * Math.exp(u * ratio))),
        encode: (v) => Math.log((v as number[])[0]! / MORPHOGEN_DECAY[0]! / lo) / ratio,
      };
    }
    case "chirality":
      return { ...base, ...chirality(lo, hi, spec.zero_share ?? 0.6) };
  }
}

/** Exactly 0 for `zeroShare` of the range, signed at the ends in proportion to their length. */
function chirality(lo: number, hi: number, zeroShare: number): Pick<Param, "decode" | "encode"> {
  if (lo > 0 || hi < 0) return linear(lo, hi);
  const [neg, pos] = [-lo, hi];
  const signed = neg + pos > 0 ? 1 - zeroShare : 0;
  const sn = signed ? (signed * neg) / (neg + pos) : 0;
  const sp = signed ? (signed * pos) / (neg + pos) : 0;
  return {
    decode: (u) => (sn && u < sn ? sig((lo * (sn - u)) / sn) : sp && u > 1 - sp ? sig((hi * (u - 1 + sp)) / sp) : 0),
    encode: (raw) => {
      const v = raw as number;
      if (v === 0) return sn + (1 - sn - sp) / 2;
      return v < 0 ? sn - (sn * v) / lo : 1 - sp + (sp * v) / hi;
    },
  };
}

const PARAMS: Param[] = (RANGES.params as unknown as Spec[]).map(build);

/** Whether a lever does anything in a world with `cfg`. */
function active(param: Param, cfg: SimConfig): boolean {
  const food = Boolean(cfg.food_particles);
  switch (param.requires) {
    case "food":
      return food;
    case "food_oases":
      return food && (cfg.food_spawn ?? "uniform") !== "uniform";
    case "predation":
      return Boolean(cfg.predation);
    case "adhesion":
      return Boolean(cfg.adhesion);
    default:
      return true;
  }
}

/** A seeded generator, so a trial can be drawn again from its number. */
export function rng(seed: string | number): () => number {
  let h = 2166136261;
  for (const ch of String(seed)) h = Math.imul(h ^ ch.charCodeAt(0), 16777619);
  let a = h >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function gauss(random: () => number): number {
  return Math.sqrt(-2 * Math.log(1 - random())) * Math.cos(2 * Math.PI * random());
}

/** Area of a trial world: 1 is a sweep's 512² world, ¼ halves its side. */
export type TrialScale = 1 | 0.25 | 0.0625;

function sizing(scale: TrialScale) {
  const side = Math.round(Math.sqrt(scale) * FULL.grid);
  const area = (side / FULL.grid) ** 2;
  return {
    grid: side,
    minPop: Math.round(FULL.minPop * area),
    maxPop: Math.round(FULL.maxPop * area),
    founders: Math.round(FULL.founders * area),
    step: area >= 1 ? 1000 : area >= 0.25 ? 250 : 50,
  };
}

/** The fields that follow from the searched ones: size, population and seed. */
function finalize(raw: SimConfig, scale: TrialScale, name: string, seed: number, random: () => number): SimConfig {
  const size = sizing(scale);
  const cfg: SimConfig = { ...raw };
  if (cfg.num_oases === 0) cfg.ambient_energy = Math.max(Number(cfg.ambient_energy), MIN_AMBIENT_WITHOUT_OASES);
  // The population target is relative to the world, so a child keeps its parent's density.
  let fill = Number(cfg.target_fill);
  if (!(fill >= 0 && fill <= 1)) fill = random();
  cfg.target_fill = fill;
  const target = Math.round((size.minPop + fill * (size.maxPop - size.minPop)) / size.step) * size.step;
  const uniform = Math.max(1, Math.round(0.72 * target));
  let initial = cfg.init_mode === "clonal" ? Math.min(size.founders, uniform) : uniform;
  const needed = Math.max(Math.ceil(target * 1.28), initial);
  const maxCells = Math.min(SIM_MAX_CELLS, Math.max(1024, Math.ceil(needed / 1024) * 1024));
  initial = Math.min(initial, maxCells);
  return { ...cfg, preset_name: name, seed, grid_size: size.grid, target_pop: target, max_cells: maxCells, initial_pop: initial };
}

/** Removes what the browser adds and the engine does not know. */
export function simConfig(cfg: SimConfig): SimConfig {
  const { target_fill: _, ...rest } = cfg;
  return rest;
}

/** A random world from the default ranges. */
export function randomConfig(random: () => number, scale: TrialScale): SimConfig {
  const raw: SimConfig = {};
  for (const param of PARAMS) raw[param.key] = param.decode(random());
  const seed = Math.floor(random() * 2 ** 31);
  return finalize(raw, scale, `g0_${String(raw.init_mode)}_${String(raw.sensor_frame)}`, seed, random);
}

/**
 * `parent` with 2 to 5 of its free levers changed: Gaussian steps of `strength` in the unit
 * range of each lever, a fresh draw for choices. The child gets a new seed.
 */
export function mutate(parent: SimConfig, random: () => number, generation: number, scale: TrialScale, strength = 0.15): SimConfig {
  const child: SimConfig = { ...parent };
  for (const param of PARAMS) if (!(param.key in child)) child[param.key] = param.decode(random());
  const free = PARAMS.filter((p) => !p.fixed && active(p, child));
  const count = Math.min(free.length, 2 + Math.floor(random() * 4));
  for (let i = free.length - 1; i > 0; i--) {
    const j = Math.floor(random() * (i + 1));
    [free[i], free[j]] = [free[j]!, free[i]!];
  }
  for (const param of free.slice(0, count)) {
    const old = child[param.key] as Value;
    for (let attempt = 0; attempt < 16; attempt++) {
      let u: number;
      if (param.discrete) u = random();
      else {
        const at = param.encode(old);
        u = Math.min(Math.max((Number.isFinite(at) ? Math.min(Math.max(at, 0), 1) : random()) + gauss(random) * strength, 0), 1);
        // The zero plateau of chirality is wider than a step, so also jump out of it.
        if (param.key === "chirality_scale" && random() < 0.4) u = random();
      }
      const next = param.decode(u);
      if (JSON.stringify(next) !== JSON.stringify(old)) {
        child[param.key] = next;
        break;
      }
    }
  }
  if (random() < 0.3) child.target_fill = Math.min(1, Math.max(0, Number(child.target_fill ?? 0.5) + gauss(random) * strength));
  const seed = Math.floor(random() * 2 ** 31);
  return finalize(child, scale, `g${generation}_${String(child.init_mode)}_${String(child.sensor_frame)}`, seed, random);
}

/** A preset's config as a trial of its own, at `scale` of a sweep's world. */
export function presetTrial(preset: SimConfig, scale: TrialScale): SimConfig {
  const size = sizing(scale);
  const grid = Number(preset.grid_size);
  const area = (size.grid / grid) ** 2;
  const fill = (Number(preset.target_pop) * (FULL.grid / grid) ** 2 - FULL.minPop) / (FULL.maxPop - FULL.minPop);
  const cfg: SimConfig = { ...preset, target_fill: Math.min(1, Math.max(0, fill)) };
  for (const key of ["max_cells", "target_pop", "initial_pop"]) cfg[key] = Math.max(1, Math.round(Number(preset[key]) * area));
  cfg.max_cells = Math.max(1024, Number(cfg.max_cells));
  cfg.grid_size = size.grid;
  return cfg;
}
