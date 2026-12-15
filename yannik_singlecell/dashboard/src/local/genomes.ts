/**
 * How different the genomes of a world's cells are, from a random sample of live cells.
 *
 * A genome is the cell's network: int8 weights, four packed per word. Two genomes are compared by
 * the share of their weights that differ (Hamming distance): each mutation changes one weight, so
 * this is close to "mutations apart" until it saturates near 1 for unrelated genomes. Cells
 * closer than a threshold on average are grouped into strains by average-linkage clustering.
 */

/** What `World.genomes` resolves to. */
export interface GenomeSample {
  words: number;
  /** Live cells when the sample was taken. */
  live: number;
  slots: Uint32Array;
  x: Float32Array;
  y: Float32Array;
  lineage: Uint32Array;
  /** RGB8 colour the cell is drawn with (red in the low byte). */
  color: Uint32Array;
  /** `words` packed weight words per cell. */
  genomes: Uint32Array;
}

export interface Strain {
  /** Indices of the sampled cells in it. */
  members: number[];
  /** The member closest to all others on average: the strain's typical genome. */
  medoid: number;
  /** Mean share of weights that differ between two of its members (0 for one member). */
  spread: number;
  /** Display colour, kept for the same strain from sample to sample. */
  color: string;
}

export interface Diversity {
  /** Sampled cells. */
  n: number;
  live: number;
  weights: number;
  /** Mean share of weights that differ between two random cells. */
  meanDistance: number;
  /** Largest distance in the sample. */
  maxDistance: number;
  /** Largest first; strains of one cell included. */
  strains: Strain[];
  /**
   * Effective number of strains (inverse Simpson index): how many equally common strains would
   * give the same chance that two random cells are of one strain. Infinity when no two sampled
   * cells share one.
   */
  effective: number;
  /** Mean distance between two cells of different strains, over the main strains (each ≥ 2 cells). */
  between: number;
  /** Mean distance within a strain, over cells in strains of more than one. */
  within: number;
  /** Pairwise distance matrix, n × n. */
  distance: Float32Array;
  /**
   * Two coordinates per cell that keep the distances as well as two dimensions can (classical
   * MDS), on a log scale: strains apart in nearly every weight would otherwise hide all variety
   * within them.
   */
  embedding: Float32Array;
  /** Strain index of every sampled cell. */
  strainOf: Int32Array;
  threshold: number;
  /** Typical genome of each coloured strain, for matching the next sample's strains. */
  medoids: Map<string, Uint32Array>;
}

/** Strain threshold the atlas measures every trial with. */
export const TRIAL_THRESHOLD = 0.05;
/** Cells sampled at the end of a trial. */
export const TRIAL_SAMPLE = 256;

/** Strain colours, distinct on the dark ground; strains past them, and lone cells, are grey. */
export const STRAIN_COLORS = [
  "#f2c14e",
  "#5fb8f0",
  "#f0727a",
  "#7fd38a",
  "#c792ea",
  "#f59a55",
  "#4fd1c5",
  "#e7e1a0",
  "#ef8fc4",
  "#9aa6ff",
] as const;
export const OTHER_COLOR = "#68707e";

/** Weights that differ between the genome at word `ia` of `a` and the one at word `ib` of `b`. */
function differing(a: Uint32Array, ia: number, b: Uint32Array, ib: number, words: number): number {
  let differ = 0;
  for (let w = 0; w < words; w++) {
    let x = (a[ia + w]! ^ b[ib + w]!) >>> 0;
    if (x === 0) continue;
    // One bit per byte that is not zero, then count them.
    x |= x >>> 4;
    x |= x >>> 2;
    x |= x >>> 1;
    x &= 0x01010101;
    differ += Math.imul(x, 0x01010101) >>> 24;
  }
  return differ;
}

/**
 * Measures `sample`. `threshold` is the share of differing weights below which cells count as
 * one strain; `previous` keeps the colours of strains that are still there.
 */
export function analyse(sample: GenomeSample, threshold: number, previous: Diversity | null = null): Diversity {
  const n = sample.slots.length;
  const words = sample.words;
  const weights = words * 4;
  const distance = new Float32Array(n * n);
  let sum = 0;
  let max = 0;
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      const d = differing(sample.genomes, i * words, sample.genomes, j * words, words) / weights;
      distance[i * n + j] = d;
      distance[j * n + i] = d;
      sum += d;
      if (d > max) max = d;
    }
  }
  const pairs = (n * (n - 1)) / 2;
  const clusters = cluster(distance, n, threshold);
  const strainOf = new Int32Array(n);
  const strains: Strain[] = clusters
    .sort((a, b) => b.length - a.length)
    .map((members, s) => {
      for (const i of members) strainOf[i] = s;
      return { members, ...medoidOf(members, distance, n), color: OTHER_COLOR };
    });
  colorStrains(strains, sample, previous, threshold);

  // Effective number: unbiased estimate of the chance that two cells share a strain.
  let same = 0;
  for (const s of strains) same += s.members.length * (s.members.length - 1);
  const effective = same > 0 ? (n * (n - 1)) / same : Infinity;

  let between = 0;
  let betweenPairs = 0;
  let within = 0;
  let withinPairs = 0;
  for (let i = 0; i < n; i++) {
    const si = strainOf[i]!;
    const mainI = strains[si]!.members.length > 1;
    for (let j = i + 1; j < n; j++) {
      const d = distance[i * n + j]!;
      const sj = strainOf[j]!;
      if (si === sj) {
        within += d;
        withinPairs++;
      } else if (mainI && strains[sj]!.members.length > 1) {
        between += d;
        betweenPairs++;
      }
    }
  }
  return {
    n,
    live: sample.live,
    weights,
    meanDistance: pairs ? sum / pairs : 0,
    maxDistance: max,
    strains,
    effective,
    between: betweenPairs ? between / betweenPairs : NaN,
    within: withinPairs ? within / withinPairs : NaN,
    distance,
    embedding: embed(distance, n),
    strainOf,
    threshold,
    medoids: new Map(
      strains
        .filter((s) => s.color !== OTHER_COLOR)
        .map((s) => [s.color, sample.genomes.slice(s.medoid * words, (s.medoid + 1) * words)] as const),
    ),
  };
}

/** Average-linkage clusters whose members are closer than `threshold` to each other on average. */
function cluster(distance: Float32Array, n: number, threshold: number): number[][] {
  const d = Float64Array.from(distance);
  const members: (number[] | null)[] = Array.from({ length: n }, (_, i) => [i]);
  // Nearest other cluster of every cluster, refreshed when it merges.
  const near = new Int32Array(n);
  const nearD = new Float64Array(n);
  const refresh = (i: number) => {
    let best = -1;
    let bestD = Infinity;
    for (let j = 0; j < n; j++) {
      if (j === i || !members[j]) continue;
      const v = d[i * n + j]!;
      if (v < bestD) [best, bestD] = [j, v];
    }
    near[i] = best;
    nearD[i] = bestD;
  };
  for (let i = 0; i < n; i++) refresh(i);
  for (;;) {
    let a = -1;
    for (let i = 0; i < n; i++) if (members[i] && (a < 0 || nearD[i]! < nearD[a]!)) a = i;
    if (a < 0 || !(nearD[a]! <= threshold)) break;
    const b = near[a]!;
    const ma = members[a]!;
    const mb = members[b]!;
    const [na, nb] = [ma.length, mb.length];
    // Lance-Williams update for average linkage: `a` becomes the merged cluster.
    for (let k = 0; k < n; k++) {
      if (!members[k] || k === a || k === b) continue;
      const v = (na * d[a * n + k]! + nb * d[b * n + k]!) / (na + nb);
      d[a * n + k] = v;
      d[k * n + a] = v;
    }
    members[a] = ma.concat(mb);
    members[b] = null;
    for (let k = 0; k < n; k++) if (members[k] && (k === a || near[k] === a || near[k] === b)) refresh(k);
    // Others may now be nearer to the merged cluster than to their old neighbour.
    for (let k = 0; k < n; k++) {
      if (!members[k] || k === a) continue;
      const v = d[a * n + k]!;
      if (v < nearD[k]!) [near[k], nearD[k]] = [a, v];
    }
  }
  return members.filter((m): m is number[] => m !== null);
}

function medoidOf(members: number[], distance: Float32Array, n: number): { medoid: number; spread: number } {
  if (members.length === 1) return { medoid: members[0]!, spread: 0 };
  let medoid = members[0]!;
  let best = Infinity;
  let total = 0;
  for (const i of members) {
    let s = 0;
    for (const j of members) s += distance[i * n + j]!;
    total += s;
    if (s < best) [medoid, best] = [i, s];
  }
  const m = members.length;
  return { medoid, spread: total / (m * (m - 1)) };
}

/**
 * Gives the strains of more than one cell their colours, largest first: the colour of the
 * previous sample's strain whose typical genome is within the threshold, when there is one.
 */
function colorStrains(strains: Strain[], sample: GenomeSample, previous: Diversity | null, threshold: number): void {
  const words = sample.words;
  const weights = words * 4;
  const old = previous?.medoids ?? new Map<string, Uint32Array>();
  const taken = new Set<string>();
  for (const strain of strains) {
    if (strain.members.length < 2) continue;
    let pick: string | null = null;
    let bestD = Infinity;
    for (const [color, genome] of old) {
      if (taken.has(color)) continue;
      const d = differing(sample.genomes, strain.medoid * words, genome, 0, words) / weights;
      if (d <= threshold && d < bestD) [pick, bestD] = [color, d];
    }
    // A colour no strain had last time, so a new strain is not mistaken for an old one.
    pick ??= STRAIN_COLORS.find((c) => !taken.has(c) && !old.has(c)) ?? STRAIN_COLORS.find((c) => !taken.has(c)) ?? null;
    if (!pick) break;
    strain.color = pick;
    taken.add(pick);
  }
}

/** Distance that the embedding still tells apart from zero: about one weight in a hundred. */
const EMBED_SCALE = 0.01;

/** Classical multidimensional scaling of log distances to two dimensions, by power iteration. */
function embed(distance: Float32Array, n: number): Float32Array {
  const out = new Float32Array(2 * n);
  if (n < 2) return out;
  // B = -1/2 J D² J.
  const b = new Float64Array(n * n);
  const rowMean = new Float64Array(n);
  let all = 0;
  for (let i = 0; i < n; i++) {
    let s = 0;
    for (let j = 0; j < n; j++) {
      const v = Math.log1p(distance[i * n + j]! / EMBED_SCALE) ** 2;
      b[i * n + j] = v;
      s += v;
    }
    rowMean[i] = s / n;
    all += s;
  }
  all /= n * n;
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) b[i * n + j] = -0.5 * (b[i * n + j]! - rowMean[i]! - rowMean[j]! + all);

  const vectors: Float64Array[] = [];
  for (let axis = 0; axis < 2; axis++) {
    // A fixed start keeps the picture from flipping between samples of the same world.
    let v = Float64Array.from({ length: n }, (_, i) => Math.sin(1 + i * (axis + 1.618)));
    let value = 0;
    for (let it = 0; it < 80; it++) {
      for (const u of vectors) {
        let dot = 0;
        for (let i = 0; i < n; i++) dot += u[i]! * v[i]!;
        for (let i = 0; i < n; i++) v[i] = v[i]! - dot * u[i]!;
      }
      const next = new Float64Array(n);
      for (let i = 0; i < n; i++) {
        let s = 0;
        for (let j = 0; j < n; j++) s += b[i * n + j]! * v[j]!;
        next[i] = s;
      }
      let norm = 0;
      for (let i = 0; i < n; i++) norm += next[i]! ** 2;
      norm = Math.sqrt(norm);
      if (norm < 1e-12) break;
      value = norm;
      for (let i = 0; i < n; i++) next[i] = next[i]! / norm;
      v = next;
    }
    // Point the larger half of the cells the same way every time.
    let skew = 0;
    for (let i = 0; i < n; i++) skew += v[i]! ** 3;
    if (skew < 0) for (let i = 0; i < n; i++) v[i] = -v[i]!;
    vectors.push(v);
    const scale = Math.sqrt(Math.max(0, value));
    for (let i = 0; i < n; i++) out[2 * i + axis] = v[i]! * scale;
  }
  return out;
}
