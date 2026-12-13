// Shared state of the materials system: the crafting tree, its derived graph, telemetry history and
// the material picked in the tree. Read by the crafting panel, HUD, inspector and drawer.
import type { CraftingItem, CraftingTree, EnergyLedger, MaterialsTelemetry } from "./protocol";

export const ENZYME_BITS = 32;
/** Inventory id of an empty slot. */
export const EMPTY_ITEM = 63;
/** Samples kept for charts; older ones are thinned out, so the whole run stays visible. */
const MAX_SAMPLES = 480;

/** Low to high tier; tier 0 (minerals) is the muted end. One hue family, light-to-dark on dark ground. */
export const TIER_RAMP = ["#56657a", "#5f7fa3", "#4f9fb8", "#4dbca6", "#7fd08a", "#c3dc72", "#f2c77f", "#f59d62", "#ef6f5c"];
export const tierColor = (tier: number): string => TIER_RAMP[Math.min(tier, TIER_RAMP.length - 1)] ?? "#56657a";

export const popcount = (v: number): number => {
  let n = v >>> 0;
  let c = 0;
  while (n) {
    n &= n - 1;
    c++;
  }
  return c;
};

export const canCraft = (enzymes: number, item: CraftingItem): boolean =>
  ((enzymes & item.require) >>> 0) === item.require >>> 0 && (enzymes & item.forbid) >>> 0 === 0;

/** Genes to flip before `enzymes` fits the lock: missing required plus present forbidden bits. */
export const geneDistance = (enzymes: number, item: CraftingItem): number =>
  popcount(item.require & ~enzymes) + popcount(item.forbid & enzymes);

export interface Sample {
  tick: number;
  /** Wall time, ms. */
  t: number;
  /** Held + ground units per tier. */
  stockByTier: number[];
  share: number;
  supply: number;
  crafted: number[];
  ledger: EnergyLedger | null;
}

/** The tree with its edges both ways and each item's full ancestry. */
export class TreeGraph {
  readonly items: CraftingItem[];
  readonly children: number[][];
  readonly ancestors: Set<number>[];
  readonly descendants: Set<number>[];
  readonly maxTier: number;
  readonly materials: number;

  constructor(readonly tree: CraftingTree) {
    this.items = tree.items;
    const n = this.items.length;
    this.children = Array.from({ length: n }, () => []);
    for (const item of this.items) for (const i of item.inputs) this.children[i]?.push(item.id);
    // Inputs always have smaller ids, so one pass in id order resolves the ancestry.
    this.ancestors = Array.from({ length: n }, () => new Set<number>());
    for (const item of this.items) {
      const set = this.ancestors[item.id]!;
      for (const i of item.inputs) {
        set.add(i);
        for (const a of this.ancestors[i] ?? []) set.add(a);
      }
    }
    this.descendants = Array.from({ length: n }, () => new Set<number>());
    for (const item of this.items) for (const a of this.ancestors[item.id]!) this.descendants[a]?.add(item.id);
    this.maxTier = this.items.reduce((m, i) => Math.max(m, i.tier), 0);
    this.materials = this.items.filter((i) => i.kind === "material").length;
  }

  item(id: number): CraftingItem | undefined {
    return this.items[id];
  }

  name(id: number): string {
    return this.items[id]?.name ?? `#${id}`;
  }

  recipe(item: CraftingItem): string {
    return item.inputs.map((i) => this.name(i)).join(" + ");
  }

  /** The highest-tier input whose lock this item's lock builds on (generator rule, 8.1). */
  lockParent(item: CraftingItem): CraftingItem | undefined {
    let best: CraftingItem | undefined;
    for (const id of item.inputs) {
      const c = this.items[id];
      if (!c) continue;
      if (!best || c.tier > best.tier || (c.tier === best.tier && (c.steps > best.steps || (c.steps === best.steps && c.id > best.id)))) best = c;
    }
    return best;
  }
}

export interface MaterialsListener {
  onTree?(graph: TreeGraph | null): void;
  onTelemetry?(m: MaterialsTelemetry | null): void;
  onSelect?(id: number | null): void;
}

/** One per page; everything materials-related subscribes to it. */
export class MaterialsState {
  graph: TreeGraph | null = null;
  telemetry: MaterialsTelemetry | null = null;
  selected: number | null = null;
  /** Live cells, for capability shares. */
  pop = 0;
  samples: Sample[] = [];
  /** Keep every `stride`-th telemetry message. */
  private stride = 1;
  private skipped = 0;
  private lastTick = -1;
  private readonly listeners: MaterialsListener[] = [];

  listen(l: MaterialsListener): void {
    this.listeners.push(l);
  }

  get active(): boolean {
    return this.graph !== null;
  }

  setTree(tree: CraftingTree | null): void {
    this.graph = tree && tree.items.length ? new TreeGraph(tree) : null;
    this.telemetry = null;
    this.samples = [];
    this.stride = 1;
    this.skipped = 0;
    this.lastTick = -1;
    if (this.selected !== null && !this.graph?.item(this.selected)) this.select(null);
    for (const l of this.listeners) l.onTree?.(this.graph);
  }

  /**
   * Takes the `materials` block of a telemetry message (absent without materials) and returns the
   * materials discovered since the previous one.
   */
  update(m: MaterialsTelemetry | undefined, tick: number, pop: number): CraftingItem[] {
    this.pop = pop;
    const previous = this.telemetry;
    this.telemetry = m ?? null;
    const found: CraftingItem[] = [];
    // A rewind or a new world starts the history again.
    if (tick < this.lastTick) {
      this.samples = [];
      this.stride = 1;
    }
    if (m && this.graph) {
      if (previous && tick >= this.lastTick) {
        m.first_tick.forEach((t, id) => {
          const item = this.graph?.item(id);
          if (t != null && previous.first_tick[id] == null && item?.kind === "material") found.push(item);
        });
      }
      if (tick !== this.lastTick) this.record(m, tick);
    }
    this.lastTick = tick;
    for (const l of this.listeners) l.onTelemetry?.(this.telemetry);
    return found;
  }

  select(id: number | null): void {
    if (id === this.selected) return;
    this.selected = id;
    for (const l of this.listeners) l.onSelect?.(id);
  }

  /** Units held plus lying on the ground. */
  stock(id: number): number {
    const m = this.telemetry;
    return m ? (m.held[id] ?? 0) + (m.ground[id] ?? 0) : 0;
  }

  discovered(id: number): boolean {
    const item = this.graph?.item(id);
    if (!item) return false;
    if (item.kind === "mineral") return true;
    return this.telemetry?.first_tick[id] != null;
  }

  /** Crafts per minute of each recent sample interval, oldest first. */
  craftRate(id: number, points: number): number[] {
    const s = this.samples.slice(-points - 1);
    const out: number[] = [];
    for (let i = 1; i < s.length; i++) {
      const a = s[i - 1]!;
      const b = s[i]!;
      const dt = Math.max(1, b.t - a.t) / 60_000;
      out.push(Math.max(0, (b.crafted[id] ?? 0) - (a.crafted[id] ?? 0)) / dt);
    }
    return out;
  }

  private record(m: MaterialsTelemetry, tick: number): void {
    if (++this.skipped < this.stride) return;
    this.skipped = 0;
    const graph = this.graph!;
    const stockByTier = new Array<number>(graph.maxTier + 1).fill(0);
    for (const item of graph.items) stockByTier[item.tier]! += (m.held[item.id] ?? 0) + (m.ground[item.id] ?? 0);
    this.samples.push({
      tick,
      t: performance.now(),
      stockByTier,
      share: m.material_energy_share,
      supply: m.supply_factor,
      crafted: m.crafted.slice(),
      ledger: m.ledger ?? null,
    });
    if (this.samples.length > MAX_SAMPLES) {
      this.samples = this.samples.filter((_, i) => i % 2 === 0);
      this.stride *= 2;
    }
  }
}
