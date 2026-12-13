// Crafting tree panel (materials_plan.md 4.2): a layered DAG of the world's minerals and materials,
// tiers as columns, drawn as SVG. Plus a Charts tab with the economy over time.
import { Toggle } from "./controls";
import { MaterialCharts } from "./material-charts";
import { ENZYME_BITS, type MaterialsState, type TreeGraph } from "./materials";
import type { CraftingItem } from "./protocol";
import { clamp, fmtCompact, fmtFixed, fmtInt, h, loadPref, savePref, setText, throttle } from "./util";

const NODE_W = 196;
const NODE_H = 62;
const COL_W = NODE_W + 58;
const ROW_H = NODE_H + 14;
const PAD = 18;
const SPARK_POINTS = 30;
const LOCK_CELL = 3.6;
const LOCK_GAP = 0.6;
const PAINT_MS = 300;

type Tab = "tree" | "charts";

export interface CraftingActions {
  /** Shows the selected material in the heatmap and cell colouring. */
  showOnMap(id: number): void;
  /** The panel opened, closed or changed height. */
  onLayout(height: number): void;
}

const SVG = "http://www.w3.org/2000/svg";
function s<K extends keyof SVGElementTagNameMap>(
  tag: K,
  attrs: Record<string, string | number> = {},
  ...children: (SVGElement | string)[]
): SVGElementTagNameMap[K] {
  const el = document.createElementNS(SVG, tag);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, String(v));
  for (const c of children) el.append(c);
  return el;
}

interface NodeView {
  item: CraftingItem;
  g: SVGGElement;
  bg: SVGRectElement;
  stock: SVGTextElement;
  extra: SVGTextElement;
  spark: SVGPolylineElement | null;
  x: number;
  y: number;
}

interface EdgeView {
  from: number;
  to: number;
  path: SVGPathElement;
}

/** Positions of every item: column = tier, rows ordered by a few barycenter sweeps. */
export function layoutTree(graph: TreeGraph): { pos: { x: number; y: number }[]; width: number; height: number } {
  const cols: number[][] = Array.from({ length: graph.maxTier + 1 }, () => []);
  for (const item of graph.items) cols[item.tier]!.push(item.id);
  const y = new Map<number, number>();
  const place = () => {
    for (const col of cols) col.forEach((id, i) => y.set(id, i - (col.length - 1) / 2));
  };
  place();
  const mean = (ids: readonly number[]) => {
    const ys = ids.map((i) => y.get(i)).filter((v): v is number => v !== undefined);
    return ys.length ? ys.reduce((a, b) => a + b, 0) / ys.length : null;
  };
  const reorder = (col: number[], key: (id: number) => number | null) => {
    const keyed = col.map((id, i) => ({ id, k: key(id) ?? y.get(id) ?? i, i }));
    keyed.sort((a, b) => a.k - b.k || a.i - b.i);
    col.splice(0, col.length, ...keyed.map((e) => e.id));
    col.forEach((id, i) => y.set(id, i - (col.length - 1) / 2));
  };
  for (let sweep = 0; sweep < 4; sweep++) {
    for (let t = 1; t < cols.length; t++) reorder(cols[t]!, (id) => mean(graph.item(id)!.inputs));
    for (let t = cols.length - 2; t >= 0; t--) reorder(cols[t]!, (id) => mean(graph.children[id] ?? []));
  }
  const rows = Math.max(...cols.map((c) => c.length));
  const pos = new Array<{ x: number; y: number }>(graph.items.length);
  cols.forEach((col, t) =>
    col.forEach((id, i) => {
      pos[id] = { x: PAD + t * COL_W, y: PAD + (i + (rows - col.length) / 2) * ROW_H };
    }),
  );
  return { pos, width: PAD * 2 + (cols.length - 1) * COL_W + NODE_W, height: PAD * 2 + (rows - 1) * ROW_H + NODE_H };
}

/** Bottom dock over the live picture: the tree, or charts of the economy. */
export class CraftingPanel {
  private readonly tabs: Record<Tab, HTMLButtonElement>;
  private readonly bodies: Record<Tab, HTMLElement>;
  private readonly summary = h("p", { class: "crafting-summary" });
  private readonly scroller = h("div", { class: "crafting-scroll" });
  private readonly empty = h("p", { class: "panel-note crafting-empty" }, "This world has no materials.");
  private readonly tip = h("div", { class: "crafting-tip", role: "tooltip", hidden: true });
  private readonly selection = h("div", { class: "crafting-selection", hidden: true });
  private readonly selectionName = h("span");
  private readonly charts: MaterialCharts;
  private readonly fog: Toggle;
  private readonly byCapability: Toggle;
  private readonly edgeWidth: Toggle;
  private svg: SVGSVGElement | null = null;
  private nodes: NodeView[] = [];
  private edges: EdgeView[] = [];
  private hovered: number | null = null;
  private tab: Tab = loadPref<Tab>("crafting.tab", "tree") === "charts" ? "charts" : "tree";
  private openState = false;
  private readonly paintSoon = throttle(() => this.paint(), PAINT_MS);

  constructor(
    private readonly root: HTMLElement,
    private readonly toggle: HTMLButtonElement,
    private readonly state: MaterialsState,
    private readonly actions: CraftingActions,
  ) {
    this.fog = new Toggle("Fog of war", loadPref("crafting.fog", false), (on) => {
      savePref("crafting.fog", on);
      this.paint();
    });
    this.byCapability = new Toggle("Colour by capability", loadPref("crafting.capability", false), (on) => {
      savePref("crafting.capability", on);
      this.paint();
    });
    this.edgeWidth = new Toggle("Edges by crafts", loadPref("crafting.edges", true), (on) => {
      savePref("crafting.edges", on);
      this.paint();
    });
    this.charts = new MaterialCharts();

    const tab = (name: Tab, label: string) => {
      const b = h("button", { type: "button", role: "tab", id: `crafting-tab-${name}`, "aria-controls": `crafting-${name}` }, label);
      b.addEventListener("click", () => this.show(name));
      return b;
    };
    this.tabs = { tree: tab("tree", "Tree"), charts: tab("charts", "Charts") };
    this.bodies = {
      tree: h("div", { id: "crafting-tree", class: "crafting-body", role: "tabpanel", "aria-labelledby": "crafting-tab-tree" }, this.scroller, this.tip),
      charts: h("div", { id: "crafting-charts", class: "crafting-body", role: "tabpanel", "aria-labelledby": "crafting-tab-charts" }, this.charts.el),
    };

    const close = h("button", { type: "button", class: "icon-button", "aria-label": "Close crafting tree", title: "Close (T)" }, "×");
    close.addEventListener("click", () => this.setOpen(false));
    const showOnMap = h("button", { type: "button", title: "Heatmap and cell colours follow this material" }, "Show on Map");
    showOnMap.addEventListener("click", () => {
      if (this.state.selected !== null) this.actions.showOnMap(this.state.selected);
    });
    const clear = h("button", { type: "button", class: "icon-button", "aria-label": "Clear selection" }, "×");
    clear.addEventListener("click", () => this.state.select(null));
    this.selection.append(h("span", { class: "crafting-selected-label" }, "Selected"), this.selectionName, showOnMap, clear);

    root.append(
      h(
        "header",
        { class: "crafting-head" },
        h("div", { class: "crafting-title" }, h("h2", {}, "Crafting"), h("div", { class: "tabs", role: "tablist", "aria-label": "Crafting panel" }, this.tabs.tree, this.tabs.charts)),
        this.summary,
        h("div", { class: "crafting-tools" }, this.fog.el, this.byCapability.el, this.edgeWidth.el),
        this.selection,
        close,
      ),
      this.empty,
      this.bodies.tree,
      this.bodies.charts,
    );
    toggle.addEventListener("click", () => this.setOpen(!this.openState));
    root.addEventListener("pointerleave", () => this.hover(null));
    window.addEventListener("resize", () => this.reportLayout());

    state.listen({
      onTree: () => this.build(),
      onTelemetry: () => this.paintSoon(),
      onSelect: () => this.paint(),
    });
    this.build();
    this.show(this.tab);
    this.setOpen(false);
  }

  get open(): boolean {
    return this.openState;
  }

  setOpen(open: boolean): void {
    this.openState = open && this.state.active;
    this.root.hidden = !this.openState;
    this.toggle.setAttribute("aria-pressed", String(this.openState));
    document.body.classList.toggle("crafting-open", this.openState);
    if (this.openState) this.paint();
    this.reportLayout();
  }

  private reportLayout(): void {
    const height = this.openState ? this.root.getBoundingClientRect().height : 0;
    document.documentElement.style.setProperty("--crafting-h", `${Math.round(height)}px`);
    this.actions.onLayout(height);
  }

  private show(tab: Tab): void {
    this.tab = tab;
    savePref("crafting.tab", tab);
    for (const name of ["tree", "charts"] as const) {
      this.tabs[name].setAttribute("aria-selected", String(name === tab));
      this.bodies[name].hidden = name !== tab || !this.state.active;
    }
    this.fog.el.hidden = this.byCapability.el.hidden = this.edgeWidth.el.hidden = tab !== "tree";
    this.paint();
  }

  // --- Building ---------------------------------------------------------------------------------

  private build(): void {
    const graph = this.state.graph;
    this.toggle.hidden = !graph;
    this.empty.hidden = !!graph;
    this.nodes = [];
    this.edges = [];
    this.hovered = null;
    this.svg?.remove();
    this.svg = null;
    if (!graph) {
      this.setOpen(false);
      this.show(this.tab);
      return;
    }
    const { pos, width, height } = layoutTree(graph);
    const svg = s("svg", {
      class: "crafting-dag",
      width,
      height,
      viewBox: `0 0 ${width} ${height}`,
      role: "img",
      "aria-label": `Crafting tree: ${graph.items.length} items in ${graph.maxTier + 1} tiers`,
    });
    const defs = s("defs", {}, s("marker", { id: "craft-arrow", viewBox: "0 0 8 8", refX: 7, refY: 4, markerWidth: 7, markerHeight: 7, markerUnits: "userSpaceOnUse", orient: "auto-start-reverse" }, s("path", { d: "M0 0 8 4 0 8z", class: "craft-arrowhead" })));
    const columns = s("g", { class: "craft-columns" });
    for (let t = 0; t <= graph.maxTier; t++) {
      columns.append(s("text", { x: PAD + t * COL_W + NODE_W / 2, y: 11, class: "craft-col-label", "text-anchor": "middle" }, t === 0 ? "Minerals" : `Tier ${t}`));
    }
    const edgeLayer = s("g", { class: "craft-edges" });
    const nodeLayer = s("g", { class: "craft-nodes" });
    for (const item of graph.items) {
      const to = pos[item.id]!;
      item.inputs.forEach((input, k) => {
        const from = pos[input];
        if (!from) return;
        const x1 = from.x + NODE_W;
        const y1 = from.y + NODE_H / 2;
        const x2 = to.x - 3;
        const y2 = to.y + NODE_H / 2 + (k - (item.inputs.length - 1) / 2) * 9;
        const dx = Math.max(24, (x2 - x1) * 0.45);
        const path = s("path", { d: `M${x1} ${y1} C${x1 + dx} ${y1} ${x2 - dx} ${y2} ${x2} ${y2}`, class: "craft-edge", "marker-end": "url(#craft-arrow)" });
        edgeLayer.append(path);
        this.edges.push({ from: input, to: item.id, path });
      });
    }
    for (const item of graph.items) nodeLayer.append(this.node(item, pos[item.id]!));
    svg.append(defs, columns, edgeLayer, nodeLayer);
    svg.style.minHeight = `${height}px`;
    this.scroller.replaceChildren(svg);
    this.svg = svg;
    this.show(this.tab);
    this.paint();
  }

  private node(item: CraftingItem, at: { x: number; y: number }): SVGGElement {
    const mineral = item.kind === "mineral";
    const g = s("g", { class: `craft-node ${mineral ? "is-mineral" : "is-material"}`, transform: `translate(${at.x} ${at.y})`, tabindex: 0, role: "button", "aria-label": item.name });
    const bg = s("rect", { class: "craft-bg", width: NODE_W, height: NODE_H, rx: 8 });
    const chip = mineral
      ? s("path", { class: "craft-chip", d: "M14 9 20 15 14 21 8 15z", fill: item.color })
      : s("circle", { class: "craft-chip", cx: 14, cy: 15, r: 5.5, fill: item.color });
    const name = s("text", { class: "craft-name", x: 26, y: 19 }, item.name);
    const value = s("text", { class: "craft-a", x: NODE_W - 10, y: 19, "text-anchor": "end" }, mineral ? "1.00" : fmtFixed(item.a, 2));
    g.append(bg, chip, name, value);
    if (!mineral) {
      const bx = NODE_W - 62;
      g.append(
        s("rect", { class: "craft-arity", x: bx, y: 8, width: 15, height: 14, rx: 4 }),
        s("text", { class: "craft-arity-text", x: bx + 7.5, y: 18.5, "text-anchor": "middle" }, String(item.arity)),
      );
    }
    const stock = s("text", { class: "craft-stat", x: 10, y: 38 });
    const extra = s("text", { class: "craft-stat craft-muted", x: mineral ? NODE_W - 10 : 68, y: 38, "text-anchor": mineral ? "end" : "start" });
    g.append(stock, extra);
    let spark: SVGPolylineElement | null = null;
    if (!mineral) {
      spark = s("polyline", { class: "craft-spark", points: "" });
      g.append(s("rect", { class: "craft-spark-bg", x: NODE_W - 52, y: 28, width: 42, height: 13, rx: 2 }), spark);
      spark.append(s("title", {}, "Crafts per minute"));
      const lock = s("g", { class: "craft-lock", transform: `translate(10 47)` });
      for (let b = 0; b < ENZYME_BITS; b++) {
        const x = b * (LOCK_CELL + LOCK_GAP);
        const req = (item.require >>> b) & 1;
        const forb = (item.forbid >>> b) & 1;
        lock.append(s("rect", { x, y: 0, width: LOCK_CELL, height: 8, rx: 0.8, class: req ? "lock-req" : forb ? "lock-forbid" : "lock-free" }));
        if (forb) lock.append(s("path", { d: `M${x} 0 ${x + LOCK_CELL} 8M${x + LOCK_CELL} 0 ${x} 8`, class: "lock-cross" }));
      }
      g.append(lock, s("text", { class: "craft-genes", x: NODE_W - 10, y: 55, "text-anchor": "end" }, item.new_genes ? `+${item.new_genes} gene${item.new_genes === 1 ? "" : "s"}` : "no new"));
    } else {
      g.append(s("text", { class: "craft-genes", x: 10, y: 55 }, `${item.deposits} vein${item.deposits === 1 ? "" : "s"} · abundance ${fmtFixed(item.abundance, 2)}`));
    }
    g.addEventListener("pointerenter", (e) => {
      this.hover(item.id);
      this.placeTip(e);
    });
    g.addEventListener("pointermove", (e) => this.placeTip(e));
    g.addEventListener("pointerleave", () => this.hover(null));
    g.addEventListener("focus", () => this.hover(item.id));
    g.addEventListener("blur", () => this.hover(null));
    const pick = () => this.state.select(this.state.selected === item.id ? null : item.id);
    g.addEventListener("click", pick);
    g.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        pick();
        e.preventDefault();
        e.stopPropagation();
      }
    });
    this.nodes.push({ item, g, bg, stock, extra, spark, x: at.x, y: at.y });
    return g;
  }

  // --- Painting ---------------------------------------------------------------------------------

  private paint(): void {
    const graph = this.state.graph;
    const m = this.state.telemetry;
    const discovered = m?.discovered ?? 0;
    setText(this.toggle.querySelector(".badge") ?? h("span"), graph ? `${discovered}/${graph.materials}` : "");
    if (!graph) return;
    const share = m ? `${fmtFixed(m.material_energy_share * 100, 1)} %` : "–";
    setText(
      this.summary,
      m
        ? `Discovered ${discovered} / ${graph.materials} · deepest tier ${m.deepest_tier} of ${graph.maxTier} · materials energy ${share}`
        : `${graph.materials} materials · ${graph.tree.summary.num_minerals} minerals · tiers up to ${graph.maxTier} · waiting for telemetry`,
    );
    const sel = this.state.selected;
    this.selection.hidden = sel === null;
    if (sel !== null) setText(this.selectionName, graph.name(sel));
    if (!this.openState) return;
    if (this.tab === "charts") {
      this.charts.update(this.state);
      return;
    }

    const fog = this.fog.current;
    const pop = Math.max(1, this.state.pop);
    const maxCrafts = Math.max(1, ...(m?.crafted ?? [0]));
    const visible = (id: number) => !fog || this.state.discovered(id);
    for (const n of this.nodes) {
      const { item } = n;
      const id = item.id;
      const known = this.state.discovered(id);
      n.g.classList.toggle("is-undiscovered", !known);
      n.g.classList.toggle("is-selected", sel === id);
      n.g.style.display = visible(id) ? "" : "none";
      setText(n.stock, `${fmtCompact(this.state.stock(id))} u`);
      if (item.kind === "material") {
        const capable = m?.capable[id] ?? 0;
        setText(n.extra, m ? `${fmtPercent(capable / pop)} able` : "");
        const rates = this.state.craftRate(id, SPARK_POINTS);
        n.spark?.setAttribute("points", sparkPoints(rates, NODE_W - 51, 29, 40, 11));
        const tint = this.byCapability.current && m ? capabilityColor(capable / pop) : "";
        n.bg.style.fill = tint;
      } else {
        setText(n.extra, "");
        n.bg.style.fill = "";
      }
    }
    for (const e of this.edges) {
      e.path.style.display = visible(e.from) && visible(e.to) ? "" : "none";
      const crafts = m?.crafted[e.to] ?? 0;
      const w = this.edgeWidth.current && crafts > 0 ? 1.2 + 3.3 * (Math.log1p(crafts) / Math.log1p(maxCrafts)) : 1.2;
      e.path.style.strokeWidth = `${w}`;
      e.path.classList.toggle("is-used", crafts > 0);
    }
    this.paintFocus();
    if (this.hovered !== null && !this.tip.hidden) this.fillTip(this.hovered);
  }

  private hover(id: number | null): void {
    this.hovered = id;
    this.tip.hidden = id === null;
    if (id !== null) this.fillTip(id);
    this.paintFocus();
  }

  /** Lights the hovered item, its whole recipe path down to minerals, and everything made from it. */
  private paintFocus(): void {
    const graph = this.state.graph;
    const id = this.hovered;
    this.svg?.classList.toggle("has-focus", id !== null);
    if (!graph || id === null) {
      for (const n of this.nodes) n.g.classList.remove("is-lit");
      for (const e of this.edges) e.path.classList.remove("is-lit", "is-up", "is-down");
      return;
    }
    const up = new Set([id, ...graph.ancestors[id]!]);
    const down = new Set([id, ...graph.descendants[id]!]);
    for (const n of this.nodes) n.g.classList.toggle("is-lit", up.has(n.item.id) || down.has(n.item.id));
    for (const e of this.edges) {
      const isUp = up.has(e.to) && up.has(e.from);
      const isDown = down.has(e.from) && down.has(e.to);
      e.path.classList.toggle("is-lit", isUp || isDown);
      e.path.classList.toggle("is-up", isUp);
      e.path.classList.toggle("is-down", isDown && !isUp);
    }
  }

  private fillTip(id: number): void {
    const graph = this.state.graph;
    const item = graph?.item(id);
    if (!graph || !item) return;
    const m = this.state.telemetry;
    const rows: [string, string][] = [];
    if (item.kind === "material") {
      rows.push(["Recipe", graph.recipe(item)]);
      rows.push(["Value a", `${fmtFixed(item.a, 3)} (raw ${fmtFixed(item.a_raw, 3)}, ${fmtFixed(item.steps, 1)} steps)`]);
      rows.push(["Tier, arity", `${item.tier}, ${item.arity} inputs`]);
    } else {
      rows.push(["Deposits", `${item.deposits} vein${item.deposits === 1 ? "" : "s"}, abundance ${fmtFixed(item.abundance, 2)}`]);
      rows.push(["Used in", graph.children[id]!.map((c) => graph.name(c)).join(", ") || "nothing"]);
    }
    if (m) {
      rows.push(["Stock", `${fmtFixed(m.held[id] ?? 0, 1)} held · ${fmtFixed(m.ground[id] ?? 0, 1)} ground`]);
      if (item.kind === "material") {
        const capable = m.capable[id] ?? 0;
        rows.push(["Crafted", fmtInt(m.crafted[id] ?? 0)]);
        rows.push(["Capable", `${fmtInt(capable)} cells, ${fmtPercent(capable / Math.max(1, this.state.pop))}`]);
        const first = m.first_tick[id];
        rows.push(["Discovered", first == null ? "not yet" : `at tick ${fmtInt(first)}`]);
      }
    }
    if (item.kind === "material") {
      const parent = graph.lockParent(item);
      rows.push(["Lock", `${bitsOn(item.require)} genes on${item.forbid ? `, ${bitsOn(item.forbid)} off` : ""}`]);
      rows.push(["New genes", `${item.new_genes}${parent ? ` beyond ${parent.name}` : ""}`]);
    }
    this.tip.replaceChildren(
      h("header", {}, h("span", { class: "craft-tip-chip", style: `background:${item.color}` }), h("strong", {}, item.name), h("span", {}, item.kind === "mineral" ? "Mineral" : `Tier ${item.tier}`)),
      h("dl", {}, ...rows.flatMap(([k, v]) => [h("dt", {}, k), h("dd", {}, v)])),
    );
  }

  private placeTip(e: PointerEvent): void {
    const box = this.bodies.tree.getBoundingClientRect();
    const w = this.tip.offsetWidth || 260;
    const hgt = this.tip.offsetHeight || 140;
    let x = e.clientX - box.left + 16;
    if (x + w > box.width - 6) x = e.clientX - box.left - w - 16;
    const y = clamp(e.clientY - box.top - hgt / 2, 4, Math.max(4, box.height - hgt - 4));
    this.tip.style.left = `${Math.max(4, x)}px`;
    this.tip.style.top = `${y}px`;
  }
}

const bitsOn = (v: number) => {
  let n = 0;
  for (let b = 0; b < 32; b++) n += (v >>> b) & 1;
  return n;
};

export function fmtPercent(share: number): string {
  const p = share * 100;
  if (!Number.isFinite(p) || p <= 0) return "0 %";
  return `${p < 0.1 ? p.toFixed(2) : p < 10 ? p.toFixed(1) : p.toFixed(0)} %`;
}

/** Share of capable cells on a log scale, 0.01 % to 100 %, as a green tint over the panel. */
function capabilityColor(share: number): string {
  if (share <= 0) return "rgb(242 115 107 / 0.08)";
  const t = clamp((Math.log10(share) + 4) / 4, 0, 1);
  return `rgb(88 201 139 / ${(0.06 + 0.34 * t).toFixed(3)})`;
}

function sparkPoints(values: number[], x: number, y: number, w: number, hgt: number): string {
  if (values.length < 2) return "";
  const max = Math.max(...values, 1e-9);
  return values
    .map((v, i) => `${(x + (i / (values.length - 1)) * w).toFixed(1)},${(y + hgt - (v / max) * hgt).toFixed(1)}`)
    .join(" ");
}
