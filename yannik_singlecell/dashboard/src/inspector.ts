import { ENZYME_BITS, canCraft, geneDistance, type MaterialsState, type TreeGraph } from "./materials";
import type { CellInspect, CellMaterialsInspect, CraftingItem } from "./protocol";
import { clamp, fmtFixed, fmtInt, h } from "./util";

const REPLY_TIMEOUT_MS = 4000;
const EDGE = 12;

/** Floating card for the cell under the last right-click. */
export class Inspector {
  private readonly title = h("h2", {});
  private readonly body = h("div", { class: "inspector-body" });
  private anchor = { x: 0, y: 0 };
  private timer: number | undefined;

  constructor(
    private readonly root: HTMLElement,
    private readonly materials: MaterialsState,
  ) {
    const close = h("button", { type: "button", class: "icon-button", "aria-label": "Close inspector" }, "×");
    close.addEventListener("click", () => this.close());
    root.append(h("header", {}, this.title, close), this.body);
    window.addEventListener("resize", () => this.place());
  }

  get pending(): boolean {
    return this.timer !== undefined;
  }

  open(clientX: number, clientY: number): void {
    this.anchor = { x: clientX, y: clientY };
    this.settle();
    this.timer = window.setTimeout(() => {
      this.settle();
      this.message("Cell inspector", "The server did not answer. Right-click again to retry.");
    }, REPLY_TIMEOUT_MS);
    this.message("Cell inspector", "Reading cell…");
    this.root.hidden = false;
    this.place();
  }

  close(): void {
    this.settle();
    this.root.hidden = true;
  }

  show(cell: CellInspect): void {
    this.settle();
    if (this.root.hidden) return;
    if (!cell.alive) {
      this.message("No living cell", "Nothing alive under that point. Zoom in and try a cell body.");
      return;
    }
    this.title.textContent = `Cell ${cell.slot_id}`;
    const heading = (Math.atan2(cell.polarity[1], cell.polarity[0]) * 180) / Math.PI;
    this.body.replaceChildren(
      facts([
        ["Lineage", String(cell.lineage_id)],
        ["Energy", fmtFixed(cell.energy, 3)],
        ["Age", fmtInt(cell.age)],
        ["Position", `${fmtFixed(cell.pos[0], 1)}, ${fmtFixed(cell.pos[1], 1)}`],
        ["Speed", fmtFixed(Math.hypot(cell.vel[0], cell.vel[1]), 3)],
        ["Heading", `${fmtFixed(heading, 0)}°`],
        ["Target density", fmtFixed(cell.target_density, 3)],
      ]),
      ...(cell.materials && this.materials.graph ? materialsBlock(cell.materials, this.materials.graph) : []),
      bars(`Hidden state (${cell.hidden.length} neurons)`, cell.hidden.map((v, i) => [`h${i}`, v])),
      bars("Affinity", cell.affinity.map((v, i) => [`M${i}`, v])),
    );
    this.place();
  }

  private message(title: string, text: string): void {
    this.title.textContent = title;
    this.body.replaceChildren(h("p", { class: "note" }, text));
    this.place();
  }

  private settle(): void {
    window.clearTimeout(this.timer);
    this.timer = undefined;
  }

  /** Beside the click, flipped or clamped to stay on screen. */
  private place(): void {
    if (this.root.hidden) return;
    const { offsetWidth: w, offsetHeight: hgt } = this.root;
    const right = this.anchor.x + 22;
    const left = right + w + EDGE > window.innerWidth ? this.anchor.x - 22 - w : right;
    const top = clamp(this.anchor.y - 40, EDGE, Math.max(EDGE, window.innerHeight - hgt - EDGE));
    this.root.style.left = `${clamp(left, EDGE, Math.max(EDGE, window.innerWidth - w - EDGE))}px`;
    this.root.style.top = `${top}px`;
  }
}

function facts(rows: [string, string][]): HTMLElement {
  return h("dl", { class: "facts" }, ...rows.flatMap(([k, v]) => [h("dt", {}, k), h("dd", {}, v)]));
}

/** Diverging bars over [-1, 1], zero in the middle; every value is also printed. */
function bars(title: string, rows: [string, number][]): HTMLElement {
  return h(
    "section",
    { class: "bars" },
    h("h3", {}, title, h("span", {}, "−1 to 1")),
    ...rows.map(([label, value]) => {
      const v = Number.isFinite(value) ? clamp(value, -1, 1) : 0;
      const fill = h("span", { class: `bar-fill ${v < 0 ? "negative" : "positive"}` });
      fill.style.width = `${Math.abs(v) * 50}%`;
      return h(
        "div",
        { class: "bar-row" },
        h("span", { class: "bar-label" }, label),
        h("span", { class: "bar-track", "aria-hidden": "true" }, fill),
        h("span", { class: "bar-value" }, fmtFixed(value, 2).replace("-", "−")),
      );
    }),
  );
}

/** Exchange output thresholds (materials_plan.md 8.6). */
const EXCHANGE = 0.25;
const MAX_LISTED = 6;

/** Inventory, exchange state, crafting hints and enzyme genes of a cell in a materials world. */
function materialsBlock(m: CellMaterialsInspect, graph: TreeGraph): HTMLElement[] {
  const held = new Map<number, number>();
  for (const slot of m.slots) if (slot) held.set(slot.id, (held.get(slot.id) ?? 0) + slot.amount);
  const chips = h(
    "div",
    { class: "inv-slots" },
    ...Array.from({ length: 4 }, (_, i) => {
      const slot = m.slots[i] ?? null;
      const item = slot ? graph.item(slot.id) : undefined;
      const selected = i === m.selected_slot;
      if (!slot || !item) return h("span", { class: `inv-slot is-empty${selected ? " is-selected" : ""}` }, "empty");
      return h(
        "span",
        { class: `inv-slot${selected ? " is-selected" : ""}`, title: `${item.name}: ${fmtFixed(slot.amount, 3)} units, a = ${fmtFixed(item.a, 3)}` },
        h("i", { class: item.kind === "mineral" ? "inv-chip is-mineral" : "inv-chip", style: `background:${item.color}` }),
        h("b", {}, item.name),
        h("span", {}, `${fmtFixed(slot.amount, 2)} · a ${fmtFixed(item.a, 2)}`),
      );
    }),
  );
  const role = m.exchange > EXCHANGE ? "Accepting" : m.exchange < -EXCHANGE ? "Offering" : "Neutral";

  // Recipes the inventory completes, else the closest one.
  const ready = (item: CraftingItem) => item.inputs.every((i) => (held.get(i) ?? 0) >= 1);
  const materials = graph.items.filter((i) => i.kind === "material");
  const craftable = materials.filter((i) => ready(i) && canCraft(m.enzymes, i));
  let hint: string;
  if (craftable.length) hint = `Can craft → ${craftable.map((i) => i.name).join(", ")}`;
  else {
    const touched = materials.filter((i) => i.inputs.some((x) => held.has(x)));
    const missing = (i: CraftingItem) => i.inputs.filter((x) => (held.get(x) ?? 0) < 1);
    const byGap = (list: CraftingItem[]) =>
      list.slice().sort((a, b) => missing(a).length - missing(b).length || a.tier - b.tier)[0];
    const best = byGap(touched.filter((i) => canCraft(m.enzymes, i))) ?? byGap(touched);
    if (!best) hint = held.size ? "Holds nothing that goes into a recipe." : "Inventory empty.";
    else if (!missing(best).length) hint = `Has the inputs for ${best.name}, but its genes do not fit the lock.`;
    else {
      const genes = canCraft(m.enzymes, best) ? "" : " (genes do not fit)";
      hint = `Missing: ${missing(best).map((x) => graph.name(x)).join(", ")} for ${best.name}${genes}`;
    }
  }

  const allowed = materials.filter((i) => canCraft(m.enzymes, i));
  const near = materials.filter((i) => geneDistance(m.enzymes, i) === 1);
  const list = (items: CraftingItem[]) =>
    items.length
      ? `${items.slice(0, MAX_LISTED).map((i) => i.name).join(", ")}${items.length > MAX_LISTED ? ` +${items.length - MAX_LISTED}` : ""}`
      : "none";
  const genes = h(
    "div",
    { class: "gene-strip", "aria-label": `Enzyme genes ${(m.enzymes >>> 0).toString(2).padStart(ENZYME_BITS, "0")}` },
    ...Array.from({ length: ENZYME_BITS }, (_, b) => h("span", { class: (m.enzymes >>> b) & 1 ? "is-on" : "", title: `Gene ${b}` })),
  );
  return [
    h(
      "section",
      { class: "inv" },
      h("h3", {}, "Inventory", h("span", {}, role)),
      chips,
      h("p", { class: "note" }, hint),
    ),
    h(
      "section",
      { class: "inv" },
      h("h3", {}, "Enzyme genes", h("span", {}, `${allowed.length} of ${materials.length} craftable`)),
      genes,
      facts([
        ["Genes allow", list(allowed)],
        ["1 gene away", list(near)],
      ]),
    ),
  ];
}
