import type { CellInspect } from "./protocol";
import { clamp, fmtFixed, fmtInt, h } from "./util";

const REPLY_TIMEOUT_MS = 4000;
const EDGE = 12;

/** Floating card for the cell under the last right-click. */
export class Inspector {
  private readonly title = h("h2", {});
  private readonly body = h("div", { class: "inspector-body" });
  private anchor = { x: 0, y: 0 };
  private timer: number | undefined;

  /** Called for "Fork from this cell"; the button shows only while `canFork` says so. */
  constructor(
    private readonly root: HTMLElement,
    private readonly fork?: { canFork(): boolean; onFork(cell: CellInspect): void },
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
    this.title.textContent = `Cell #${cell.cell_id}`;
    const heading = (Math.atan2(cell.polarity[1], cell.polarity[0]) * 180) / Math.PI;
    const world = h(
      "span",
      { class: `world-tag world-${cell.world}` },
      cell.world === "fork" ? "Altered world" : "Original world",
    );
    // During an experiment the card says which world the cell is in; otherwise it offers a fork.
    const canFork = this.fork?.canFork() ?? false;
    const forkButton = canFork && cell.world === "main" ? h("button", { type: "button" }, "Fork from this cell") : null;
    forkButton?.addEventListener("click", () => {
      this.close();
      this.fork?.onFork(cell);
    });
    this.body.replaceChildren(
      ...(canFork ? [] : [h("p", { class: "note" }, world, ` · tick ${fmtInt(cell.tick)}`)]),
      facts([
        ["Slot", String(cell.slot_id)],
        ["Lineage", String(cell.lineage_id)],
        ["Energy", fmtFixed(cell.energy, 3)],
        ["Age", fmtInt(cell.age)],
        ["Position", `${fmtFixed(cell.pos[0], 1)}, ${fmtFixed(cell.pos[1], 1)}`],
        ["Speed", fmtFixed(Math.hypot(cell.vel[0], cell.vel[1]), 3)],
        ["Heading", `${fmtFixed(heading, 0)}°`],
        ["Target density", fmtFixed(cell.target_density, 3)],
      ]),
      bars(`Hidden state (${cell.hidden.length} neurons)`, cell.hidden.map((v, i) => [`h${i}`, v])),
      bars("Affinity", cell.affinity.map((v, i) => [`M${i}`, v])),
      ...(forkButton ? [h("div", { class: "row inspector-actions" }, forkButton)] : []),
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
