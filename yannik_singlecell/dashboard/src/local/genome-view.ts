/**
 * The microscope's genome panel: samples live cells' genomes, groups them into strains and shows
 * how far apart they are, as numbers, a map of the genomes and where the strains live in the
 * world. The sampled cells can also be marked on the microscope picture.
 */
import { Segmented, Toggle } from "../controls";
import { clamp, fmtFixed, fmtInt, h, loadPref, savePref, setText } from "../util";
import { OTHER_COLOR, analyse, type Diversity, type GenomeSample } from "./genomes";
import type { World } from "./world";

const REFRESH_MS = 2000;
const PLOT_PAD = 8;

export interface GenomeViewHost {
  /** The microscope's world, if it runs. */
  world(): World | null;
  gridSize(): number;
  /** Whether the world is advancing, so a new sample would show something new. */
  playing(): boolean;
  /** Centres the microscope on a world position. */
  focus(x: number, y: number): void;
  /** Asks for the marks on the world to be drawn again. */
  changed(): void;
}

/** World texels to screen pixels: the microscope camera. */
export interface View {
  cx: number;
  cy: number;
  /** World texels per CSS pixel. */
  k: number;
  width: number;
  height: number;
}

export class GenomeView {
  readonly el: HTMLElement;
  /** Drawn over the microscope picture: the sampled cells, in their strain's colour. */
  readonly overlay = h("canvas", { class: "local-marks", "aria-hidden": "true" });

  private readonly threshold: Segmented<string>;
  private readonly size: Segmented<string>;
  private readonly colorBy: Segmented<"strain" | "cell">;
  private readonly auto: Toggle;
  private readonly marks: Toggle;
  private readonly sampleButton = h("button", { type: "button", class: "primary", title: "Sample the genomes again (G)" }, "Sample");
  private readonly status = h("p", { class: "local-note" });
  private readonly numbers = h("dl", { class: "local-hud genome-numbers" });
  private readonly bar = h("div", { class: "genome-bar", role: "img" });
  private readonly genomeMap = h("canvas", { class: "genome-plot", "aria-label": "Genomes placed by how different they are" });
  private readonly worldMap = h("canvas", { class: "genome-plot", "aria-label": "Where the sampled cells are" });

  private sample: GenomeSample | null = null;
  private diversity: Diversity | null = null;
  private hovered = -1;
  private busy = false;
  private visible = false;
  private timer: number | undefined;
  private seed = 1;

  constructor(private readonly host: GenomeViewHost) {
    this.threshold = new Segmented<string>(
      "One strain if they differ in",
      [
        ["0.02", "≤ 2 %"],
        ["0.05", "≤ 5 %"],
        ["0.15", "≤ 15 %"],
        ["0.4", "≤ 40 %"],
      ],
      loadPref("local.genomes.threshold", "0.05"),
      (v) => {
        savePref("local.genomes.threshold", v);
        this.reanalyse();
      },
    );
    this.threshold.el.title = "Average share of weights that may differ between two cells of one strain";
    this.size = new Segmented<string>(
      "Cells sampled",
      [
        ["128", "128"],
        ["256", "256"],
        ["512", "512"],
      ],
      loadPref("local.genomes.size", "256"),
      (v) => {
        savePref("local.genomes.size", v);
        void this.refresh();
      },
    );
    this.colorBy = new Segmented<"strain" | "cell">(
      "Colour",
      [
        ["strain", "Strain"],
        ["cell", "Cell colour"],
      ],
      loadPref<"strain" | "cell">("local.genomes.color", "strain"),
      (v) => {
        savePref("local.genomes.color", v);
        this.paint();
      },
    );
    this.colorBy.el.title = "Cell colour: the colour the microscope draws the cell in, its lineage hue";
    this.auto = new Toggle("Sample every 2 s", loadPref("local.genomes.auto", true), (on) => {
      savePref("local.genomes.auto", on);
      this.schedule();
    });
    this.marks = new Toggle("Mark them on the world", loadPref("local.genomes.marks", true), (on) => {
      savePref("local.genomes.marks", on);
      this.host.changed();
    });
    this.sampleButton.addEventListener("click", () => void this.refresh());

    for (const plot of [this.genomeMap, this.worldMap]) {
      plot.addEventListener("pointermove", (e) => this.hover(plot, e));
      plot.addEventListener("pointerleave", () => this.setHovered(-1));
      plot.addEventListener("click", (e) => {
        const i = this.nearest(plot, e);
        if (i < 0 || !this.sample) return;
        this.host.focus(this.sample.x[i]!, this.sample.y[i]!);
      });
    }

    this.el = h(
      "aside",
      { class: "local-genomes", "aria-label": "Cell genomes", hidden: true },
      h("header", {}, h("h2", {}, "Cell genomes"), this.sampleButton),
      this.numbers,
      this.bar,
      h(
        "div",
        { class: "genome-plots" },
        h("figure", {}, this.genomeMap, h("figcaption", {}, "Genome map")),
        h("figure", {}, this.worldMap, h("figcaption", {}, "In the world")),
      ),
      this.status,
      this.threshold.el,
      h("div", { class: "local-row" }, this.size.el, this.colorBy.el),
      this.auto.el,
      this.marks.el,
      h(
        "p",
        { class: "local-note" },
        "Distance: the share of a cell's network weights that differ from another's. Each mutation changes one weight, so it is close to the mutations between them; unrelated genomes differ in nearly all. Close points on the genome map have similar genomes; its distances are on a log scale, so variety within a strain shows too. Click a cell to go there.",
      ),
    );
  }

  get shown(): boolean {
    return this.visible;
  }

  setVisible(on: boolean): void {
    this.visible = on;
    this.el.hidden = !on;
    if (on) void this.refresh();
    else this.setHovered(-1);
    this.schedule();
    this.host.changed();
  }

  /** The world was started again: the old sample no longer applies. */
  reset(): void {
    this.sample = null;
    this.diversity = null;
    this.paint();
    if (this.visible) void this.refresh();
  }

  /** Samples the microscope's world now. */
  async refresh(): Promise<void> {
    const world = this.host.world();
    if (!world || this.busy || !this.visible) return;
    this.busy = true;
    this.sampleButton.disabled = true;
    try {
      const sample = (await world.genomes(Number(this.size.current), this.seed++)) as GenomeSample;
      // The world may have been replaced while the GPU worked.
      if (world !== this.host.world()) return;
      this.sample = sample;
      this.reanalyse();
    } catch (err) {
      setText(this.status, `Sampling failed: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      this.busy = false;
      this.sampleButton.disabled = false;
    }
  }

  private schedule(): void {
    window.clearInterval(this.timer);
    this.timer = undefined;
    if (!this.visible || !this.auto.current) return;
    this.timer = window.setInterval(() => {
      if (this.host.playing() && !document.hidden) void this.refresh();
    }, REFRESH_MS);
  }

  private reanalyse(): void {
    if (!this.sample) return;
    const started = performance.now();
    this.diversity = analyse(this.sample, Number(this.threshold.current), this.diversity);
    const ms = performance.now() - started;
    if (this.hovered >= this.diversity.n) this.hovered = -1;
    setText(this.status, this.diversity.n ? `Sampled ${fmtInt(this.diversity.n)} of ${fmtInt(this.diversity.live)} live cells · ${fmtInt(ms)} ms` : "No live cells to sample.");
    this.paint();
    this.host.changed();
  }

  // --- Painting ---------------------------------------------------------------------------------

  private colorOf(i: number): string {
    const d = this.diversity;
    if (!d || !this.sample) return OTHER_COLOR;
    if (this.colorBy.current === "cell") {
      const c = this.sample.color[i]!;
      return `rgb(${c & 0xff}, ${(c >>> 8) & 0xff}, ${(c >>> 16) & 0xff})`;
    }
    return d.strains[d.strainOf[i]!]?.color ?? OTHER_COLOR;
  }

  /** Whether cell `i` belongs to the hovered strain, or nothing is hovered. */
  private lit(i: number): boolean {
    const d = this.diversity;
    if (!d || this.hovered < 0) return true;
    return d.strainOf[i] === d.strainOf[this.hovered];
  }

  private paint(): void {
    const d = this.diversity;
    const row = (label: string, value: string, title?: string) => [h("dt", { title }, label), h("dd", { title }, value)];
    const pct = (v: number) => (Number.isFinite(v) ? `${fmtFixed(v * 100, 1)} %` : "–");
    if (!d || !d.n) {
      this.numbers.replaceChildren(...row("Diversity", "–"));
      this.bar.replaceChildren();
      this.drawPlots();
      return;
    }
    const main = d.strains.filter((s) => s.members.length > 1);
    const lone = d.strains.length - main.length;
    const effective = Number.isFinite(d.effective) ? fmtFixed(d.effective, d.effective < 10 ? 1 : 0) : `> ${fmtInt((d.n * (d.n - 1)) / 2)}`;
    this.numbers.replaceChildren(
      ...row("Diversity", pct(d.meanDistance), "Mean share of weights that differ between two random cells"),
      ...row("Strains", `${fmtInt(main.length)}${lone ? ` + ${fmtInt(lone)} lone` : ""}`, "Strains of two or more sampled cells, and cells like no other in the sample"),
      ...row("Effective strains", effective, "How many equally common strains would make two random cells as likely to share one"),
      ...row("Between strains", pct(d.between), "Mean distance between cells of two different strains (of two or more cells)"),
      ...row("Within a strain", pct(d.within), "Mean distance between two cells of one strain"),
    );

    // Strain shares, largest first; lone cells and uncoloured strains together at the end.
    const segments: { share: number; color: string; label: string; strain: number }[] = [];
    let rest = 0;
    d.strains.forEach((s, index) => {
      if (s.color === OTHER_COLOR) rest += s.members.length;
      else segments.push({ share: s.members.length / d.n, color: s.color, label: `${fmtInt(s.members.length)} cells, ${pct(s.spread)} within`, strain: index });
    });
    if (rest) segments.push({ share: rest / d.n, color: OTHER_COLOR, label: `${fmtInt(rest)} cells in small or lone strains`, strain: -1 });
    this.bar.setAttribute("aria-label", `Strain shares: ${segments.map((s) => `${fmtFixed(s.share * 100, 0)} %`).join(", ")}`);
    this.bar.replaceChildren(
      ...segments.map((s) => {
        const seg = h("span", { title: `${fmtFixed(s.share * 100, 1)} % · ${s.label}` });
        seg.style.flexGrow = String(s.share);
        seg.style.background = s.color;
        if (s.strain >= 0) {
          const first = d.strains[s.strain]!.medoid;
          seg.addEventListener("pointerenter", () => this.setHovered(first));
          seg.addEventListener("pointerleave", () => this.setHovered(-1));
        }
        return seg;
      }),
    );
    this.drawPlots();
  }

  private drawPlots(): void {
    const d = this.diversity;
    const s = this.sample;
    const genome = this.prepare(this.genomeMap);
    const world = this.prepare(this.worldMap);
    if (!genome || !world) return;
    if (!d || !s || !d.n) return;

    // Genome map: the embedding, scaled to fit with one scale for both axes.
    const [gx, gy] = this.genomeFit();
    const grid = this.host.gridSize();
    const order = this.drawOrder();
    for (const [ctx, place] of [
      [genome.ctx, (i: number) => [gx(d.embedding[2 * i]!), gy(d.embedding[2 * i + 1]!)]],
      [world.ctx, (i: number) => [PLOT_PAD + (s.x[i]! / grid) * (world.size - 2 * PLOT_PAD), PLOT_PAD + (s.y[i]! / grid) * (world.size - 2 * PLOT_PAD)]],
    ] as const) {
      for (const i of order) {
        const [x, y] = place(i);
        ctx.globalAlpha = this.lit(i) ? 0.92 : 0.18;
        ctx.fillStyle = this.colorOf(i);
        ctx.beginPath();
        ctx.arc(x!, y!, i === this.hovered ? 4 : 2.4, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.globalAlpha = 1;
      if (this.hovered >= 0) {
        const [x, y] = place(this.hovered);
        ctx.strokeStyle = "#fff";
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.arc(x!, y!, 6, 0, Math.PI * 2);
        ctx.stroke();
      }
    }
  }

  /** Grey and dimmed cells first, so the strains stay on top. */
  private drawOrder(): number[] {
    const d = this.diversity!;
    const order = Array.from({ length: d.n }, (_, i) => i);
    const rank = (i: number) => (this.lit(i) ? 2 : 0) + (this.colorOf(i) === OTHER_COLOR ? 0 : 1);
    return order.sort((a, b) => rank(a) - rank(b));
  }

  private genomeFit(): [(v: number) => number, (v: number) => number] {
    const d = this.diversity!;
    const size = this.genomeMap.clientWidth;
    let [x0, x1, y0, y1] = [Infinity, -Infinity, Infinity, -Infinity];
    for (let i = 0; i < d.n; i++) {
      const [x, y] = [d.embedding[2 * i]!, d.embedding[2 * i + 1]!];
      [x0, x1, y0, y1] = [Math.min(x0, x), Math.max(x1, x), Math.min(y0, y), Math.max(y1, y)];
    }
    // At least the spread of a few weights, so a clonal world is not blown up into noise.
    const span = Math.max(x1 - x0, y1 - y0, 2);
    const k = (size - 2 * PLOT_PAD) / span;
    const [mx, my] = [(x0 + x1) / 2, (y0 + y1) / 2];
    return [(v) => size / 2 + (v - mx) * k, (v) => size / 2 + (v - my) * k];
  }

  private prepare(canvas: HTMLCanvasElement): { ctx: CanvasRenderingContext2D; size: number } | null {
    const size = canvas.clientWidth;
    if (!size) return null;
    const dpr = window.devicePixelRatio || 1;
    const px = Math.round(size * dpr);
    if (canvas.width !== px || canvas.height !== px) {
      canvas.width = px;
      canvas.height = px;
    }
    const ctx = canvas.getContext("2d");
    if (!ctx) return null;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, size, size);
    return { ctx, size };
  }

  // --- Hover ------------------------------------------------------------------------------------

  private nearest(plot: HTMLCanvasElement, e: PointerEvent): number {
    const d = this.diversity;
    const s = this.sample;
    if (!d || !s) return -1;
    const box = plot.getBoundingClientRect();
    const [mx, my] = [e.clientX - box.left, e.clientY - box.top];
    const [gx, gy] = this.genomeFit();
    const grid = this.host.gridSize();
    const inner = box.width - 2 * PLOT_PAD;
    let best = -1;
    let bestD = 12 ** 2;
    for (let i = 0; i < d.n; i++) {
      const [x, y] =
        plot === this.genomeMap
          ? [gx(d.embedding[2 * i]!), gy(d.embedding[2 * i + 1]!)]
          : [PLOT_PAD + (s.x[i]! / grid) * inner, PLOT_PAD + (s.y[i]! / grid) * inner];
      const dist = (x - mx) ** 2 + (y - my) ** 2;
      if (dist < bestD) [best, bestD] = [i, dist];
    }
    return best;
  }

  private hover(plot: HTMLCanvasElement, e: PointerEvent): void {
    const i = this.nearest(plot, e);
    this.setHovered(i);
    plot.style.cursor = i >= 0 ? "pointer" : "";
  }

  private setHovered(i: number): void {
    if (i === this.hovered) return;
    this.hovered = i;
    this.drawPlots();
    this.host.changed();
  }

  // --- Marks on the world -----------------------------------------------------------------------

  /** Draws the sampled cells over the microscope picture seen through `view`. */
  drawOverlay(view: View): void {
    const canvas = this.overlay;
    const dpr = window.devicePixelRatio || 1;
    const [pw, ph] = [Math.round(view.width * dpr), Math.round(view.height * dpr)];
    if (canvas.width !== pw || canvas.height !== ph) {
      canvas.width = pw;
      canvas.height = ph;
    }
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, view.width, view.height);
    const d = this.diversity;
    const s = this.sample;
    if (!this.visible || !this.marks.current || !d || !s) return;
    const grid = this.host.gridSize();
    const span = grid / view.k;
    // A ring about a cell across when zoomed in, never smaller than a dot.
    const radius = clamp(1.2 / view.k, 3, 14);
    ctx.lineWidth = 1.6;
    for (const i of this.drawOrder()) {
      ctx.globalAlpha = this.lit(i) ? 0.95 : 0.25;
      ctx.strokeStyle = this.colorOf(i);
      // The world wraps: draw every copy that lands on the screen.
      const x0 = view.width / 2 + (wrapNear(s.x[i]! - view.cx, grid)) / view.k;
      const y0 = view.height / 2 + (wrapNear(s.y[i]! - view.cy, grid)) / view.k;
      for (let ox = -1; ox <= 1; ox++) {
        const x = x0 + ox * span;
        if (x < -radius || x > view.width + radius) continue;
        for (let oy = -1; oy <= 1; oy++) {
          const y = y0 + oy * span;
          if (y < -radius || y > view.height + radius) continue;
          ctx.beginPath();
          ctx.arc(x, y, i === this.hovered ? radius * 1.8 : radius, 0, Math.PI * 2);
          ctx.stroke();
        }
      }
    }
    ctx.globalAlpha = 1;
  }
}

/** `v` moved by whole worlds into [-grid/2, grid/2). */
function wrapNear(v: number, grid: number): number {
  return v - grid * Math.round(v / grid);
}
