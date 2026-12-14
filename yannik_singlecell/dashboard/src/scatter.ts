import { type Axis, axesFor } from "./axes";
import type { Mark } from "./marks";
import { ColorScale, METRICS, isActive, leadMetric, rankValue } from "./metrics";
import type { ArchiveEntry } from "./protocol";
import { Pointers } from "./gesture";
import { clamp } from "./util";

interface Insets {
  top: number;
  right: number;
  bottom: number;
  left: number;
}

interface Dot {
  entry: ArchiveEntry;
  active: boolean;
  /** Radius at the fitted zoom. */
  size: number;
  color: string;
  matches: boolean;
  /** Position in plot units, from the axes. */
  px: number;
  py: number;
  /** Screen position and radius, refreshed on every draw. */
  x: number;
  y: number;
  r: number;
}

/** Data point shown at the middle of the plot area, and pixels per data unit on both axes. */
interface View {
  x: number;
  y: number;
  k: number;
}

export interface ScatterHandlers {
  onHover(entry: ArchiveEntry | null, clientX: number, clientY: number): void;
  onSelect(entry: ArchiveEntry | null): void;
}

const GROUND = "#07090d";
const LAMP = "#f2c77f";
const STAR = "#ffd23f";
const MONO = '11px ui-monospace, "SF Mono", "JetBrains Mono", "Cascadia Code", Menlo, Consolas, monospace';
const FIT_PADDING = 48;
const FIT_MS = 320;
const ZOOM_EASE_MS = 65;
const CLICK_SLOP_PX = 4;
const HALO_COUNT = 8;
const HALO_RADIUS = 46;
const LABEL_COUNT = 3;
/** Keeps a lone point, or a tight cluster, from being magnified into a meaningless scale. */
const MIN_SPAN = 0.05;

/** Pan/zoom scatter plot of the archive: by its two CLIP principal components, or any two measures. */
export class Scatter {
  private readonly ctx: CanvasRenderingContext2D;
  private dots: Dot[] = [];
  private byId = new Map<string, Dot>();
  private champions: Dot[] = [];
  private view: View = { x: 0, y: 0, k: 100 };
  private axes: [Axis, Axis] = axesFor("pc1", "pc2", []);
  private fitted: View = this.view;
  /** Follow new data until the user takes over the view. */
  private autoFit = true;
  private insets: Insets = { top: 0, right: 0, bottom: 0, left: 0 };
  private width = 1;
  private height = 1;
  private showRetired = true;
  private showLineage = true;
  private hovered: string | null = null;
  private selected: string | null = null;
  private kin = new Set<string>();
  private active = false;
  private dirty = false;
  private fitAnim: { from: View; to: View; start: number } | null = null;
  private zoomAnim: { target: number; x: number; y: number; last: number } | null = null;
  private readonly pointers = new Pointers();
  private markOf: (id: string) => Mark = () => ({ star: false, note: "" });
  /** Pointer travel since the first finger went down; past the slop the press pans instead of selecting. */
  private travel = 0;
  private moved = false;

  constructor(
    private readonly canvas: HTMLCanvasElement,
    private readonly handlers: ScatterHandlers,
  ) {
    const ctx = canvas.getContext("2d");
    if (!ctx) throw new Error("This browser does not support 2D canvas");
    this.ctx = ctx;
    this.bindInput();
  }

  // --- State in ---------------------------------------------------------------------------------

  setActive(active: boolean): void {
    this.active = active;
    if (active) this.invalidate();
  }

  /** Size of the canvas and the part of it covered by floating controls. */
  layout(width: number, height: number, insets: Insets): void {
    const dpr = window.devicePixelRatio || 1;
    this.width = width;
    this.height = height;
    this.insets = insets;
    this.canvas.width = Math.round(width * dpr);
    this.canvas.height = Math.round(height * dpr);
    this.refit();
    this.invalidate();
  }

  setData(entries: readonly ArchiveEntry[], scale: ColorScale, axes: [Axis, Axis]): void {
    // New axes put every dot somewhere else, so the old view means nothing any more.
    const [x, y] = axes;
    if (x.spec.key !== this.axes[0].spec.key || y.spec.key !== this.axes[1].spec.key) {
      this.autoFit = true;
      this.zoomAnim = null;
    }
    this.axes = axes;
    const leadKey = leadMetric(entries).key;
    const lead = new ColorScale(METRICS[leadKey], entries);
    const maxRoi = entries.reduce((m, e) => Math.max(m, e.roi_count || 0), 1);
    const previous = this.byId;
    this.dots = entries
      .map((entry) => ({ entry, px: x.pos(entry), py: y.pos(entry) }))
      .filter(({ px, py }) => Number.isFinite(px) && Number.isFinite(py))
      .map(({ entry, px, py }) => ({
        entry,
        px,
        py,
        active: isActive(entry),
        size: 4 + 3.5 * Math.sqrt((entry.roi_count || 0) / maxRoi) + 2 * lead.position(entry),
        color: scale.color(entry),
        matches: previous.get(entry.exp_id)?.matches ?? true,
        x: 0,
        y: 0,
        r: 0,
      }))
      // Best last, so it ends up on top where dots overlap.
      .sort((a, b) => rankValue(a.entry[scale.metric.key]) - rankValue(b.entry[scale.metric.key]));
    this.byId = new Map(this.dots.map((d) => [d.entry.exp_id, d]));
    const ranked = this.dots
      .filter((d) => d.active && Number.isFinite(d.entry[leadKey]))
      .sort((a, b) => rankValue(b.entry[leadKey]) - rankValue(a.entry[leadKey]));
    // In a small archive "the top 8" would be nearly everyone, so also stop at the best quarter.
    this.champions = ranked.slice(0, Math.min(HALO_COUNT, Math.ceil(ranked.length / 4)));
    this.traceKin();
    this.refit();
    this.invalidate();
  }

  /** Entries failing the filter stay as faint context and stop reacting to the pointer. */
  setFilter(matches: (entry: ArchiveEntry) => boolean): void {
    for (const dot of this.dots) dot.matches = matches(dot.entry);
    this.invalidate();
  }

  setRetired(show: boolean): void {
    this.showRetired = show;
    this.refit();
    this.invalidate();
  }

  /** Where to look up favourites and notes; call again whenever they change. */
  setMarks(markOf: (id: string) => Mark): void {
    this.markOf = markOf;
    this.invalidate();
  }

  setLineage(show: boolean): void {
    this.showLineage = show;
    this.invalidate();
  }

  /** Marks an entry from outside the plot, e.g. a hovered leaderboard row. */
  setHovered(id: string | null): void {
    if (id === this.hovered) return;
    this.hovered = id;
    this.invalidate();
  }

  setSelected(id: string | null): void {
    this.selected = id;
    this.traceKin();
    const dot = id === null ? undefined : this.byId.get(id);
    if (dot) this.reveal(dot);
    this.invalidate();
  }

  fit(): void {
    this.autoFit = true;
    this.zoomAnim = null;
    this.fitted = this.computeFit();
    this.animateTo(this.fitted);
  }

  zoomBy(factor: number): void {
    const { x, y } = this.center();
    this.zoomAt(factor, x, y);
  }

  // --- View -------------------------------------------------------------------------------------

  private visible(dot: Dot): boolean {
    return dot.active || this.showRetired;
  }

  private center(): { x: number; y: number } {
    const { top, right, bottom, left } = this.insets;
    return { x: (left + this.width - right) / 2, y: (top + this.height - bottom) / 2 };
  }

  private toScreen(x: number, y: number): { x: number; y: number } {
    const c = this.center();
    return { x: c.x + (x - this.view.x) * this.view.k, y: c.y - (y - this.view.y) * this.view.k };
  }

  private computeFit(): View {
    const shown = this.dots.filter((d) => this.visible(d));
    if (!shown.length) return { x: 0, y: 0, k: 100 };
    let [x0, x1, y0, y1] = [Infinity, -Infinity, Infinity, -Infinity];
    for (const { px, py } of shown) {
      x0 = Math.min(x0, px);
      x1 = Math.max(x1, px);
      y0 = Math.min(y0, py);
      y1 = Math.max(y1, py);
    }
    const { top, right, bottom, left } = this.insets;
    const w = Math.max(80, this.width - left - right - 2 * FIT_PADDING);
    const hgt = Math.max(80, this.height - top - bottom - 2 * FIT_PADDING);
    // One scale for both axes: in the similarity plane distances mean visual similarity, and
    // stretched measures both span 0..1.
    const k = Math.min(w / Math.max(x1 - x0, MIN_SPAN), hgt / Math.max(y1 - y0, MIN_SPAN));
    return { x: (x0 + x1) / 2, y: (y0 + y1) / 2, k };
  }

  private refit(): void {
    this.fitted = this.computeFit();
    if (!this.autoFit) return;
    this.fitAnim = null;
    this.view = this.fitted;
  }

  private animateTo(to: View): void {
    this.fitAnim = { from: this.view, to, start: performance.now() };
    this.invalidate();
  }

  /** Pans just enough to bring an off-screen dot back into the open part of the plot. */
  private reveal(dot: Dot): void {
    const { top, right, bottom, left } = this.insets;
    const p = this.toScreen(dot.px, dot.py);
    const margin = 30;
    const dx = p.x - clamp(p.x, left + margin, this.width - right - margin);
    const dy = p.y - clamp(p.y, top + margin, this.height - bottom - margin);
    if (dx === 0 && dy === 0) return;
    this.autoFit = false;
    const { x, y, k } = this.view;
    this.animateTo({ x: x + dx / k, y: y - dy / k, k });
  }

  private zoomAt(factor: number, x: number, y: number): void {
    this.autoFit = false;
    this.fitAnim = null;
    const from = this.zoomAnim?.target ?? this.view.k;
    this.zoomAnim = {
      target: clamp(from * factor, this.fitted.k * 0.3, this.fitted.k * 400),
      x,
      y,
      last: this.zoomAnim?.last ?? performance.now() - 16,
    };
    this.invalidate();
  }

  private stepView(now: number): void {
    const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (this.fitAnim) {
      const { from, to, start } = this.fitAnim;
      const t = still ? 1 : clamp((now - start) / FIT_MS, 0, 1);
      const e = 1 - (1 - t) ** 3;
      this.view = {
        x: from.x + (to.x - from.x) * e,
        y: from.y + (to.y - from.y) * e,
        k: from.k * (to.k / from.k) ** e,
      };
      if (t >= 1) {
        this.view = to;
        this.fitAnim = null;
      } else this.invalidate();
    }
    if (this.zoomAnim) {
      const anim = this.zoomAnim;
      const remaining = Math.log(anim.target / this.view.k);
      const done = still || Math.abs(remaining) < 0.002;
      const ease = 1 - Math.exp(-Math.max(1, now - anim.last) / ZOOM_EASE_MS);
      const k = done ? anim.target : this.view.k * Math.exp(remaining * ease);
      anim.last = now;
      // Keep the data point under the cursor where it is.
      const c = this.center();
      const shift = 1 / this.view.k - 1 / k;
      this.view = {
        x: this.view.x + (anim.x - c.x) * shift,
        y: this.view.y - (anim.y - c.y) * shift,
        k,
      };
      if (done) this.zoomAnim = null;
      else this.invalidate();
    }
  }

  /** The selected entry's ancestors and direct children, for highlighting its lineage. */
  private traceKin(): void {
    this.kin = new Set();
    if (this.selected === null) return;
    let id: string | null = this.selected;
    while (id !== null && !this.kin.has(id)) {
      this.kin.add(id);
      id = this.byId.get(id)?.entry.parent_exp_id ?? null;
    }
    for (const { entry } of this.dots) {
      if (entry.parent_exp_id === this.selected) this.kin.add(entry.exp_id);
    }
  }

  // --- Drawing ----------------------------------------------------------------------------------

  private invalidate(): void {
    if (this.dirty || !this.active) return;
    this.dirty = true;
    requestAnimationFrame((now) => {
      this.dirty = false;
      this.stepView(now);
      this.draw();
    });
  }

  private draw(): void {
    const { ctx } = this;
    const dpr = window.devicePixelRatio || 1;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, this.width, this.height);
    ctx.font = MONO;

    const grow = clamp((this.view.k / this.fitted.k) ** 0.2, 0.8, 2);
    for (const dot of this.dots) {
      Object.assign(dot, this.toScreen(dot.px, dot.py));
      dot.r = dot.size * grow;
    }
    const shown = this.dots.filter((d) => this.visible(d));

    this.drawGrid();
    if (!shown.length) return;
    this.drawHalos(shown);
    if (this.showLineage) this.drawLineage();
    for (const dot of shown) if (!dot.active) this.drawDot(dot);
    for (const dot of shown) if (dot.active) this.drawDot(dot);
    for (const dot of shown) this.drawBadges(dot);
    this.drawMarks();
  }

  private drawGrid(): void {
    const { ctx, width, height } = this;
    const { top, right, bottom } = this.insets;
    const [xAxis, yAxis] = this.axes;
    const c = this.center();
    const plotRight = width - right;
    const plotBottom = height - bottom;
    const line = (x0: number, y0: number, x1: number, y1: number, axis: boolean) => {
      ctx.strokeStyle = axis ? "rgba(190,205,230,.2)" : "rgba(190,205,230,.07)";
      ctx.beginPath();
      ctx.moveTo(x0, y0);
      ctx.lineTo(x1, y1);
      ctx.stroke();
    };
    ctx.lineWidth = 1;
    ctx.fillStyle = "#7d8798";

    ctx.textAlign = "center";
    ctx.textBaseline = "alphabetic";
    const xMin = this.view.x - c.x / this.view.k;
    const xMax = this.view.x + (plotRight - c.x) / this.view.k;
    for (const tick of xAxis.ticks(xMin, xMax, this.view.k)) {
      const x = Math.round(this.toScreen(tick.at, 0).x) + 0.5;
      line(x, 0, x, plotBottom, tick.zero);
      if (x > 24 && x < plotRight - 150) ctx.fillText(tick.label, x, plotBottom - 10);
    }
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    const yMax = this.view.y + c.y / this.view.k;
    const yMin = this.view.y - (plotBottom - c.y) / this.view.k;
    for (const tick of yAxis.ticks(yMin, yMax, this.view.k)) {
      const y = Math.round(this.toScreen(0, tick.at).y) + 0.5;
      line(0, y, plotRight, y, tick.zero);
      if (y > top + 30 && y < plotBottom - 34) ctx.fillText(tick.label, plotRight - 10, y);
    }
    ctx.fillStyle = "#a3adbd";
    ctx.textBaseline = "alphabetic";
    const name = (axis: Axis) => `${axis.spec.label}${axis.spec.log ? " (log)" : ""}`;
    ctx.fillText(`${name(xAxis)} →`, plotRight - 10, plotBottom - 10);
    ctx.fillText(`${name(yAxis)} ↑`, plotRight - 10, top + 14);
  }

  /** Soft Voronoi cells behind the best lead scores, cut off by their neighbours. */
  private drawHalos(shown: readonly Dot[]): void {
    const { ctx } = this;
    for (const dot of this.champions) {
      if (!dot.matches || !this.onScreen(dot, HALO_RADIUS)) continue;
      const cell = voronoiCell(dot, shown, HALO_RADIUS);
      if (cell.length < 3) continue;
      const path = new Path2D();
      cell.forEach(([x, y], i) => (i ? path.lineTo(x, y) : path.moveTo(x, y)));
      path.closePath();
      const glow = (alpha: string) => {
        const g = ctx.createRadialGradient(dot.x, dot.y, dot.r * 0.5, dot.x, dot.y, HALO_RADIUS);
        g.addColorStop(0, `${dot.color}${alpha}`);
        g.addColorStop(1, `${dot.color}00`);
        return g;
      };
      ctx.fillStyle = glow("66");
      ctx.fill(path);
      ctx.strokeStyle = glow("b0");
      ctx.lineWidth = 1;
      ctx.stroke(path);
    }
  }

  private drawLineage(): void {
    const { ctx } = this;
    for (const focused of [false, true]) {
      ctx.strokeStyle = ctx.fillStyle = focused ? LAMP : "rgba(190,205,230,.26)";
      ctx.lineWidth = focused ? 1.75 : 1;
      for (const child of this.dots) {
        const parentId = child.entry.parent_exp_id;
        const parent = parentId ? this.byId.get(parentId) : undefined;
        if (!parent || !this.visible(child) || !this.visible(parent)) continue;
        const onPath = this.kin.has(child.entry.exp_id) && this.kin.has(parent.entry.exp_id);
        if (onPath !== focused) continue;
        const dx = child.x - parent.x;
        const dy = child.y - parent.y;
        const length = Math.hypot(dx, dy);
        const start = parent.r + 2;
        const end = length - child.r - 3;
        if (end - start < 4) continue;
        const [ux, uy] = [dx / length, dy / length];
        const head = Math.min(6, (end - start) / 2);
        const tipX = parent.x + ux * end;
        const tipY = parent.y + uy * end;
        ctx.globalAlpha = child.matches || parent.matches ? 1 : 0.3;
        ctx.beginPath();
        ctx.moveTo(parent.x + ux * start, parent.y + uy * start);
        ctx.lineTo(tipX - ux * head, tipY - uy * head);
        ctx.stroke();
        ctx.beginPath();
        ctx.moveTo(tipX, tipY);
        ctx.lineTo(tipX - ux * head - uy * head * 0.45, tipY - uy * head + ux * head * 0.45);
        ctx.lineTo(tipX - ux * head + uy * head * 0.45, tipY - uy * head - ux * head * 0.45);
        ctx.fill();
      }
    }
    ctx.globalAlpha = 1;
  }

  private drawDot(dot: Dot): void {
    if (!this.onScreen(dot, dot.r + 2)) return;
    const { ctx } = this;
    ctx.beginPath();
    ctx.arc(dot.x, dot.y, dot.active ? dot.r : dot.r * 0.8, 0, Math.PI * 2);
    if (dot.active) {
      ctx.globalAlpha = dot.matches ? 1 : 0.14;
      // A ring in the ground colour keeps overlapping dots apart.
      ctx.strokeStyle = GROUND;
      ctx.lineWidth = 3;
      ctx.stroke();
      ctx.fillStyle = dot.color;
      ctx.fill();
    } else {
      ctx.globalAlpha = dot.matches ? 0.6 : 0.12;
      ctx.strokeStyle = dot.color;
      ctx.lineWidth = 1.25;
      ctx.stroke();
    }
    ctx.globalAlpha = 1;
  }

  /** A tiny yellow star on favourites and a tiny white page on entries with a note, above the dot's right. */
  private drawBadges(dot: Dot): void {
    const mark = this.markOf(dot.entry.exp_id);
    const note = mark.note.trim() !== "";
    if ((!mark.star && !note) || !this.onScreen(dot, dot.r + 16)) return;
    const { ctx } = this;
    ctx.globalAlpha = dot.matches ? 1 : 0.3;
    ctx.lineJoin = "round";
    let x = dot.x + dot.r * 0.7 + 4;
    const y = dot.y - dot.r * 0.7 - 4;
    if (mark.star) {
      const path = new Path2D();
      for (let i = 0; i < 10; i++) {
        const a = -Math.PI / 2 + (i * Math.PI) / 5;
        const r = i % 2 ? 2.2 : 5;
        const [px, py] = [x + Math.cos(a) * r, y + Math.sin(a) * r];
        if (i) path.lineTo(px, py);
        else path.moveTo(px, py);
      }
      path.closePath();
      ctx.strokeStyle = GROUND;
      ctx.lineWidth = 2.5;
      ctx.stroke(path);
      ctx.fillStyle = STAR;
      ctx.fill(path);
      x += 10;
    }
    if (note) {
      // A page with a folded corner and two lines of text.
      const [w, hgt, fold] = [6, 8, 2.2];
      const left = x - w / 2;
      const top = y - hgt / 2;
      const page = new Path2D();
      page.moveTo(left, top);
      page.lineTo(left + w - fold, top);
      page.lineTo(left + w, top + fold);
      page.lineTo(left + w, top + hgt);
      page.lineTo(left, top + hgt);
      page.closePath();
      ctx.strokeStyle = GROUND;
      ctx.lineWidth = 2.5;
      ctx.stroke(page);
      ctx.fillStyle = "#f4f6fa";
      ctx.fill(page);
      ctx.strokeStyle = GROUND;
      ctx.lineWidth = 0.8;
      ctx.beginPath();
      for (const dy of [3.6, 5.6]) {
        ctx.moveTo(left + 1.3, top + dy);
        ctx.lineTo(left + w - 1.3, top + dy);
      }
      ctx.stroke();
    }
    ctx.globalAlpha = 1;
  }

  /** Rings around the hovered and selected dots, plus the few direct labels. */
  private drawMarks(): void {
    const { ctx } = this;
    const pick = (id: string | null) => {
      const dot = id === null ? undefined : this.byId.get(id);
      return dot && this.visible(dot) ? dot : undefined;
    };
    const selected = pick(this.selected);
    const hovered = pick(this.hovered);
    const ring = (dot: Dot, color: string, width: number) => {
      for (const [style, w] of [[GROUND, width + 3], [color, width]] as const) {
        ctx.strokeStyle = style;
        ctx.lineWidth = w;
        ctx.beginPath();
        ctx.arc(dot.x, dot.y, dot.r + 4, 0, Math.PI * 2);
        ctx.stroke();
      }
    };
    if (hovered && hovered !== selected) ring(hovered, "#e6eaf1", 1.5);
    if (selected) ring(selected, LAMP, 2);

    const leaders = this.champions.slice(0, LABEL_COUNT).filter((d) => d.matches);
    const placed: { x: number; y: number; w: number }[] = [];
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    ctx.lineJoin = "round";
    for (const dot of new Set([selected, hovered, ...leaders])) {
      if (!dot || !this.onScreen(dot, 0)) continue;
      const text = dot.entry.exp_id;
      const w = ctx.measureText(text).width;
      const gap = dot.r + (dot === selected || dot === hovered ? 10 : 6);
      const flip = dot.x + gap + w > this.width - this.insets.right - 50;
      const x = flip ? dot.x - gap - w : dot.x + gap;
      if (placed.some((p) => Math.abs(p.y - dot.y) < 14 && x < p.x + p.w && p.x < x + w)) continue;
      placed.push({ x, y: dot.y, w });
      ctx.strokeStyle = GROUND;
      ctx.lineWidth = 4;
      ctx.strokeText(text, x, dot.y);
      ctx.fillStyle = dot === selected ? LAMP : "#e6eaf1";
      ctx.fillText(text, x, dot.y);
    }
  }

  private onScreen(dot: Dot, margin: number): boolean {
    return (
      dot.x > -margin && dot.y > -margin && dot.x < this.width + margin && dot.y < this.height + margin
    );
  }

  // --- Input ------------------------------------------------------------------------------------

  private hit(x: number, y: number): Dot | null {
    let best: Dot | null = null;
    let bestDistance = Infinity;
    for (const dot of this.dots) {
      if (!dot.matches || !this.visible(dot)) continue;
      const d = Math.hypot(dot.x - x, dot.y - y);
      if (d < Math.max(dot.r + 5, 12) && d < bestDistance) {
        best = dot;
        bestDistance = d;
      }
    }
    return best;
  }

  private hover(dot: Dot | null, x: number, y: number): void {
    this.canvas.classList.toggle("is-over", dot !== null);
    this.setHovered(dot?.entry.exp_id ?? null);
    this.handlers.onHover(dot?.entry ?? null, x, y);
  }

  private bindInput(): void {
    const { canvas } = this;
    canvas.addEventListener("pointerdown", (e) => {
      if (e.button !== 0) return;
      canvas.setPointerCapture(e.pointerId);
      if (this.pointers.count === 0) {
        this.travel = 0;
        this.moved = false;
      }
      this.pointers.down(e);
    });
    canvas.addEventListener("pointermove", (e) => {
      if (this.pointers.count === 0) {
        this.hover(this.hit(e.offsetX, e.offsetY), e.clientX, e.clientY);
        return;
      }
      const step = this.pointers.move(e);
      if (!step) return;
      this.travel += Math.hypot(step.dx, step.dy);
      if (!this.moved) {
        if (this.travel < CLICK_SLOP_PX && !this.pointers.multi) return;
        this.moved = true;
        this.autoFit = false;
        this.fitAnim = this.zoomAnim = null;
        canvas.classList.add("is-dragging");
        this.hover(null, e.clientX, e.clientY);
      }
      const box = canvas.getBoundingClientRect();
      const { x, y, k: k0 } = this.view;
      this.view = { x: x - step.dx / k0, y: y + step.dy / k0, k: k0 };
      // Two fingers also pinch, about their centre.
      if (step.scale !== 1) {
        const k = clamp(k0 * step.scale, this.fitted.k * 0.3, this.fitted.k * 400);
        const c = this.center();
        const shift = 1 / k0 - 1 / k;
        this.view = {
          x: this.view.x + (step.x - box.left - c.x) * shift,
          y: this.view.y - (step.y - box.top - c.y) * shift,
          k,
        };
      }
      this.invalidate();
    });
    const endDrag = (e: PointerEvent) => {
      const multi = this.pointers.multi;
      if (!this.pointers.up(e) || this.pointers.count > 0) return;
      canvas.classList.remove("is-dragging");
      if (!this.moved && !multi && e.type === "pointerup") {
        this.handlers.onSelect(this.hit(e.offsetX, e.offsetY)?.entry ?? null);
      }
      this.moved = false;
    };
    canvas.addEventListener("pointerup", endDrag);
    canvas.addEventListener("pointercancel", endDrag);
    canvas.addEventListener("pointerleave", (e) => this.hover(null, e.clientX, e.clientY));
    canvas.addEventListener("dblclick", (e) => {
      if (!this.hit(e.offsetX, e.offsetY)) this.fit();
    });
    canvas.addEventListener(
      "wheel",
      (e) => {
        e.preventDefault();
        this.hover(null, e.clientX, e.clientY);
        const unit = e.deltaMode === 1 ? 30 : e.deltaMode === 2 ? 400 : 1;
        // Trackpad pinches arrive as ctrl+wheel with much smaller deltas.
        const rate = e.ctrlKey && Math.abs(e.deltaY) < 50 ? 0.01 : 0.0018;
        this.zoomAt(Math.exp(-clamp(e.deltaY * unit, -300, 300) * rate), e.offsetX, e.offsetY);
      },
      { passive: false },
    );
  }
}

type Point = readonly [x: number, y: number];

/** A disc of `radius` around `site`, clipped by the bisectors towards its neighbours. */
function voronoiCell(site: Dot, others: readonly Dot[], radius: number): Point[] {
  let cell: Point[] = Array.from({ length: 48 }, (_, i) => {
    const a = (i / 48) * Math.PI * 2;
    return [site.x + Math.cos(a) * radius, site.y + Math.sin(a) * radius];
  });
  for (const other of others) {
    const dx = other.x - site.x;
    const dy = other.y - site.y;
    const d2 = dx * dx + dy * dy;
    if (d2 < 1 || d2 > 4 * radius * radius) continue;
    // Negative on this site's side of the bisector.
    const side = ([x, y]: Point) => (x - site.x) * dx + (y - site.y) * dy - d2 / 2;
    const next: Point[] = [];
    cell.forEach((a, i) => {
      const b = cell[(i + 1) % cell.length] ?? a;
      const sa = side(a);
      const sb = side(b);
      if (sa <= 0) next.push(a);
      if (sa <= 0 !== sb <= 0) {
        const t = sa / (sa - sb);
        next.push([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]);
      }
    });
    cell = next;
  }
  return cell;
}
