import type { ExperimentTelemetry, PopulationSample } from "./protocol";
import { ALTERED_COLOR, ORIGINAL_COLOR } from "./stage";
import { fmtInt, h, loadPref, savePref, setText } from "./util";

type Size = "collapsed" | "normal" | "expanded";

const HEIGHT: Record<Size, () => number> = {
  collapsed: () => 38,
  normal: () => 190,
  expanded: () => Math.round(Math.min(560, window.innerHeight * 0.55)),
};
/** Space kept between the graph and the window edge, and between graph and picture. */
const MARGIN = 12;
const MAX_SAMPLES = 6000;
const PAD = { left: 62, right: 16, top: 12, bottom: 24 };

/** Collapsible two-line population graph below the picture while an experiment runs. */
export class PopulationGraph {
  readonly root = h("section", { id: "population", "aria-label": "Population of both worlds", hidden: true });
  private readonly canvas = h("canvas", {});
  private readonly ctx: CanvasRenderingContext2D;
  private readonly original = h("span", { class: "value" }, "–");
  private readonly altered = h("span", { class: "value" }, "–");
  private readonly diff = h("span", { class: "value" }, "–");
  private readonly readout = h("span", { class: "population-readout" });
  private readonly collapse = h("button", { type: "button", class: "icon-button" });
  private readonly expand = h("button", { type: "button", class: "icon-button" });
  private size: Size;
  private samples: PopulationSample[] = [];
  private forkTick = 0;
  private id: number | null = null;
  private hover: number | null = null;
  private dirty = false;

  constructor(private readonly onResize: () => void) {
    const ctx = this.canvas.getContext("2d");
    if (!ctx) throw new Error("This browser does not support 2D canvas");
    this.ctx = ctx;
    const saved = loadPref<Size>("population", "normal");
    this.size = saved === "collapsed" || saved === "expanded" ? saved : "normal";
    this.root.append(
      h(
        "header",
        {},
        h("strong", {}, "Population"),
        h(
          "span",
          { class: "population-legend" },
          h("span", { class: "swatch", style: `--c:${ORIGINAL_COLOR}` }),
          "Original ",
          this.original,
          h("span", { class: "swatch", style: `--c:${ALTERED_COLOR}` }),
          "Altered ",
          this.altered,
          "Difference ",
          this.diff,
        ),
        this.readout,
        this.expand,
        this.collapse,
      ),
      this.canvas,
    );
    this.collapse.addEventListener("click", () => this.setSize(this.size === "collapsed" ? "normal" : "collapsed"));
    this.expand.addEventListener("click", () => this.setSize(this.size === "expanded" ? "normal" : "expanded"));
    this.canvas.addEventListener("pointermove", (e) => {
      const r = this.canvas.getBoundingClientRect();
      this.hover = e.clientX - r.left;
      this.invalidate();
    });
    this.canvas.addEventListener("pointerleave", () => {
      this.hover = null;
      this.invalidate();
    });
    window.addEventListener("resize", () => this.invalidate());
    this.paintButtons();
  }

  /** Space the graph takes from the bottom of the window. */
  get inset(): number {
    return this.root.hidden ? 0 : HEIGHT[this.size]() + 2 * MARGIN;
  }

  /** Whether the server's history is needed: new experiment, replay, or nothing held yet. */
  needsHistory(exp: ExperimentTelemetry): boolean {
    return exp.id !== this.id;
  }

  /** Telemetry; null ends the experiment. */
  setExperiment(exp: ExperimentTelemetry | null, tick: number): void {
    const visible = exp !== null;
    if (visible === this.root.hidden) {
      this.root.hidden = !visible;
      this.onResize();
    }
    if (!exp) {
      this.id = null;
      this.samples = [];
      return;
    }
    if (exp.id === this.id) this.append({ tick, main: exp.main_pop, fork: exp.fork_pop });
    this.paintLegend(exp.main_pop, exp.fork_pop);
  }

  setHistory(id: number, forkTick: number, samples: PopulationSample[]): void {
    this.id = id;
    this.forkTick = forkTick;
    this.samples = samples.filter((s) => s.tick >= forkTick).sort((a, b) => a.tick - b.tick);
    this.invalidate();
  }

  /** Forgets the held history, e.g. after reconnecting. */
  reset(): void {
    this.id = null;
    this.samples = [];
    this.invalidate();
  }

  private append(sample: PopulationSample): void {
    const last = this.samples[this.samples.length - 1];
    if (last && sample.tick <= last.tick) return;
    this.samples.push(sample);
    if (this.samples.length > MAX_SAMPLES) this.samples = this.samples.filter((_, i) => i % 2 === 0 || i === this.samples.length - 1);
    this.invalidate();
  }

  private setSize(size: Size): void {
    this.size = size;
    savePref("population", size);
    this.paintButtons();
    this.onResize();
    this.invalidate();
  }

  private paintButtons(): void {
    this.root.dataset.size = this.size;
    this.root.style.setProperty("--graph-h", `${HEIGHT[this.size]()}px`);
    setText(this.collapse, this.size === "collapsed" ? "▴" : "▾");
    this.collapse.title = this.size === "collapsed" ? "Show the graph" : "Hide the graph";
    this.collapse.setAttribute("aria-label", this.collapse.title);
    setText(this.expand, this.size === "expanded" ? "⤡" : "⤢");
    this.expand.title = this.size === "expanded" ? "Smaller graph" : "Larger graph";
    this.expand.setAttribute("aria-label", this.expand.title);
    this.expand.hidden = this.size === "collapsed";
  }

  private paintLegend(main: number, fork: number): void {
    setText(this.original, fmtInt(main));
    setText(this.altered, fmtInt(fork));
    setText(this.diff, signed(fork - main));
  }

  private invalidate(): void {
    if (this.dirty || this.root.hidden) return;
    this.dirty = true;
    requestAnimationFrame(() => {
      this.dirty = false;
      this.draw();
    });
  }

  private draw(): void {
    if (this.size === "collapsed") {
      setText(this.readout, "");
      return;
    }
    const { canvas, ctx, samples } = this;
    const dpr = window.devicePixelRatio || 1;
    const cssW = canvas.clientWidth;
    const cssH = canvas.clientHeight;
    if (cssW < 10 || cssH < 10) return;
    if (canvas.width !== Math.round(cssW * dpr) || canvas.height !== Math.round(cssH * dpr)) {
      canvas.width = Math.round(cssW * dpr);
      canvas.height = Math.round(cssH * dpr);
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cssW, cssH);
    const plot = { x: PAD.left, y: PAD.top, w: cssW - PAD.left - PAD.right, h: cssH - PAD.top - PAD.bottom };
    if (plot.w < 20 || plot.h < 20) return;

    const last = samples[samples.length - 1];
    const span = Math.max(10, last ? last.tick - this.forkTick : 0);
    let lo = Infinity;
    let hi = -Infinity;
    for (const s of samples) {
      lo = Math.min(lo, s.main, s.fork);
      hi = Math.max(hi, s.main, s.fork);
    }
    if (!Number.isFinite(lo)) [lo, hi] = [0, 1];
    // Real values on the axis, with some room so a difference of one cell is visible but not huge.
    const room = Math.max((hi - lo) * 0.12, Math.max(3, hi * 0.002));
    const yTicks = niceTicks(Math.max(0, lo - room), hi + room, Math.max(2, Math.floor(plot.h / 38)));
    const yLo = Math.min(Math.max(0, lo - room), yTicks[0] ?? lo);
    const yHi = Math.max(hi + room, yTicks[yTicks.length - 1] ?? hi);
    const X = (tick: number) => plot.x + ((tick - this.forkTick) / span) * plot.w;
    const Y = (v: number) => plot.y + plot.h - ((v - yLo) / Math.max(1e-9, yHi - yLo)) * plot.h;

    ctx.font = "11px ui-monospace, 'SF Mono', Menlo, Consolas, monospace";
    ctx.fillStyle = "#7d8798";
    ctx.strokeStyle = "rgba(190,205,230,.1)";
    ctx.lineWidth = 1;
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (const v of yTicks) {
      const y = Math.round(Y(v)) + 0.5;
      if (y < plot.y - 1 || y > plot.y + plot.h + 1) continue;
      ctx.beginPath();
      ctx.moveTo(plot.x, y);
      ctx.lineTo(plot.x + plot.w, y);
      ctx.stroke();
      ctx.fillText(fmtInt(v), plot.x - 8, y);
    }
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    for (const t of niceTicks(0, span, Math.max(2, Math.floor(plot.w / 110)))) {
      if (t > span) continue;
      const x = X(this.forkTick + t);
      ctx.fillText(t === 0 ? "fork" : `+${fmtInt(t)}`, x, plot.y + plot.h + 6);
    }
    ctx.strokeStyle = "rgba(190,205,230,.24)";
    ctx.beginPath();
    ctx.moveTo(plot.x + 0.5, plot.y);
    ctx.lineTo(plot.x + 0.5, plot.y + plot.h + 0.5);
    ctx.lineTo(plot.x + plot.w, plot.y + plot.h + 0.5);
    ctx.stroke();

    ctx.save();
    ctx.beginPath();
    ctx.rect(plot.x, plot.y - 2, plot.w + 2, plot.h + 4);
    ctx.clip();
    for (const [key, color] of [["main", ORIGINAL_COLOR], ["fork", ALTERED_COLOR]] as const) {
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.75;
      ctx.lineJoin = "round";
      ctx.beginPath();
      samples.forEach((s, i) => (i === 0 ? ctx.moveTo(X(s.tick), Y(s[key])) : ctx.lineTo(X(s.tick), Y(s[key]))));
      ctx.stroke();
    }
    ctx.restore();

    let readout = "";
    if (this.hover !== null && samples.length) {
      const tick = this.forkTick + ((this.hover - plot.x) / plot.w) * span;
      const s = nearest(samples, tick);
      const x = X(s.tick);
      ctx.strokeStyle = "rgba(230,234,241,.45)";
      ctx.beginPath();
      ctx.moveTo(Math.round(x) + 0.5, plot.y);
      ctx.lineTo(Math.round(x) + 0.5, plot.y + plot.h);
      ctx.stroke();
      for (const [v, color] of [[s.main, ORIGINAL_COLOR], [s.fork, ALTERED_COLOR]] as const) {
        ctx.fillStyle = color;
        ctx.beginPath();
        ctx.arc(x, Y(v), 3.5, 0, Math.PI * 2);
        ctx.fill();
      }
      readout = `+${fmtInt(s.tick - this.forkTick)} ticks · ${fmtInt(s.main)} / ${fmtInt(s.fork)} · ${signed(s.fork - s.main)}`;
    }
    setText(this.readout, readout);
  }
}

function signed(n: number): string {
  return n === 0 ? "±0" : `${n > 0 ? "+" : "−"}${fmtInt(Math.abs(n))}`;
}

function nearest(samples: PopulationSample[], tick: number): PopulationSample {
  let lo = 0;
  let hi = samples.length - 1;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (samples[mid]!.tick < tick) lo = mid + 1;
    else hi = mid;
  }
  const a = samples[Math.max(0, lo - 1)]!;
  const b = samples[lo]!;
  return Math.abs(a.tick - tick) < Math.abs(b.tick - tick) ? a : b;
}

/** Round values of 1, 2 or 5 times a power of ten covering [lo, hi]. */
function niceTicks(lo: number, hi: number, count: number): number[] {
  const range = Math.max(1, hi - lo);
  const raw = range / Math.max(1, count);
  const decade = 10 ** Math.floor(Math.log10(raw));
  const f = raw / decade;
  const step = Math.max(1, (f < 1.5 ? 1 : f < 3 ? 2 : f < 7 ? 5 : 10) * decade);
  const ticks: number[] = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) ticks.push(Math.round(v));
  return ticks;
}
