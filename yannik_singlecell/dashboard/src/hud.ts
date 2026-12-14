import type { LinkState, StreamStats } from "./connection";
import type { Camera, Telemetry } from "./protocol";
import { fmtCompact, fmtFixed, fmtInt, fmtRate, h, setText } from "./util";

const SCALE_BAR_MAX_PX = 130;

/** Telemetry readout (top left) and the magnification / scale bar (bottom left). */
export class Hud {
  private readonly name = h("strong", {}, "No stream");
  private readonly job = h("span", { class: "hud-job" });
  private readonly dot = h("span", { class: "dot", "data-state": "idle", "aria-hidden": "true" });
  private readonly cells = new Map<string, { value: HTMLElement; note: HTMLElement }>();
  private readonly alarm = h("p", { class: "hud-alarm", hidden: true });
  private readonly zoom = h("span", { class: "scale-zoom" });
  private readonly bar = h("span", { class: "scale-bar", "aria-hidden": "true" });
  private readonly barLabel = h("span", { class: "scale-label" });

  private popLabel!: HTMLElement;

  constructor(
    private readonly root: HTMLElement,
    scaleRoot: HTMLElement,
  ) {
    root.append(
      h("header", {}, this.dot, h("div", {}, this.name, this.job)),
      h(
        "dl",
        { class: "hud-primary" },
        ...this.row("tick", "Tick"),
        ...this.row("pop", "Population"),
        ...this.row("fork-pop", "Altered", "hud-altered"),
        ...this.row("sps", "Steps/s"),
        ...this.row("zoom", "Zoom"),
      ),
      h(
        "dl",
        { class: "hud-secondary" },
        ...this.row("births", "Births"),
        ...this.row("kills", "Kills / tick"),
        ...this.row("eaten", "Pellets eaten"),
        ...this.row("deaths", "Deaths"),
        ...this.row("energy", "Mean energy"),
        ...this.row("speed", "Mean speed"),
        ...this.row("gini", "Field Gini"),
      ),
      h(
        "dl",
        { class: "hud-secondary" },
        ...this.row("fps", "Received"),
        ...this.row("rate", "Bandwidth"),
        ...this.row("seq", "Frame"),
      ),
      this.alarm,
    );
    scaleRoot.append(this.zoom, h("span", { class: "scale-ruler" }, this.bar, this.barLabel));
  }

  setLink(state: LinkState): void {
    this.dot.dataset.state = state;
  }

  setTelemetry(t: Telemetry): void {
    setText(this.name, `GPU ${t.gpu_id}${t.gpu_name ? ` · ${t.gpu_name}` : ""}`);
    setText(this.job, `${t.preset_name} · seed ${t.seed}${t.paused ? " · paused" : ""}`);
    this.set("tick", fmtInt(t.tick));
    const exp = t.experiment;
    for (const el of this.root.querySelectorAll<HTMLElement>(".hud-altered")) el.hidden = !exp;
    if (exp) {
      setText(this.popLabel, "Original");
      this.set("pop", fmtInt(exp.main_pop), `of ${fmtCompact(t.target_pop)}`);
      const diff = exp.fork_pop - exp.main_pop;
      this.set("fork-pop", fmtInt(exp.fork_pop), diff === 0 ? "same" : `${diff > 0 ? "+" : "−"}${fmtInt(Math.abs(diff))}`);
    } else {
      setText(this.popLabel, "Population");
      this.set("pop", fmtInt(t.pop), `of ${fmtCompact(t.target_pop)}`);
    }
    this.set("sps", fmtFixed(t.steps_per_sec, 1), `of ${fmtFixed(t.target_steps_per_sec, 0)}`);
    this.set("births", fmtInt(t.births));
    this.set("kills", fmtInt(t.kills));
    this.set("eaten", fmtInt(t.pellets_eaten));
    this.set("deaths", fmtInt(t.deaths));
    this.set("energy", fmtFixed(t.mean_energy, 3));
    this.set("speed", fmtFixed(t.mean_speed, 3));
    this.set("gini", fmtFixed(t.field_gini, 3));
    this.alarm.hidden = !(t.non_finite_count > 0);
    if (!this.alarm.hidden) setText(this.alarm, `${fmtInt(t.non_finite_count)} non-finite values`);
  }

  /** `codec` is a short label (e.g. "H.264", "q88"), `detail` its tooltip. */
  setStream(s: StreamStats, renderFps: number | undefined, codec: string, detail: string): void {
    const rendered = renderFps === undefined ? "" : `of ${fmtFixed(renderFps, 0)} fps`;
    this.set("fps", fmtFixed(s.fps, 1), rendered || "fps");
    this.set("rate", fmtRate(s.kBps), codec);
    const cell = this.cells.get("rate");
    if (cell && cell.value.parentElement) cell.value.parentElement.title = detail;
    this.set("seq", s.lastSeq === null ? "–" : `#${s.lastSeq}`);
  }

  setView(camera: Camera, worldPerCssPx: number): void {
    const zoom = `${fmtFixed(camera.zoom, camera.zoom < 10 ? 2 : 1)}×`;
    this.set("zoom", zoom, `${fmtFixed(camera.cx, 0)}, ${fmtFixed(camera.cy, 0)}`);
    setText(this.zoom, zoom);
    const length = niceLength(SCALE_BAR_MAX_PX * worldPerCssPx);
    this.bar.style.width = `${length / worldPerCssPx}px`;
    setText(this.barLabel, `${length} ${length === 1 ? "texel" : "texels"}`);
  }

  private row(key: string, label: string, className?: string): HTMLElement[] {
    const value = h("span", { class: "value" }, "–");
    const note = h("span", { class: "note" });
    this.cells.set(key, { value, note });
    const dt = h("dt", { class: className, hidden: className !== undefined }, label);
    if (key === "pop") this.popLabel = dt;
    return [dt, h("dd", { class: className, hidden: className !== undefined }, value, note)];
  }

  private set(key: string, value: string, note = ""): void {
    const cell = this.cells.get(key);
    if (!cell) return;
    setText(cell.value, value);
    setText(cell.note, note);
  }
}

/** Largest 1, 2 or 5 times a power of ten that is at most `max`. */
function niceLength(max: number): number {
  const decade = 10 ** Math.floor(Math.log10(max));
  const step = max / decade >= 5 ? 5 : max / decade >= 2 ? 2 : 1;
  return Number((step * decade).toPrecision(1));
}
