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
  /** Shown only in worlds whose telemetry carries `materials`. */
  private readonly materials: HTMLElement;
  private materialCount = 0;

  constructor(root: HTMLElement, scaleRoot: HTMLElement) {
    this.materials = h(
      "dl",
      { class: "hud-secondary hud-materials", hidden: true },
      ...this.row("crafts", "Crafts / tick"),
      ...this.row("handovers", "Hand-overs / tick"),
      ...this.row("tier", "Deepest tier"),
      ...this.row("discovered", "Discovered"),
      ...this.row("mshare", "Energy from materials"),
      ...this.row("supply", "Supply factor"),
    );
    root.append(
      h("header", {}, this.dot, h("div", {}, this.name, this.job)),
      h(
        "dl",
        { class: "hud-primary" },
        ...this.row("tick", "Tick"),
        ...this.row("pop", "Population"),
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
      this.materials,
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
    this.set("pop", fmtInt(t.pop), `of ${fmtCompact(t.target_pop)}`);
    this.set("sps", fmtFixed(t.steps_per_sec, 1), `of ${fmtFixed(t.target_steps_per_sec, 0)}`);
    this.set("births", fmtInt(t.births));
    this.set("kills", fmtInt(t.kills));
    this.set("eaten", fmtInt(t.pellets_eaten));
    this.set("deaths", fmtInt(t.deaths));
    this.set("energy", fmtFixed(t.mean_energy, 3));
    this.set("speed", fmtFixed(t.mean_speed, 3));
    this.set("gini", fmtFixed(t.field_gini, 3));
    const m = t.materials;
    this.materials.hidden = !m;
    if (m) {
      this.set("crafts", fmtFixed(m.crafts_per_tick, m.crafts_per_tick < 10 ? 2 : 0));
      const kin = m.handovers_per_tick > 0 ? `${Math.round((m.handovers_kin_per_tick / m.handovers_per_tick) * 100)}% kin` : "";
      this.set("handovers", fmtFixed(m.handovers_per_tick, m.handovers_per_tick < 10 ? 2 : 0), kin);
      this.set("tier", String(m.deepest_tier));
      this.set("discovered", `${m.discovered} / ${this.materialCount || "–"}`);
      this.set("mshare", `${fmtFixed(m.material_energy_share * 100, 1)}%`);
      const cut = Math.round((1 - m.supply_factor) * 100);
      this.set("supply", fmtFixed(m.supply_factor, 2), cut > 0 ? `−${cut}% supply` : "");
    }
    this.alarm.hidden = !(t.non_finite_count > 0);
    if (!this.alarm.hidden) setText(this.alarm, `${fmtInt(t.non_finite_count)} non-finite values`);
  }

  /** Materials in the running world's tree, for "Discovered x / N". */
  setMaterialCount(n: number): void {
    this.materialCount = n;
  }

  setStream(s: StreamStats, renderFps: number | undefined, quality: number | undefined): void {
    const rendered = renderFps === undefined ? "" : `of ${fmtFixed(renderFps, 0)} fps`;
    this.set("fps", fmtFixed(s.fps, 1), rendered || "fps");
    this.set("rate", fmtRate(s.kBps), quality === undefined ? "" : `q${fmtFixed(quality, 0)}`);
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

  private row(key: string, label: string): HTMLElement[] {
    const value = h("span", { class: "value" }, "–");
    const note = h("span", { class: "note" });
    this.cells.set(key, { value, note });
    return [h("dt", {}, label), h("dd", {}, value, note)];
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
