/**
 * The browser's atlas: every world tried here on a map of two measures, and the experiments that
 * add to it (random tries, filling the map's gaps, evolving one world).
 */
import "../atlas.css";
import { AXES, axesFor, isAxisKey, type AxisKey } from "../axes";
import { Segmented, Select } from "../controls";
import { ColorScale, METRICS, type MetricKey } from "../metrics";
import type { ArchiveEntry } from "../protocol";
import { Scatter } from "../scatter";
import { clamp, fmtCompact, fmtFixed, fmtInt, h, loadPref, savePref, setText } from "../util";
import { Runner, type Trial } from "./runner";
import { mutate, randomConfig, rng, type TrialScale } from "./space";
import { deleteEntries, exportJson, importJson, loadEntries, markEntry, nextIndex, type LocalEntry } from "./store";

const AXIS_KEYS: AxisKey[] = ["live_count", "mean_speed", "turnover", "genome_diversity", "strains", "generation"];
const COLOR_KEYS: [MetricKey, string][] = [
  ["turnover", "Turnover"],
  ["mean_speed", "Speed"],
  ["live_count", "Cells"],
  ["genome_diversity", "Diversity"],
  ["strains", "Strains"],
  ["generation", "Generation"],
];
type Mode = "random" | "fill" | "children";
/** Cells of the grid "Fill the map" counts worlds in. */
const FILL_BINS = 8;
/** Random worlds "Fill the map" starts with before it has parents to mutate. */
const FILL_SEEDS = 6;
/** Share of "Fill the map" trials that are random worlds, so new regions keep turning up. */
const FILL_RANDOM = 0.2;
const EDGE = 12;
/** Worlds the recent list shows, folded and unfolded. */
const RECENT = 6;
const RECENT_MORE = 40;

export interface AtlasViewActions {
  /** Shows a world in the microscope from tick 0. */
  watch(entry: LocalEntry): void;
  /** The look of new pictures. */
  look(): Record<string, unknown>;
}

/** Trial world size by grid side. */
export function scaleOf(entry: ArchiveEntry): TrialScale {
  const area = (entry.grid_size / 512) ** 2;
  return area > 0.5 ? 1 : area > 0.125 ? 0.25 : 0.0625;
}

export class AtlasView {
  /** The plot, filling the window behind the panel. */
  readonly el: HTMLElement;
  /** Controls, for the side panel. */
  readonly panel: HTMLElement;

  private readonly canvas = h("canvas", { "aria-label": "Map of the worlds tried in this browser" });
  private readonly scatter: Scatter;
  private readonly toolbar: HTMLElement;
  private readonly tooltip = h("div", { class: "atlas-tip", role: "tooltip", hidden: true });
  private readonly empty = h(
    "div",
    { class: "atlas-empty" },
    h("h2", {}, "No worlds yet"),
    h("p", {}, "Start some random tries on the left. Each one runs a world with random physics, measures it and puts it on this map."),
  );
  private readonly xBy: Select<AxisKey>;
  private readonly yBy: Select<AxisKey>;
  private readonly colorBy: Segmented<MetricKey>;

  private readonly mode: Segmented<Mode>;
  private readonly size: Segmented<string>;
  private readonly length: Segmented<string>;
  private readonly count = h("input", { type: "number", min: 1, max: 1000, step: 1, "aria-label": "Trials" });
  private readonly startButton = h("button", { type: "button", class: "primary" }, "Start");
  private readonly progressText = h("p", { class: "local-progress-text", role: "status" });
  private readonly progressBar = h("div", { class: "local-progress-bar" });
  private readonly progress = h("div", { class: "local-progress", hidden: true }, this.progressBar);
  private readonly modeNote = h("p", { class: "local-note" });

  private readonly card = h("section", { class: "local-card", hidden: true });
  private readonly summary = h("p", { class: "local-note" });
  private readonly recentList = h("ol", { class: "local-recent-list" });
  private readonly recentMore = h("button", { type: "button", class: "local-recent-more" });
  private readonly recent = h(
    "section",
    { class: "local-recent", hidden: true, "aria-label": "Recent worlds" },
    h("header", {}, h("h3", {}, "Recent worlds"), this.recentMore),
    this.recentList,
  );
  private recentOpen = loadPref("local.atlas.recentOpen", false);

  private entries: LocalEntry[] = [];
  private selected: LocalEntry | null = null;
  /** Select the next stored world: one added from the microscope. */
  private selectNext = false;
  private visible = false;
  private readonly runner: Runner;

  constructor(private readonly actions: AtlasViewActions) {
    this.scatter = new Scatter(this.canvas, {
      onHover: (entry, x, y) => this.hover(entry as LocalEntry | null, x, y),
      onSelect: (entry) => this.select(entry as LocalEntry | null),
    });

    const axis = (name: string, label: string, fallback: AxisKey) => {
      const saved = loadPref<string>(`local.atlas.${name}`, fallback);
      const choice = new Select<AxisKey>(
        label,
        AXIS_KEYS.map((key) => [key, AXES[key].label] as const),
        isAxisKey(saved) && AXIS_KEYS.includes(saved) ? saved : fallback,
        (key) => {
          savePref(`local.atlas.${name}`, key);
          this.repaint();
        },
      );
      choice.el.classList.add("atlas-axis");
      return choice;
    };
    this.xBy = axis("x", "X", "live_count");
    this.yBy = axis("y", "Y", "mean_speed");
    const savedColor = loadPref<string>("local.atlas.color", "turnover");
    this.colorBy = new Segmented<MetricKey>(
      "Color by",
      COLOR_KEYS,
      COLOR_KEYS.some(([k]) => k === savedColor) ? (savedColor as MetricKey) : "turnover",
      (key) => {
        savePref("local.atlas.color", key);
        this.repaint();
      },
    );
    const fit = h("button", { type: "button", title: "Show every world (F)" }, "Fit");
    fit.addEventListener("click", () => this.scatter.fit());
    this.toolbar = h(
      "div",
      { class: "atlas-tools local-atlas-tools" },
      h("div", { class: "atlas-axes", role: "group", "aria-label": "Axes" }, this.xBy.el, this.yBy.el),
      this.colorBy.el,
      fit,
    );
    this.el = h("div", { id: "atlas", class: "local-atlas", hidden: true }, this.canvas, this.empty, this.toolbar, this.tooltip);

    // --- Experiments ---
    this.mode = new Segmented<Mode>(
      "Experiment",
      [
        ["random", "Random"],
        ["fill", "Fill the map"],
        ["children", "Evolve"],
      ],
      loadPref<Mode>("local.explore.mode", "random"),
      (mode) => {
        savePref("local.explore.mode", mode);
        this.paintMode();
      },
    );
    this.size = new Segmented<string>(
      "World size",
      [
        ["1", "Full"],
        ["0.25", "¼"],
        ["0.0625", "1⁄16"],
      ],
      loadPref("local.explore.size", "0.25"),
      (v) => savePref("local.explore.size", v),
    );
    this.size.el.title = "Area of a sweep's 512² world. Children keep their parent's size.";
    this.length = new Segmented<string>(
      "Run length",
      [
        ["1000", "1k"],
        ["2000", "2k"],
        ["4000", "4k"],
        ["8000", "8k"],
      ],
      loadPref("local.explore.ticks", "2000"),
      (v) => savePref("local.explore.ticks", v),
    );
    this.length.el.title = "Ticks per trial. The measures are averaged over the second half.";
    this.count.value = String(loadPref("local.explore.count", 24));
    this.count.addEventListener("change", () => savePref("local.explore.count", this.trials()));
    this.startButton.addEventListener("click", () => (this.runner.running ? this.runner.stop() : void this.start()));
    this.recentMore.addEventListener("click", () => {
      this.recentOpen = !this.recentOpen;
      savePref("local.atlas.recentOpen", this.recentOpen);
      this.paintRecent();
    });

    const exportButton = h("button", { type: "button", title: "Download every world as JSON (without pictures)" }, "Export");
    const importButton = h("button", { type: "button", title: "Add worlds from an exported file" }, "Import");
    const clearButton = h("button", { type: "button", class: "danger", title: "Delete every world in this browser" }, "Delete all");
    const file = h("input", { type: "file", accept: "application/json,.json", hidden: true });
    exportButton.addEventListener("click", () => this.download());
    importButton.addEventListener("click", () => file.click());
    file.addEventListener("change", () => void this.upload(file));
    clearButton.addEventListener("click", () => void this.clear());

    this.panel = h(
      "div",
      { class: "local-section", hidden: true },
      this.mode.el,
      this.modeNote,
      this.size.el,
      this.length.el,
      h("div", { class: "local-row" }, h("label", { class: "field" }, h("span", { class: "field-label" }, "Trials"), this.count), this.startButton),
      this.progress,
      this.progressText,
      this.card,
      this.recent,
      h("div", { class: "local-archive" }, this.summary, h("div", { class: "local-row" }, exportButton, importButton, clearButton), file),
    );

    this.runner = new Runner(
      {
        onEntry: (entry) => {
          this.entries.push(entry);
          this.repaint();
          if (this.selectNext) {
            this.selectNext = false;
            this.select(entry);
          }
        },
        onProgress: (text, share) => {
          this.progress.hidden = false;
          this.progressBar.style.width = `${(clamp(share, 0, 1) * 100).toFixed(1)}%`;
          setText(this.progressText, text);
        },
        onDone: (text) => this.finish(text),
        onError: (message) => this.finish(`The trials stopped: ${message}`),
      },
      () => nextIndex(this.entries),
    );

    window.addEventListener("resize", () => this.layout());
    window.addEventListener("keydown", (e) => {
      if (!this.visible || e.target instanceof HTMLInputElement || e.target instanceof HTMLSelectElement) return;
      if (e.key === "f" || e.key === "F") this.scatter.fit();
      else if (e.key === "Escape") this.select(null);
    });
    this.paintMode();
    void this.load();
  }

  setVisible(on: boolean): void {
    this.visible = on;
    this.el.hidden = !on;
    this.panel.hidden = !on;
    this.scatter.setActive(on);
    if (on) this.layout();
    else this.tooltip.hidden = true;
  }

  /** Whether trials are running, which the microscope gives way to. */
  get busy(): boolean {
    return this.runner.running;
  }

  /** Runs `trial` (e.g. the microscope's world) and adds it to the map. */
  async addTrial(trial: Trial): Promise<void> {
    if (this.runner.running) return;
    this.setStarted();
    this.selectNext = true;
    await this.runner.run({ count: 1, ticks: this.ticks(), look: this.actions.look(), next: () => trial });
    this.selectNext = false;
  }

  // --- Experiments ------------------------------------------------------------------------------

  private trials(): number {
    return clamp(Math.round(Number(this.count.value) || 1), 1, 1000);
  }

  private ticks(): number {
    return Number(this.length.current);
  }

  private paintMode(): void {
    const mode = this.mode.current;
    const text: Record<Mode, string> = {
      random: "Worlds with random physics from the ranges sweeps use.",
      fill: "Mutates worlds where the map is still empty, so the trials spread over the two measures on the axes. Some stay random.",
      children: this.selected
        ? `Mutated children of ${this.selected.exp_id}: 2 to 5 of its levers changed each, and a new seed.`
        : "Pick a world on the map first; its children are mutated from it.",
    };
    setText(this.modeNote, text[mode]);
    this.size.el.hidden = mode === "children";
    this.startButton.disabled = !this.runner.running && mode === "children" && !this.selected;
  }

  private setStarted(): void {
    setText(this.startButton, "Stop");
    this.startButton.classList.remove("primary");
    this.startButton.disabled = false;
  }

  private finish(text: string): void {
    setText(this.startButton, "Start");
    this.startButton.classList.add("primary");
    this.progress.hidden = true;
    setText(this.progressText, text);
    this.paintMode();
  }

  private async start(): Promise<void> {
    const mode = this.mode.current;
    const parent = this.selected;
    if (mode === "children" && !parent) return;
    const scale = Number(this.size.current) as TrialScale;
    const random = rng(`${Date.now()}:${Math.random()}`);
    const next = (index: number): Trial => {
      if (mode === "children" && parent) {
        return { config: mutate(parent.config, random, parent.generation + 1, scaleOf(parent)), generation: parent.generation + 1, parent: parent.exp_id };
      }
      if (mode === "fill") {
        const pick = index >= FILL_SEEDS || this.alive().length >= FILL_SEEDS ? this.sparseParent(random) : null;
        if (pick && random() >= FILL_RANDOM) {
          return { config: mutate(pick.config, random, pick.generation + 1, scaleOf(pick)), generation: pick.generation + 1, parent: pick.exp_id };
        }
      }
      return { config: randomConfig(random, scale), generation: 0, parent: null };
    };
    this.setStarted();
    await this.runner.run({ count: this.trials(), ticks: this.ticks(), look: this.actions.look(), next });
  }

  private alive(): LocalEntry[] {
    return this.entries.filter((e) => !e.result?.extinct);
  }

  /** A world from a thinly filled part of the map: cells are drawn by 1 / their count. */
  private sparseParent(random: () => number): LocalEntry | null {
    const alive = this.alive();
    if (!alive.length) return null;
    const [x, y] = axesFor(this.xBy.current, this.yBy.current, alive);
    const bins = new Map<number, LocalEntry[]>();
    for (const e of alive) {
      const [px, py] = [x.pos(e), y.pos(e)];
      if (!Number.isFinite(px) || !Number.isFinite(py)) continue;
      const key = Math.min(FILL_BINS - 1, Math.floor(px * FILL_BINS)) * FILL_BINS + Math.min(FILL_BINS - 1, Math.floor(py * FILL_BINS));
      const bin = bins.get(key);
      if (bin) bin.push(e);
      else bins.set(key, [e]);
    }
    const cells = [...bins.values()];
    const total = cells.reduce((sum, c) => sum + 1 / c.length, 0);
    let r = random() * total;
    for (const cell of cells) {
      r -= 1 / cell.length;
      if (r <= 0) return cell[Math.floor(random() * cell.length)] ?? null;
    }
    return cells.at(-1)?.[0] ?? null;
  }

  // --- Archive ----------------------------------------------------------------------------------

  private async load(): Promise<void> {
    try {
      this.entries = await loadEntries();
    } catch (err) {
      setText(this.summary, `The saved worlds could not be read: ${err instanceof Error ? err.message : String(err)}`);
    }
    this.repaint();
  }

  private download(): void {
    const url = URL.createObjectURL(exportJson(this.entries));
    const a = h("a", { href: url, download: `flutterfly-browser-${new Date().toISOString().slice(0, 10)}.json` });
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 10_000);
  }

  private async upload(input: HTMLInputElement): Promise<void> {
    const file = input.files?.[0];
    input.value = "";
    if (!file) return;
    try {
      const added = await importJson(await file.text(), new Set(this.entries.map((e) => e.exp_id)));
      setText(this.progressText, `Imported ${fmtInt(added)} world${added === 1 ? "" : "s"}. Pictures are not part of exports; Watch shows them again.`);
      await this.load();
    } catch (err) {
      setText(this.progressText, `That file could not be imported: ${err instanceof Error ? err.message : String(err)}`);
    }
  }

  private async clear(): Promise<void> {
    if (!this.entries.length || this.runner.running) return;
    if (!window.confirm(`Delete all ${this.entries.length} worlds stored in this browser? Export them first to keep a copy.`)) return;
    await deleteEntries(this.entries.map((e) => e.exp_id));
    this.entries = [];
    this.select(null);
    this.repaint();
  }

  // --- Selection and hover ----------------------------------------------------------------------

  private select(entry: LocalEntry | null): void {
    this.selected = entry;
    this.scatter.setSelected(entry?.exp_id ?? null);
    this.paintCard();
    this.paintMode();
    this.paintRecent();
  }

  /** The latest worlds, newest first, to go back to one just made. */
  private paintRecent(): void {
    const all = this.entries;
    this.recent.hidden = all.length === 0;
    const limit = this.recentOpen ? RECENT_MORE : RECENT;
    const latest = [...all].sort((a, b) => b.created_unix_ms - a.created_unix_ms).slice(0, limit);
    this.recentMore.hidden = all.length <= RECENT;
    setText(this.recentMore, this.recentOpen ? "Fewer" : `${fmtInt(Math.min(all.length, RECENT_MORE))} latest`);
    const now = Date.now();
    this.recentList.replaceChildren(
      ...latest.map((e) => {
        const picture = e.thumb_url
          ? h("img", { src: e.thumb_url, alt: "", loading: "lazy" })
          : h("span", { class: "local-recent-blank" }, e.result?.extinct ? "†" : "");
        const facts = e.result?.extinct
          ? "died out"
          : [`${fmtCompact(e.live_count)} cells`, Number.isFinite(e.strains) ? `${fmtFixed(e.strains!, e.strains! < 10 ? 1 : 0)} strains` : ""]
              .filter(Boolean)
              .join(" · ");
        const item = h(
          "button",
          {
            type: "button",
            class: "local-recent-item",
            "aria-current": e === this.selected ? "true" : undefined,
            title: `Select ${e.exp_id} on the map`,
          },
          picture,
          h(
            "span",
            { class: "local-recent-text" },
            h("strong", {}, e.exp_id, e.star ? h("span", { class: "local-recent-star" }, " ★") : null),
            h("span", {}, `${ago(now - e.created_unix_ms)} · gen ${e.generation}${e.parent_exp_id ? ` of ${e.parent_exp_id}` : ""}`),
            h("span", {}, facts),
          ),
        );
        item.addEventListener("click", () => this.select(e));
        item.addEventListener("pointerenter", () => this.scatter.setHovered(e.exp_id));
        item.addEventListener("pointerleave", () => this.scatter.setHovered(null));
        return h("li", {}, item);
      }),
    );
  }

  private paintCard(): void {
    const e = this.selected;
    this.card.hidden = !e;
    if (!e) return;
    const star = h("button", { type: "button", "aria-pressed": String(Boolean(e.star)) }, e.star ? "★ Favourite" : "☆ Favourite");
    const watch = h("button", { type: "button", class: "primary", title: "Run this world in the microscope from tick 0" }, "Watch");
    const evolve = h("button", { type: "button", title: "Run mutated children of this world" }, "Evolve children");
    const remove = h("button", { type: "button", class: "danger" }, "Delete");
    watch.addEventListener("click", () => this.actions.watch(e));
    evolve.addEventListener("click", () => {
      this.mode.commit("children");
      if (!this.runner.running) void this.start();
    });
    star.addEventListener("click", () => {
      e.star = !e.star;
      void markEntry(e, e.star, e.note ?? "");
      this.scatter.setMarks((id) => this.markOf(id));
      this.paintCard();
    });
    remove.addEventListener("click", () => {
      void deleteEntries([e.exp_id]).then(() => {
        this.entries = this.entries.filter((x) => x !== e);
        this.select(null);
        this.repaint();
      });
    });
    const parent = e.parent_exp_id ? this.entries.find((x) => x.exp_id === e.parent_exp_id) : undefined;
    this.card.replaceChildren(
      h("header", {}, h("strong", {}, e.exp_id), h("span", {}, `gen ${e.generation}`)),
      e.thumb_url
        ? h("img", { class: "local-card-picture", src: e.thumb_url, alt: `${e.exp_id} at tick ${fmtInt(e.tick)}` })
        : h("p", { class: "local-note" }, e.result?.extinct ? "Every cell died." : "No picture."),
      h("dl", { class: "local-hud" }, ...facts(e, parent)),
      h("div", { class: "local-row" }, watch, evolve),
      h("div", { class: "local-row" }, star, remove),
    );
  }

  private markOf(id: string): { star: boolean; note: string } {
    const e = this.entries.find((x) => x.exp_id === id);
    return { star: Boolean(e?.star), note: e?.note ?? "" };
  }

  private hover(entry: LocalEntry | null, x: number, y: number): void {
    const tip = this.tooltip;
    tip.hidden = entry === null;
    if (!entry) return;
    tip.replaceChildren(
      h("header", {}, h("strong", {}, entry.exp_id), h("span", {}, `gen ${entry.generation}`)),
      ...(entry.thumb_url ? [h("img", { class: "local-card-picture", src: entry.thumb_url, alt: "" })] : []),
      h("dl", {}, ...facts(entry, undefined).slice(0, 12)),
    );
    const { offsetWidth: w, offsetHeight: hgt } = tip;
    const left = x + 18 + w + EDGE > window.innerWidth ? x - 18 - w : x + 18;
    tip.style.left = `${clamp(left, EDGE, Math.max(EDGE, window.innerWidth - w - EDGE))}px`;
    tip.style.top = `${clamp(y - 30, EDGE, Math.max(EDGE, window.innerHeight - hgt - EDGE))}px`;
  }

  // --- Painting ---------------------------------------------------------------------------------

  private layout(): void {
    if (!this.visible) return;
    const { innerWidth: w, innerHeight: hgt } = window;
    const narrow = w < 640;
    const panel = document.querySelector(".local-panel")?.getBoundingClientRect();
    this.scatter.layout(w, hgt, {
      top: this.toolbar.getBoundingClientRect().bottom,
      right: 0,
      bottom: narrow && panel ? hgt - panel.top : 0,
      left: !narrow && panel ? panel.right : 0,
    });
  }

  private repaint(): void {
    const entries = this.entries;
    const scale = new ColorScale(METRICS[this.colorBy.current], entries);
    this.scatter.setData(entries, scale, axesFor(this.xBy.current, this.yBy.current, entries));
    this.scatter.setMarks((id) => this.markOf(id));
    this.empty.hidden = entries.length > 0;
    const extinct = entries.filter((e) => e.result?.extinct).length;
    setText(
      this.summary,
      entries.length
        ? `${fmtInt(entries.length)} world${entries.length === 1 ? "" : "s"} stored in this browser` + (extinct ? `, ${fmtInt(extinct)} died out` : "") + "."
        : "No worlds stored in this browser yet.",
    );
    if (this.selected && !entries.includes(this.selected)) this.select(null);
    else this.paintRecent();
    this.layout();
  }
}

/** How long ago, in words. */
function ago(ms: number): string {
  const minutes = Math.floor(ms / 60_000);
  if (minutes < 1) return "just now";
  if (minutes < 60) return `${minutes} min ago`;
  const hours = Math.floor(minutes / 60);
  if (hours < 24) return `${hours} h ago`;
  const days = Math.floor(hours / 24);
  return days < 14 ? `${days} d ago` : new Date(Date.now() - ms).toLocaleDateString();
}

function facts(e: LocalEntry, parent: LocalEntry | undefined): HTMLElement[] {
  const row = (label: string, value: string) => [h("dt", {}, label), h("dd", {}, value)];
  const r = e.result;
  const cfg = e.config;
  return [
    ...row("Live cells", `${fmtInt(e.live_count)} of ${fmtCompact(e.target_pop)}`),
    ...row("Mean speed", fmtFixed(e.mean_speed, 3)),
    ...row("Turnover", `${fmtFixed((e.turnover ?? NaN) * 1000, 2)} ‰`),
    ...row("Mean energy", fmtFixed(r?.mean_energy ?? NaN, 2)),
    ...row("Genome diversity", Number.isFinite(e.genome_diversity) ? `${fmtFixed(e.genome_diversity! * 100, 1)} %` : "–"),
    ...row("Strains", Number.isFinite(e.strains) ? fmtFixed(e.strains!, e.strains! < 10 ? 1 : 0) : "–"),
    ...row("World", `${fmtInt(e.grid_size)}² · ${String(cfg.init_mode ?? "?")}`),
    ...row("Ran", `${fmtInt(e.tick)} ticks${r ? ` in ${fmtFixed(r.elapsed_ms / 1000, 1)} s` : ""}`),
    ...row("Oases", String(cfg.num_oases ?? "–")),
    ...row("Seed", String(e.seed)),
    ...(parent || e.parent_exp_id ? row("Parent", e.parent_exp_id ?? "") : []),
  ];
}
