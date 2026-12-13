import { continueTries, deleteTries, fetchTries, fetchTriesDetail, startTries, stopTries } from "./api";
import { Segmented, Toggle } from "./controls";
import type { Telemetry, TriesDetail, TriesGpu, TriesList, TriesRun, TryKind, TryResult } from "./protocol";
import { fmtInt, h, loadPref, savePref, setText } from "./util";

const KINDS = [
  ["nudge", "Nudge"],
  ["move", "Move"],
  ["rotate", "Rotate"],
  ["weight", "Weight"],
  ["adhesion", "Adhesion"],
  ["kill", "Kill"],
  ["clone", "Clone"],
] as const satisfies readonly (readonly [TryKind, string])[];

/** How long each try runs, and where it is measured on the way. */
const LENGTHS = [
  [500, "500 ticks"],
  [2000, "2000"],
  [5000, "5000"],
] as const;
const SAMPLES: Record<(typeof LENGTHS)[number][0], number[]> = {
  500: [100, 500],
  2000: [100, 500, 2000],
  5000: [500, 2000, 5000],
};
const WORKERS = [
  [1, "1"],
  [2, "2"],
  [4, "4"],
] as const;
const PAGE = 25;
const BUSY_POLL_MS = 2000;
const IDLE_POLL_MS = 10_000;

interface TriesPrefs {
  tries: number;
  length: (typeof LENGTHS)[number][0];
  workers: (typeof WORKERS)[number][0];
  kinds: TryKind[];
  pauseLive: boolean;
}
const DEFAULTS: TriesPrefs = {
  tries: 100,
  length: 2000,
  workers: 2,
  kinds: KINDS.map(([k]) => k),
  pauseLive: true,
};

export interface TriesHandlers {
  /** Opens a finished try in the live world, at its fork point. */
  openTry(run: string, index: number): void;
  onError(message: string): void;
  onInfo(message: string): void;
}

/**
 * Drawer section for random tries: fork this GPU's world many times, each time changing a random
 * cell in a random way, and rank which changes made the biggest difference.
 */
export class TriesPanel {
  readonly els: HTMLElement[];
  private readonly prefs: TriesPrefs;
  private telemetry: Telemetry | null = null;
  private runs: TriesRun[] = [];
  private selected: string | null = null;
  private detail: TriesDetail | null = null;
  private shown = PAGE;
  private timer: number | undefined;
  private paintedRuns = "";
  private paintedDetail = "";
  private readonly triesInput: HTMLInputElement;
  /** GPUs this server runs, and those chosen to run tries on (null: the one being viewed). */
  private available: { id: number; name: string }[] = [];
  private gpus: Set<number> | null = null;
  private readonly gpuPills = h("div", { class: "segmented", role: "group", "aria-label": "GPUs for random tries" });
  private readonly gpuField = h("div", { class: "field", hidden: true }, h("span", { class: "field-label" }, "GPUs"), this.gpuPills);
  private readonly kindButtons = new Map<TryKind, HTMLButtonElement>();
  private readonly startButton = h("button", { type: "button", class: "primary" }, "Start random tries");
  private readonly runList = h("div", { class: "tries-runs" });
  private readonly detailEl = h("div", { class: "tries-detail" });

  constructor(private readonly handlers: TriesHandlers) {
    const saved = { ...DEFAULTS, ...loadPref<Partial<TriesPrefs>>("tries", {}) };
    this.prefs = {
      tries: clampTries(Number(saved.tries) || DEFAULTS.tries),
      length: LENGTHS.some(([v]) => v === saved.length) ? saved.length : DEFAULTS.length,
      workers: WORKERS.some(([v]) => v === saved.workers) ? saved.workers : DEFAULTS.workers,
      kinds: Array.isArray(saved.kinds) ? saved.kinds.filter((k) => KINDS.some(([v]) => v === k)) : DEFAULTS.kinds,
      pauseLive: saved.pauseLive !== false,
    };
    if (this.prefs.kinds.length === 0) this.prefs.kinds = DEFAULTS.kinds;

    this.triesInput = h("input", { type: "number", min: 1, max: 100000, step: 1, value: String(this.prefs.tries), "aria-label": "Tries" });
    this.triesInput.addEventListener("change", () => {
      const tries = clampTries(this.triesInput.valueAsNumber);
      this.triesInput.value = String(tries);
      this.update({ tries });
    });
    const kinds = h("div", { class: "segmented tries-kinds", role: "group", "aria-label": "Kinds of change" });
    for (const [kind, label] of KINDS) {
      const b = h("button", { type: "button" }, label);
      b.addEventListener("click", () => {
        const on = this.prefs.kinds.includes(kind);
        if (on && this.prefs.kinds.length === 1) return;
        this.update({ kinds: on ? this.prefs.kinds.filter((k) => k !== kind) : [...this.prefs.kinds, kind] });
        this.paintKinds();
      });
      this.kindButtons.set(kind, b);
      kinds.append(b);
    }
    this.paintKinds();
    this.startButton.addEventListener("click", () => void this.start());

    this.els = [
      h(
        "p",
        { class: "note" },
        "Forks this GPU's world as it is now. Every try changes one random cell in a random way and runs " +
          "beside the unchanged world; the list ranks which changes made the biggest difference.",
      ),
      h("label", { class: "field" }, h("span", { class: "field-label" }, "Tries"), this.triesInput),
      new Segmented("Length of each try", LENGTHS, this.prefs.length, (length) => this.update({ length })).el,
      h("div", { class: "field" }, h("span", { class: "field-label" }, "Kinds of change"), kinds),
      this.gpuField,
      new Segmented("Tries at once per GPU", WORKERS, this.prefs.workers, (workers) => this.update({ workers })).el,
      new Toggle("Pause the live world meanwhile", this.prefs.pauseLive, (pauseLive) => this.update({ pauseLive })).el,
      this.startButton,
      this.runList,
      this.detailEl,
    ];
    document.addEventListener("visibilitychange", () => {
      if (!document.hidden) void this.poll();
    });
    void this.poll();
  }

  setTelemetry(t: Telemetry): void {
    const first = this.telemetry === null || this.telemetry.gpu_id !== t.gpu_id;
    this.telemetry = t;
    if (first) this.paintGpus();
  }

  /** The GPUs a run goes on: the chosen ones, or the one being viewed. */
  private chosenGpus(): number[] {
    const known = new Set(this.available.map((g) => g.id));
    const chosen = [...(this.gpus ?? [])].filter((g) => known.has(g)).sort((a, b) => a - b);
    if (chosen.length) return chosen;
    return this.telemetry ? [this.telemetry.gpu_id] : [];
  }

  /** Every GPU of the machine: a run does not need a live world on the GPUs it uses. */
  private acceptList(list: TriesList): void {
    if (Array.isArray(list.gpus)) {
      this.available = list.gpus.map((g: TriesGpu) => ({ id: g.index, name: g.name }));
      this.paintGpus();
    }
    this.acceptRuns(list.runs);
  }

  private paintGpus(): void {
    // One GPU needs no choice.
    this.gpuField.hidden = this.available.length < 2;
    const key = this.available.map((g) => `${g.id}:${g.name}`).join("|");
    if (this.gpuPills.dataset.key !== key) {
      this.gpuPills.dataset.key = key;
      this.gpuPills.replaceChildren(
        ...this.available.map((g) => {
          const pill = h("button", { type: "button", "data-gpu": g.id, title: g.name }, `GPU ${g.id}`);
          pill.addEventListener("click", () => {
            const chosen = new Set(this.chosenGpus());
            if (chosen.has(g.id) && chosen.size > 1) chosen.delete(g.id);
            else chosen.add(g.id);
            this.gpus = chosen;
            this.paintGpus();
          });
          return pill;
        }),
      );
    }
    const chosen = new Set(this.chosenGpus());
    for (const pill of this.gpuPills.querySelectorAll("button")) {
      pill.setAttribute("aria-pressed", String(chosen.has(Number(pill.dataset.gpu))));
    }
    const names = new Set(this.available.filter((g) => chosen.has(g.id)).map((g) => g.name));
    this.gpuPills.title = names.size > 1 ? "These GPUs are different models: their tries may not be comparable." : "";
  }

  private update(patch: Partial<TriesPrefs>): void {
    Object.assign(this.prefs, patch);
    savePref("tries", this.prefs);
  }

  private paintKinds(): void {
    for (const [kind, b] of this.kindButtons) b.setAttribute("aria-pressed", String(this.prefs.kinds.includes(kind)));
  }

  private get busy(): boolean {
    return this.runs.some((r) => r.state === "starting" || r.state === "running" || r.state === "stopping");
  }

  // --- Server -------------------------------------------------------------------------------

  private async start(): Promise<void> {
    const t = this.telemetry;
    if (!t) return;
    this.startButton.disabled = true;
    setText(this.startButton, "Saving the world…");
    try {
      const list = await startTries({
        gpu_id: t.gpu_id,
        gpus: this.chosenGpus(),
        tries: this.prefs.tries,
        samples: SAMPLES[this.prefs.length],
        kinds: this.prefs.kinds.length === KINDS.length ? undefined : this.prefs.kinds,
        workers_per_gpu: this.prefs.workers,
        pause_live: this.prefs.pauseLive,
      });
      this.acceptList(list);
      // The newest run is the one just started.
      const newest = list.runs[0];
      if (newest) this.select(newest.id);
    } catch (err) {
      this.handlers.onError(message(err));
    }
    setText(this.startButton, "Start random tries");
    this.paintStart();
    this.schedule();
  }

  private async act(request: () => Promise<TriesList>): Promise<void> {
    try {
      this.acceptList(await request());
    } catch (err) {
      this.handlers.onError(message(err));
    }
    await this.refreshDetail();
    this.schedule();
  }

  private async poll(): Promise<void> {
    if (!document.hidden) {
      await fetchTries().then((list) => this.acceptList(list), () => undefined);
      await this.refreshDetail();
    }
    this.schedule();
  }

  private schedule(): void {
    window.clearTimeout(this.timer);
    this.timer = window.setTimeout(() => void this.poll(), this.busy ? BUSY_POLL_MS : IDLE_POLL_MS);
  }

  private async refreshDetail(): Promise<void> {
    const id = this.selected;
    const run = this.runs.find((r) => r.id === id);
    if (!id || !run) {
      this.detail = null;
      this.paintDetail();
      return;
    }
    // Nothing to rank before the run has written its fork point.
    if (run.fork_tick === null) return;
    // A finished run does not change: fetch it once.
    const stale = !this.detail || this.detail.run.id !== id || this.detail.results.length !== run.done
      || this.detail.run.state !== run.state;
    if (!stale) return;
    try {
      const detail = await fetchTriesDetail(id);
      if (this.selected === id) {
        this.detail = detail;
        this.paintDetail();
      }
    } catch {
      // Not written yet: the run is still measuring the unchanged world.
    }
  }

  private select(id: string | null): void {
    this.selected = id;
    this.detail = null;
    this.shown = PAGE;
    this.paintedRuns = "";
    this.acceptRuns(this.runs);
    this.paintDetail();
    void this.refreshDetail();
  }

  // --- Painting -----------------------------------------------------------------------------

  private paintStart(): void {
    const running = this.runs.find((r) => r.state === "starting" || r.state === "running" || r.state === "stopping");
    this.startButton.disabled = running !== undefined;
    this.startButton.title = running ? `${running.id} is running` : "";
  }

  private acceptRuns(runs: TriesRun[]): void {
    const before = new Map(this.runs.map((r) => [r.id, r.state]));
    this.runs = runs;
    for (const r of runs) {
      const was = before.get(r.id);
      if (was && was !== r.state && r.state === "done") this.handlers.onInfo(`Random tries finished: ${r.id}`);
      if (was && was !== r.state && r.state === "failed") this.handlers.onError(`Random tries failed: ${r.message ?? r.id}`);
    }
    if (this.selected && !runs.some((r) => r.id === this.selected)) this.selected = null;
    this.paintStart();
    const shape = JSON.stringify([this.selected, runs]);
    if (shape === this.paintedRuns) return;
    this.paintedRuns = shape;
    this.runList.replaceChildren(...runs.map((r) => this.runRow(r)));
  }

  private runRow(r: TriesRun): HTMLElement {
    const active = r.state === "starting" || r.state === "running" || r.state === "stopping";
    const button = (label: string, title: string, onClick: () => void, disabled = false) => {
      const b = h("button", { type: "button", title, disabled }, label);
      b.addEventListener("click", onClick);
      return b;
    };
    const buttons: HTMLElement[] = [];
    if (this.selected !== r.id) buttons.push(button("Show", "Show the ranking", () => this.select(r.id)));
    if (active) {
      buttons.push(button("Stop", "Finished tries stay; continue later", () => void this.act(() => stopTries(r.id)), r.state === "stopping"));
    } else {
      buttons.push(
        button(
          r.done >= r.tries ? `+${fmtInt(this.prefs.tries)} tries` : "Continue",
          r.done >= r.tries ? `Run ${fmtInt(this.prefs.tries)} more tries` : "Run the remaining tries",
          () => void this.continueRun(r),
          this.busy || !this.telemetry,
        ),
        button("Delete", "Delete this run and its results", () => {
          if (window.confirm(`Delete the random tries ${r.id}?`)) void this.act(() => deleteTries(r.id));
        }),
      );
    }
    const facts = [
      r.preset_name,
      r.fork_tick != null ? `fork at ${fmtInt(r.fork_tick)}` : null,
      r.samples.length ? `${fmtInt(r.samples[r.samples.length - 1]!)} ticks` : null,
      new Date(r.created_unix_ms).toLocaleString(),
    ];
    return h(
      "div",
      { class: this.selected === r.id ? "video tries-run selected" : "video tries-run" },
      h("strong", {}, r.id),
      active && h("progress", { max: Math.max(1, r.tries), value: r.done, "aria-label": `Progress of ${r.id}` }),
      h("p", { class: r.state === "failed" ? "note video-error" : "note" }, describeRun(r)),
      ...r.warnings.map((w) => h("p", { class: "note video-error" }, w)),
      h("p", { class: "note" }, facts.filter(Boolean).join(" · ")),
      h("div", { class: "row wrap" }, ...buttons),
    );
  }

  private async continueRun(r: TriesRun): Promise<void> {
    const t = this.telemetry;
    if (!t) return;
    const tries = r.done >= r.tries ? r.tries + this.prefs.tries : r.tries;
    await this.act(() =>
      continueTries(r.id, {
        gpu_id: t.gpu_id,
        gpus: this.chosenGpus(),
        tries,
        workers_per_gpu: this.prefs.workers,
        pause_live: this.prefs.pauseLive,
      }));
    if (this.selected !== r.id) this.select(r.id);
  }

  private paintDetail(): void {
    const d = this.detail;
    const shape = d ? JSON.stringify([d.run.id, d.results.length, d.run.state, this.shown]) : "";
    if (shape === this.paintedDetail) return;
    this.paintedDetail = shape;
    if (!d) {
      this.detailEl.replaceChildren();
      return;
    }
    const measured = d.results.filter((r) => r.score !== null);
    const kinds = d.by_kind.map((k) =>
      h(
        "tr",
        {},
        h("td", {}, kindLabel(k.kind)),
        h("td", {}, fmtInt(k.count)),
        h("td", {}, percent(k.mean_score)),
        h("td", {}, percent(k.max_score)),
      ));
    const rows = d.results.slice(0, this.shown).map((r, i) => this.resultRow(r, i < measured.length ? i + 1 : null, d.run.id));
    const more = h("button", { type: "button" }, `Show ${Math.min(PAGE, d.results.length - this.shown)} more`);
    more.addEventListener("click", () => {
      this.shown += PAGE;
      this.paintDetail();
    });
    const hide = h("button", { type: "button" }, "Hide");
    hide.addEventListener("click", () => this.select(null));
    const parts: (HTMLElement | false)[] = [
      h("div", { class: "row" }, h("strong", { class: "tries-title" }, `Ranking of ${d.run.id}`), hide),
      h(
        "p",
        { class: "note" },
        "Difference: how much the population moved between regions compared with the unchanged world, " +
          `at the last measuring point. Watch opens a try paused at its fork point.`,
      ),
      kinds.length > 0 &&
        h(
          "table",
          { class: "tries-kinds-table" },
          h("thead", {}, h("tr", {}, h("th", {}, "Kind"), h("th", {}, "Tries"), h("th", {}, "Mean"), h("th", {}, "Max"))),
          h("tbody", {}, ...kinds),
        ),
      d.results.length === 0 && h("p", { class: "note" }, "No try has finished yet."),
      h("ol", { class: "tries-results" }, ...rows),
      d.results.length > this.shown && more,
    ];
    this.detailEl.replaceChildren(...parts.filter((p): p is HTMLElement => p !== false));
  }

  private resultRow(r: TryResult, rank: number | null, run: string): HTMLElement {
    const watch = h("button", { type: "button", title: `Open try #${r.index} at its fork point`, disabled: r.score === null }, "Watch");
    watch.addEventListener("click", () => this.handlers.openTry(run, r.index));
    const facts = [
      r.score !== null ? `difference ${percent(r.score)}` : `not possible: ${r.skipped ?? "?"}`,
      r.score !== null ? `population ${r.population_delta > 0 ? "+" : ""}${fmtInt(r.population_delta)}` : null,
      r.absorbed_at != null ? `absorbed by +${fmtInt(r.absorbed_at)}` : null,
      r.extinct_at != null ? `died out by +${fmtInt(r.extinct_at)}` : null,
      r.capacity_limited ? "world full" : null,
    ];
    return h(
      "li",
      {},
      h(
        "div",
        {},
        h("strong", {}, `${rank !== null ? `${rank}. ` : ""}${r.description}`),
        h("span", { class: "note" }, `#${r.index} · ${facts.filter(Boolean).join(" · ")}`),
      ),
      watch,
    );
  }
}

function describeRun(r: TriesRun): string {
  const count = `${fmtInt(r.done)} of ${fmtInt(r.tries)} tries`;
  switch (r.state) {
    case "starting":
      return `${count} · ${r.message ?? "starting"}`;
    case "running": {
      const rate = r.tries_per_min == null ? "" : ` · ${r.tries_per_min.toFixed(r.tries_per_min < 10 ? 1 : 0)}/min`;
      const left = r.eta_s == null ? "" : ` · ${duration(r.eta_s)} left`;
      const on = r.gpus.length > 1 ? ` · GPUs ${r.gpus.join(", ")}` : "";
      return `${count}${rate}${left}${on}`;
    }
    case "stopping":
      return `${count} · stopping…`;
    case "stopped":
      return `${count} · stopped`;
    case "done":
      return `${count} · done`;
    case "failed":
      return r.message ?? "Failed";
  }
}

function duration(seconds: number): string {
  if (seconds < 90) return `${Math.ceil(seconds)} s`;
  if (seconds < 5400) return `${Math.ceil(seconds / 60)} min`;
  return `${(seconds / 3600).toFixed(1)} h`;
}

function percent(v: number): string {
  return `${(v * 100).toFixed(v < 0.1 ? 2 : 1)}%`;
}

function kindLabel(kind: TryKind): string {
  return KINDS.find(([k]) => k === kind)?.[1] ?? kind;
}

function clampTries(v: number): number {
  return Number.isFinite(v) ? Math.max(1, Math.min(100_000, Math.round(v))) : DEFAULTS.tries;
}

function message(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
}
