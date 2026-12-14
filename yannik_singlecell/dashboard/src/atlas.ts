import { fetchArchive } from "./api";
import { AtlasPanel, fmtTime, picture, statusTag, type PanelActions } from "./atlas-panel";
import { AXES, axesFor, isAxisKey, type AxisKey } from "./axes";
import type { LinkState } from "./connection";
import { Marks, hasNote } from "./marks";
import { tagCounts, tagPills } from "./tags";
import { Segmented, Select, Toggle } from "./controls";
import { ColorScale, METRICS, isActive, leadMetric, usableMetric, type MetricKey } from "./metrics";
import type { ArchiveEntry, ArchiveResponse, CheckpointInfo, GpuInfo } from "./protocol";
import { Scatter } from "./scatter";
import { SweepPanel } from "./sweep-panel";
import { clamp, fmtCompact, fmtFixed, fmtInt, fmtSigned, h, loadPref, savePref, setText } from "./util";
import { parseVlmVerdict, vlmPills } from "./vlm";

/** While the atlas is hidden only its badge needs the archive, so it polls less often. */
const POLL_VISIBLE_MS = 5000;
const POLL_HIDDEN_MS = 30_000;
const PANEL_WIDTH = 400;
/** Matches the stylesheet: below this width the panel becomes a bottom sheet. */
const SHEET_BREAKPOINT = 860;
const SHEET_HEIGHT = 0.46;
const EDGE = 12;

export interface AtlasActions extends Omit<PanelActions, "select" | "highlight"> {
  /** New archive contents arrived. */
  onArchive(activeCount: number): void;
  onError(message: string): void;
  onInfo(message: string): void;
}

/** The Discovery Atlas view: scatter plot, its controls, hover card and side panel. */
export class Atlas {
  private readonly scatter: Scatter;
  private readonly panel: AtlasPanel;
  private readonly toolbar: HTMLElement;
  private readonly tooltip = h("div", { class: "atlas-tip", role: "tooltip", hidden: true });
  private readonly empty = h("div", { class: "atlas-empty", hidden: true });
  private readonly sweepCommand = h("code");
  private readonly legend = { title: h("strong"), bar: h("span"), lo: h("span"), hi: h("span"), note: h("p") };
  private readonly status = h("p", { class: "atlas-status", role: "status" });
  private readonly search = h("input", {
    type: "text",
    placeholder: "Filter by ID, preset, tag, note",
    autocomplete: "off",
    spellcheck: false,
    "aria-label": "Filter by experiment ID, preset, tag or note",
  });
  private readonly refreshButton = h("button", { type: "button" }, "Refresh");
  private readonly colorBy: Segmented<MetricKey>;
  private readonly xBy: Select<AxisKey>;
  private readonly yBy: Select<AxisKey>;
  private readonly retired: Toggle;
  private readonly auto: Toggle;
  private readonly markedOnly: Toggle;
  /** "" for every world, UNTAGGED, or a tag. */
  private readonly tagFilter = h("select", { "aria-label": "Show worlds with this tag" });
  private readonly marks: Marks;

  private archive: ArchiveResponse | null = null;
  private archiveKey = "";
  private failed = false;
  private scale = new ColorScale(METRICS.butterfly_score, []);
  private selected: string | null = null;
  private tipFor: ArchiveEntry | null = null;
  private visible = false;
  private loading = false;
  private timer: number | undefined;

  constructor(
    private readonly root: HTMLElement,
    private readonly actions: AtlasActions,
  ) {
    const canvas = h("canvas", {
      "aria-label":
        "Scatter plot of archived worlds by the chosen axes, visual similarity by default. The leaderboard lists the same entries.",
      role: "img",
    });
    this.scatter = new Scatter(canvas, {
      onHover: (entry, x, y) => this.hover(entry, x, y),
      onSelect: (entry) => this.select(entry?.exp_id ?? null),
    });

    this.marks = new Marks(
      () => this.marksChanged(),
      (message) => actions.onError(message),
    );
    this.scatter.setMarks((id) => this.marks.get(id));

    const savedColor = loadPref<MetricKey>("atlas.color", "lifeform_score");
    this.colorBy = new Segmented<MetricKey>(
      "Color by",
      [
        ["lifeform_score", "Lifeform"],
        ["butterfly_score", "Butterfly"],
        ["oe_score", "OE"],
        ["symmetry_score", "Symmetry"],
        ["generation", "Generation"],
      ],
      savedColor in METRICS ? savedColor : "lifeform_score",
      (key) => {
        savePref("atlas.color", key);
        this.repaint();
      },
    );
    const axis = (name: string, label: string, fallback: AxisKey) => {
      const saved = loadPref<string>(`atlas.${name}`, fallback);
      const choice = new Select<AxisKey>(
        label,
        Object.values(AXES)
          .filter((spec) => !spec.browserOnly)
          .map((spec) => [spec.key, spec.label] as const),
        isAxisKey(saved) ? saved : fallback,
        (key) => {
          savePref(`atlas.${name}`, key);
          this.repaint();
        },
      );
      choice.el.classList.add("atlas-axis");
      return choice;
    };
    this.xBy = axis("x", "X", "pc1");
    this.yBy = axis("y", "Y", "pc2");
    this.retired = new Toggle("Show retired", loadPref("atlas.retired", true), (on) => {
      savePref("atlas.retired", on);
      this.scatter.setRetired(on);
      this.paintList();
    });
    const lineage = new Toggle("Lineage", loadPref("atlas.lineage", true), (on) => {
      savePref("atlas.lineage", on);
      this.scatter.setLineage(on);
    });
    this.markedOnly = new Toggle("★ Only", loadPref("atlas.markedOnly", false), (on) => {
      savePref("atlas.markedOnly", on);
      this.hover(null, 0, 0);
      this.paintList();
    });
    this.markedOnly.el.title = "Show only favourites and worlds with notes";
    this.tagFilter.dataset.want = loadPref("atlas.tag", "");
    this.tagFilter.addEventListener("change", () => {
      this.tagFilter.dataset.want = this.tagFilter.value;
      savePref("atlas.tag", this.tagFilter.value);
      this.hover(null, 0, 0);
      this.paintList();
    });
    this.paintTagFilter();
    this.auto = new Toggle("Auto-refresh", loadPref("atlas.auto", true), (on) => {
      savePref("atlas.auto", on);
      if (on) void this.poll();
      else window.clearTimeout(this.timer);
    });
    this.scatter.setRetired(this.retired.current);
    this.scatter.setLineage(lineage.current);

    this.search.addEventListener("input", () => {
      this.hover(null, 0, 0);
      this.paintList();
    });
    this.refreshButton.addEventListener("click", () => void this.refresh());

    this.toolbar = h(
      "div",
      { class: "atlas-tools" },
      this.search,
      this.colorBy.el,
      h("div", { class: "atlas-axes", role: "group", "aria-label": "Axes" }, this.xBy.el, this.yBy.el),
      this.retired.el,
      lineage.el,
      this.markedOnly.el,
      h("label", { class: "atlas-tag-filter" }, h("span", {}, "Tag"), this.tagFilter),
    );
    const button = (label: string, title: string, run: () => void) => {
      const el = h("button", { type: "button", title }, label);
      el.addEventListener("click", run);
      return el;
    };
    const zoomOut = button("−", "Zoom out", () => this.scatter.zoomBy(1 / 1.6));
    const zoomIn = button("+", "Zoom in", () => this.scatter.zoomBy(1.6));
    zoomOut.setAttribute("aria-label", "Zoom out");
    zoomIn.setAttribute("aria-label", "Zoom in");
    const dock = h(
      "div",
      { class: "atlas-dock" },
      h(
        "div",
        { class: "atlas-legend" },
        this.legend.title,
        this.legend.lo,
        this.legend.bar,
        this.legend.hi,
        this.legend.note,
      ),
      h("div", { class: "atlas-zoom" }, zoomOut, zoomIn, button("Fit All", "Fit all (F)", () => this.fit())),
    );
    const side = h(
      "aside",
      { class: "atlas-panel", "aria-label": "Leaderboard and inspector" },
      this.status,
      h("div", { class: "atlas-sync" }, this.auto.el, this.refreshButton),
    );
    const sweep = new SweepPanel({
      onError: (message) => actions.onError(message),
      onInfo: (message) => actions.onInfo(message),
      // The first report can only arrive after this constructor, once the panel exists.
      onSteer: () => this.panel.refreshSteering(),
      knownTags: () => this.knownTags(),
    });
    this.panel = new AtlasPanel(
      side,
      {
        ...actions,
        select: (id) => this.select(id),
        highlight: (id) => this.scatter.setHovered(id),
      },
      sweep,
      this.marks,
      () => this.knownTags(),
    );
    this.empty.append(
      h("h2", {}, "No discoveries yet"),
      h("p", {}, "Start a sweep in the Sweep tab, or on the GPU host from the evaluator folder. Worlds appear here as the archive admits them."),
      this.sweepCommand,
    );
    this.setGpu([], null, "idle");
    root.append(canvas, this.empty, this.toolbar, dock, side, this.tooltip);

    window.addEventListener("resize", () => this.layout());
    document.addEventListener("visibilitychange", () => {
      if (!document.hidden && this.auto.current) void this.poll();
    });
    this.repaint();
    void this.poll();
  }

  // --- State in ---------------------------------------------------------------------------------

  setVisible(visible: boolean): void {
    if (visible === this.visible) return;
    this.visible = visible;
    this.root.hidden = !visible;
    this.hover(null, 0, 0);
    this.layout();
    this.scatter.setActive(visible);
    this.panel.setVisible(visible);
    if (visible && this.auto.current) void this.poll();
  }

  setGpu(gpus: readonly GpuInfo[], gpu: number | null, link: LinkState): void {
    this.panel.setGpu(gpus, gpu, link);
    const ids = gpus.map((g) => g.gpu_id).join() || "0";
    setText(this.sweepCommand, `uv run flutterfly-eval sweep --gpus ${ids} --trials 300`);
  }

  setCheckpoints(list: readonly CheckpointInfo[]): void {
    this.panel.setCheckpoints(list);
  }

  fit(): void {
    this.scatter.fit();
  }

  clearSelection(): void {
    this.select(null);
  }

  /** Stars or unstars the selected entry. */
  toggleStar(): void {
    if (this.selected !== null) this.marks.toggleStar(this.selected);
  }

  // --- Loading ----------------------------------------------------------------------------------

  private async poll(): Promise<void> {
    window.clearTimeout(this.timer);
    if (!document.hidden) await this.load();
    if (!this.auto.current) return;
    window.clearTimeout(this.timer);
    this.timer = window.setTimeout(
      () => void this.poll(),
      this.visible ? POLL_VISIBLE_MS : POLL_HIDDEN_MS,
    );
  }

  private async refresh(): Promise<void> {
    this.refreshButton.disabled = true;
    await this.load();
    this.refreshButton.disabled = false;
    if (this.failed) this.actions.onError("Could not load the archive.");
  }

  private async load(): Promise<void> {
    if (this.loading) return;
    this.loading = true;
    try {
      // Marks are a nicety: the archive still loads when they do not.
      const [archive] = await Promise.all([
        fetchArchive(),
        this.marks.load().catch((err: unknown) => console.warn("Marks refresh failed", err)),
      ]);
      this.failed = false;
      const key = `${archive.updated_unix_ms}/${archive.total_evaluated}/${archive.entries.length}`;
      // An archive without a timestamp cannot be compared, so always take it.
      if (key !== this.archiveKey || archive.updated_unix_ms === 0) {
        this.archiveKey = key;
        this.archive = archive;
        this.panel.prune(new Set(archive.entries.map((e) => e.exp_id)));
        this.paintTagFilter();
        this.repaint();
        this.actions.onArchive(archive.entries.filter(isActive).length);
      }
    } catch (err) {
      console.warn("Archive refresh failed", err);
      this.failed = true;
    } finally {
      this.loading = false;
    }
    this.paintStatus();
  }

  private marksChanged(): void {
    this.scatter.setMarks((id) => this.marks.get(id));
    this.panel.refreshMarks();
    this.tipFor = null;
    this.paintTagFilter();
    if (this.markedOnly.current || this.search.value.trim() || this.tagFilter.value) this.paintList();
  }

  /** Tags of the archive's worlds, most used first. */
  private tagUse(): [string, number][] {
    return tagCounts((this.archive?.entries ?? []).map((e) => this.marks.tags(e)));
  }

  private knownTags(): string[] {
    return this.tagUse().map(([tag]) => tag);
  }

  /** Keeps the chosen tag across refreshes, even while no world has it. */
  private paintTagFilter(): void {
    const want = this.tagFilter.dataset.want ?? "";
    const use = this.tagUse();
    if (want && want !== UNTAGGED && !use.some(([tag]) => tag === want)) use.push([want, 0]);
    const options: [string, string][] = [
      ["", "All"],
      [UNTAGGED, "Untagged"],
      ...use.map(([tag, n]): [string, string] => [tag, `${tag} (${fmtInt(n)})`]),
    ];
    const key = JSON.stringify(options);
    if (this.tagFilter.dataset.key !== key) {
      this.tagFilter.dataset.key = key;
      this.tagFilter.replaceChildren(...options.map(([value, label]) => h("option", { value }, label)));
    }
    this.tagFilter.value = want;
    this.tagFilter.classList.toggle("is-set", want !== "");
  }

  // --- Selection and hover ----------------------------------------------------------------------

  private entry(id: string | null): ArchiveEntry | null {
    return (id !== null && this.archive?.entries.find((e) => e.exp_id === id)) || null;
  }

  private select(id: string | null): void {
    const entry = this.entry(id);
    if (id !== null && !entry) {
      this.actions.onError(`${id} is no longer in the archive.`);
      return;
    }
    if (entry && !isActive(entry) && !this.retired.current) this.retired.commit(true);
    this.selected = id;
    this.scatter.setSelected(id);
    this.panel.setSelected(entry);
    this.panel.show(entry ? "inspector" : "leaderboard");
  }

  private hover(entry: ArchiveEntry | null, x: number, y: number): void {
    const tip = this.tooltip;
    tip.hidden = entry === null;
    if (!entry) return;
    if (entry !== this.tipFor) {
      this.tipFor = entry;
      const mark = this.marks.get(entry.exp_id);
      tip.replaceChildren(...tipContent(entry, mark.star, mark.note.trim(), this.marks.tags(entry)));
    }
    // Beside the cursor, flipped at the right edge and clamped to the window.
    const { offsetWidth: w, offsetHeight: hgt } = tip;
    const left = x + 18 + w + EDGE > window.innerWidth ? x - 18 - w : x + 18;
    tip.style.left = `${clamp(left, EDGE, Math.max(EDGE, window.innerWidth - w - EDGE))}px`;
    tip.style.top = `${clamp(y - 30, EDGE, Math.max(EDGE, window.innerHeight - hgt - EDGE))}px`;
  }

  // --- Painting ---------------------------------------------------------------------------------

  private layout(): void {
    if (!this.visible) return;
    const { innerWidth: w, innerHeight: hgt } = window;
    const sheet = w < SHEET_BREAKPOINT;
    const right = sheet ? 0 : PANEL_WIDTH;
    const bottom = sheet ? Math.round(hgt * SHEET_HEIGHT) : 0;
    this.scatter.layout(w, hgt, {
      top: this.toolbar.getBoundingClientRect().bottom,
      right,
      bottom,
      left: 0,
    });
  }

  /** Everything that depends on the archive or the colour metric. */
  private repaint(): void {
    const entries = this.archive?.entries ?? [];
    this.scale = new ColorScale(METRICS[usableMetric(this.colorBy.current, entries)], entries);
    const { metric, empty, lo, hi, gradient } = this.scale;
    const lead = leadMetric(entries).label;
    setText(this.legend.note, `Larger: more organisms, better ${lead} score. Glow: best ${lead} scores.`);
    setText(this.legend.title, metric.label);
    this.legend.bar.style.background = gradient;
    setText(this.legend.lo, empty ? "–" : metric.format(lo));
    setText(this.legend.hi, empty ? "–" : metric.format(hi));

    this.tipFor = null;
    this.scatter.setData(entries, this.scale, axesFor(this.xBy.current, this.yBy.current, entries));
    this.paintList();
    const selected = this.entry(this.selected);
    if (this.selected !== null && !selected) this.select(null);
    else this.panel.setSelected(selected);
    this.paintStatus();
  }

  private paintList(): void {
    const all = this.archive?.entries ?? [];
    const query = this.search.value.trim().toLowerCase();
    const markedOnly = this.markedOnly.current;
    const tag = this.tagFilter.value;
    const matches = (e: ArchiveEntry) => {
      const mark = this.marks.get(e.exp_id);
      if (markedOnly && !mark.star && !hasNote(mark)) return false;
      const tags = this.marks.tags(e);
      if (tag === UNTAGGED ? tags.length > 0 : tag !== "" && !tags.includes(tag)) return false;
      return (
        e.exp_id.toLowerCase().includes(query) ||
        (e.preset_name ?? "").toLowerCase().includes(query) ||
        tags.some((t) => t.toLowerCase().includes(query)) ||
        mark.note.toLowerCase().includes(query)
      );
    };
    this.scatter.setFilter(matches);
    const shown = all.filter((e) => matches(e) && (this.retired.current || isActive(e)));
    const note =
      shown.length || !all.length
        ? ""
        : query
          ? `Nothing matches “${this.search.value.trim()}”.`
          : tag
            ? tag === UNTAGGED
              ? "Every shown world has a tag."
              : `No shown world is tagged “${tag}”.`
            : markedOnly
            ? "No favourites or notes yet. Select a world and mark it in the Inspector."
            : "Every entry is retired.";
    this.panel.setEntries(shown, this.scale, note);
  }

  private paintStatus(): void {
    const { archive, failed } = this;
    const entries = archive?.entries ?? [];
    const parts: string[] = [];
    if (archive) {
      const active = entries.filter(isActive).length;
      parts.push(
        `${fmtInt(archive.total_evaluated)} worlds evaluated`,
        `${fmtInt(active)} active`,
        `${fmtInt(entries.length - active)} retired`,
      );
      if (archive.total_early_stopped) parts.push(`${fmtInt(archive.total_early_stopped)} stopped early`);
      if (archive.updated_unix_ms > 0) parts.push(`updated ${fmtTime(archive.updated_unix_ms)}`);
    } else if (!failed) parts.push("Loading the archive…");
    if (failed) parts.push("The archive is not loading right now.");
    setText(this.status, parts.join(" · "));
    this.status.classList.toggle("is-failed", failed);

    this.empty.hidden = !archive || entries.length > 0;
  }
}

/** Tag filter value for worlds without tags; tags cannot contain commas, so no tag is called this. */
const UNTAGGED = ",untagged";

function tipContent(e: ArchiveEntry, star: boolean, note: string, tags: readonly string[]): HTMLElement[] {
  const row = (label: string, value: string, note = "") => [
    h("dt", {}, label),
    h("dd", {}, value, note && h("span", {}, note)),
  ];
  const verdict = parseVlmVerdict(e.vlm_caption);
  return [
    h(
      "header",
      {},
      h("strong", {}, e.exp_id),
      star ? h("span", { class: "mark-icon mark-icon-star", title: "Favourite" }, "★") : null,
      statusTag(e),
      h("span", {}, `gen ${e.generation}`),
    ),
    ...(tags.length ? [h("div", { class: "leader-tags" }, ...tagPills(tags))] : []),
    ...(note ? [h("p", { class: "tip-note" }, note)] : []),
    h(
      "div",
      { class: "shots" },
      picture(e.thumb_url, "", "", "No world image"),
      ...(e.best_crop_url ? [picture(e.best_crop_url, "", "", "")] : []),
    ),
    ...(verdict
      ? [
          h(
            "div",
            { class: "tip-verdict" },
            h("span", { class: "vlm-pills" }, ...vlmPills(verdict)),
            verdict.text && h("p", {}, verdict.text),
          ),
        ]
      : []),
    h(
      "dl",
      {},
      ...(e.lifeform_score !== undefined ? row("Lifeform", fmtFixed(e.lifeform_score, 2)) : []),
      ...row(
        "Butterfly",
        fmtSigned(e.butterfly_score, 2),
        e.target_cal !== undefined
          ? `cal ${fmtSigned(e.target_cal, 2)} · S ${fmtFixed(e.symmetry_score, 2)}`
          : `z ${fmtSigned(e.target_z, 2)} · S ${fmtFixed(e.symmetry_score, 2)}`,
      ),
      ...row(
        "OE",
        fmtFixed(e.oe_score, 2),
        `trend ${fmtSigned(e.oe_trend, 2)} · lag ${fmtFixed(e.oe_lag, 2)} · pop ${fmtFixed(e.oe_pop, 2)}`,
      ),
      ...row("Population", fmtCompact(e.live_count)),
      ...row("Field Gini", fmtFixed(e.field_gini, 2)),
      ...row("ROIs", fmtInt(e.roi_count)),
    ),
  ];
}
