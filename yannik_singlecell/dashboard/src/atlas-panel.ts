import { mediaUrl } from "./api";
import type { LinkState } from "./connection";
import { Segmented, Toggle } from "./controls";
import { hasNote, type Marks } from "./marks";
import { TagEditor, TagInput, tagPills } from "./tags";
import { METRICS, isActive, rankValue, usableMetric, type ColorScale, type MetricKey } from "./metrics";
import type { ArchiveEntry, ArchiveRoiSummary, CheckpointInfo, GpuInfo } from "./protocol";
import { BOOST_STEP, type SweepPanel } from "./sweep-panel";
import { fmtCompact, fmtFixed, fmtInt, fmtSigned, h, loadPref, savePref, setText } from "./util";
import { openViewer } from "./viewer";
import { parseVlmVerdict, vlmPills, type VlmVerdict } from "./vlm";

type SortKey = Exclude<MetricKey, "generation"> | "created_unix_ms";
type Tab = "leaderboard" | "inspector" | "sweep";
const TABS: readonly Tab[] = ["leaderboard", "inspector", "sweep"];

export interface PanelActions {
  select(id: string): void;
  highlight(id: string | null): void;
  selectGpu(id: number): void;
  launch(entry: ArchiveEntry): void;
  loadCheckpoint(entry: ArchiveEntry, checkpointId: string, focus: boolean): void;
  /** Transplants the entry's best organism into a hero world of `millions` million cells. */
  breed(entry: ArchiveEntry, checkpointId: string, roi: ArchiveRoiSummary, millions: number): void;
}

const PHYSICS_KEYS: readonly [key: string, label: string][] = [
  ["init_mode", "Init mode"],
  ["sensor_frame", "Sensor frame"],
  ["num_oases", "Oases"],
  ["oasis_power", "Oasis power"],
  ["ambient_energy", "Ambient energy"],
  ["lenia_strength", "Lenia strength"],
  ["chirality_scale", "Chirality"],
  ["mutations_per_genome", "Mutations / genome"],
];

/** Right-hand atlas panel: the ranked list, and everything known about the selected entry. */
export class AtlasPanel {
  private readonly tabs: Record<Tab, HTMLButtonElement>;
  private readonly count = h("span", { class: "badge" }, "0");
  private readonly list = h("ol", { class: "leaders" });
  private readonly listNote = h("p", { class: "panel-note", hidden: true });
  private readonly board: HTMLElement;
  private readonly details = h("div", { class: "entry" });
  private readonly sort: Segmented<SortKey>;
  private readonly rows = new Map<string, Row>();

  private readonly gpuPills = h("div", { class: "segmented", role: "group", "aria-label": "GPU" });
  private readonly launchButton = h("button", { type: "button", class: "primary" });
  private readonly checkpointButton = h("button", { type: "button" }, "Load Checkpoint");
  private readonly midButton = h("button", { type: "button", hidden: true });
  private readonly keepButton = h("button", { type: "button" }, "Keep");
  private readonly breedButton = h("button", { type: "button", class: "accent" });
  private readonly breedScale = new Segmented<number>(
    "Hero population",
    [
      [1, "1M"],
      [2, "2M"],
      [3, "3M"],
    ],
    1,
    () => this.paintActions(),
  );
  private readonly focusBest = new Toggle("Center on best organism", loadPref("focusBest", true), (on) =>
    savePref("focusBest", on),
  );
  private readonly actionNote = h("p", { class: "panel-note" });
  private readonly pinButton = h("button", { type: "button" }, "Breed From This");
  private readonly boostDown = h("button", { type: "button", title: "Lower this world's merit in the sweep", "aria-label": "Lower boost" }, "−");
  private readonly boostUp = h("button", { type: "button", title: "Raise this world's merit in the sweep", "aria-label": "Raise boost" }, "+");
  private readonly boostValue = h("span", { class: "steer-boost" });
  private readonly banButton = h("button", { type: "button" }, "Ban");
  private banArmed: string | null = null;
  private readonly footer: HTMLElement;
  private readonly starButton = h("button", { type: "button", class: "mark-star" });
  private readonly noteInput = h("textarea", {
    rows: 3,
    placeholder: "Notes on this world…",
    spellcheck: true,
    "aria-label": "Notes on this world",
  });
  private readonly markBox = h("section", { class: "mark-box", "aria-label": "Favourite and notes" });
  /** The entry the note field currently holds. */
  private noteFor: string | null = null;
  private noteTimer: number | undefined;
  private readonly tagEditor: TagEditor;
  private readonly bulkNote = h("p", { class: "panel-note" });
  private readonly bulkLabel = h("summary", {});

  private entries: readonly ArchiveEntry[] = [];
  private selected: ArchiveEntry | null = null;
  private renderedEntry = "";
  private configOpen = false;
  private tab: Tab = "leaderboard";
  private gpus: readonly GpuInfo[] = [];
  private gpu: number | null = null;
  private link: LinkState = "idle";
  private checkpointIds: Set<string> | null = null;

  constructor(
    root: HTMLElement,
    private readonly actions: PanelActions,
    private readonly sweep: SweepPanel,
    private readonly marks: Marks,
    knownTags: () => readonly string[],
  ) {
    const tab = (name: Tab, ...label: (string | HTMLElement)[]) => {
      const button = h(
        "button",
        { type: "button", role: "tab", id: `tab-${name}`, "aria-controls": `panel-${name}` },
        ...label,
      );
      button.addEventListener("click", () => this.show(name));
      return button;
    };
    this.tabs = {
      leaderboard: tab("leaderboard", "Leaderboard", this.count),
      inspector: tab("inspector", "Inspector"),
      sweep: tab("sweep", "Sweep", sweep.badge),
    };
    const order = Object.values(this.tabs);
    const tablist = h("div", { class: "tabs", role: "tablist", "aria-label": "Atlas panel" }, ...order);
    tablist.addEventListener("keydown", (e) => {
      if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
      const step = e.key === "ArrowRight" ? 1 : TABS.length - 1;
      this.show(TABS[(TABS.indexOf(this.tab) + step) % TABS.length] ?? "leaderboard");
      this.tabs[this.tab].focus();
    });

    this.sort = new Segmented<SortKey>(
      "Sort by",
      [
        ["lifeform_score", "Lifeform"],
        ["butterfly_score", "Butterfly"],
        ["oe_score", "OE"],
        ["symmetry_score", "Symmetry"],
        ["created_unix_ms", "Newest"],
      ],
      "lifeform_score",
      () => {
        this.paintList();
        this.board.scrollTop = 0;
      },
    );
    // Tags every world the filters leave, e.g. all of one preset or all starred ones.
    const bulk = (add: boolean) =>
      new TagInput(
        add ? "Tag to add…" : "Tag to remove…",
        knownTags,
        (tag) => {
          const count = this.marks.tagAll(this.entries, tag, add);
          setText(
            this.bulkNote,
            count
              ? `${add ? "Added" : "Removed"} “${tag}” ${add ? "to" : "from"} ${fmtInt(count)} world${count === 1 ? "" : "s"}.`
              : `Every shown world ${add ? "already has" : "is without"} “${tag}”.`,
          );
        },
        add ? "Add to all" : "Remove from all",
      );
    const bulkBox = h("details", { class: "tag-bulk" }, this.bulkLabel, bulk(true).el, bulk(false).el, this.bulkNote);
    this.board = h(
      "div",
      { id: "panel-leaderboard", class: "panel-body", role: "tabpanel", "aria-labelledby": "tab-leaderboard" },
      this.sort.el,
      bulkBox,
      this.listNote,
      this.list,
    );
    this.list.addEventListener("pointerleave", () => this.actions.highlight(null));

    this.launchButton.addEventListener("click", () => {
      if (this.selected) this.actions.launch(this.selected);
    });
    this.checkpointButton.addEventListener("click", () => {
      const entry = this.selected;
      const id = entry && this.checkpointId(entry);
      if (id) this.actions.loadCheckpoint(entry, id, this.focusBest.current && entry.best_roi !== null);
    });
    this.midButton.addEventListener("click", () => {
      const entry = this.selected;
      const id = entry && this.checkpointId(entry, entry.mid_checkpoint_id ?? null);
      // The best organism was found at the end of the run, so there is nothing to center on yet.
      if (id) this.actions.loadCheckpoint(entry, id, false);
    });
    this.keepButton.addEventListener("click", () => {
      if (this.selected) this.sweep.toggleKeep(this.selected.exp_id);
    });
    this.breedButton.addEventListener("click", () => {
      const entry = this.selected;
      const id = entry && this.checkpointId(entry);
      if (id && entry.best_roi) this.actions.breed(entry, id, entry.best_roi, this.breedScale.current);
    });
    this.pinButton.addEventListener("click", () => {
      if (this.selected) this.sweep.togglePin(this.selected.exp_id);
    });
    this.boostDown.addEventListener("click", () => {
      if (this.selected) this.sweep.addBoost(this.selected.exp_id, -BOOST_STEP);
    });
    this.boostUp.addEventListener("click", () => {
      if (this.selected) this.sweep.addBoost(this.selected.exp_id, BOOST_STEP);
    });
    this.banButton.addEventListener("click", () => {
      const id = this.selected?.exp_id;
      if (!id) return;
      if (this.sweep.entry(id).banned) this.sweep.ban(id, false);
      else if (this.banArmed === id) {
        this.banArmed = null;
        this.sweep.ban(id, true);
      } else {
        // Retiring cannot be undone, so it takes a second click.
        this.banArmed = id;
        this.paintActions();
      }
    });
    this.starButton.addEventListener("click", () => {
      if (this.selected) this.marks.toggleStar(this.selected.exp_id);
    });
    this.noteInput.addEventListener("input", () => {
      window.clearTimeout(this.noteTimer);
      this.noteTimer = window.setTimeout(() => this.saveNote(), 700);
    });
    this.noteInput.addEventListener("blur", () => this.saveNote());
    this.tagEditor = new TagEditor("Tags", knownTags, (tags) => {
      if (this.selected) this.marks.setTags(this.selected, tags);
    });
    this.markBox.append(this.starButton, this.tagEditor.el, this.noteInput);

    this.footer = h(
      "footer",
      {},
      this.gpuPills,
      h("div", { class: "breed" }, this.breedButton, this.breedScale.el),
      h("div", { class: "row" }, this.launchButton, this.checkpointButton, this.midButton),
      this.focusBest.el,
      this.actionNote,
      h(
        "div",
        { class: "steer-entry", role: "group", "aria-label": "Sweep steering for this world" },
        this.pinButton,
        h("span", { class: "steer-boost-box" }, this.boostDown, this.boostValue, this.boostUp),
        this.keepButton,
        this.banButton,
      ),
    );
    root.append(
      tablist,
      this.board,
      h(
        "div",
        { id: "panel-inspector", class: "panel-body", role: "tabpanel", "aria-labelledby": "tab-inspector" },
        this.markBox,
        this.details,
      ),
      sweep.el,
      this.footer,
    );
    this.show("leaderboard");
    this.paintEntry();
    this.paintMark();
  }

  // --- State in ---------------------------------------------------------------------------------

  /** `entries` is what the filters left; `note` explains an empty list. */
  setEntries(entries: readonly ArchiveEntry[], scale: ColorScale, note: string): void {
    this.entries = entries;
    setText(this.count, fmtInt(entries.length));
    setText(this.bulkLabel, `Tag the ${fmtInt(entries.length)} shown world${entries.length === 1 ? "" : "s"}`);
    setText(this.listNote, note);
    this.listNote.hidden = note === "";
    for (const entry of entries) {
      let row = this.rows.get(entry.exp_id);
      if (!row) {
        row = new Row(entry, this.actions, this.marks);
        this.rows.set(entry.exp_id, row);
      }
      row.update(entry, scale.color(entry));
    }
    this.paintList();
  }

  /** Drops cached rows of entries that left the archive. */
  prune(known: ReadonlySet<string>): void {
    for (const id of this.rows.keys()) if (!known.has(id)) this.rows.delete(id);
  }

  /** Favourites or notes changed. */
  refreshMarks(): void {
    for (const row of this.rows.values()) row.paintMark();
    this.paintMark();
    this.tagEditor.refresh();
  }

  /** The sweep's steering changed. */
  refreshSteering(): void {
    this.paintActions();
  }

  setVisible(visible: boolean): void {
    this.sweep.setShown(this.tab === "sweep", visible);
  }

  setSelected(entry: ArchiveEntry | null): void {
    const previous = this.selected?.exp_id;
    this.selected = entry;
    if (entry?.exp_id !== previous) this.banArmed = null;
    for (const [id, row] of this.rows) row.selected = id === entry?.exp_id;
    this.paintEntry();
    this.paintMark();
    if (entry && entry.exp_id !== previous) {
      this.details.parentElement?.scrollTo(0, 0);
      this.rows.get(entry.exp_id)?.el.scrollIntoView({ block: "nearest" });
    }
  }

  setGpu(gpus: readonly GpuInfo[], gpu: number | null, link: LinkState): void {
    this.gpus = gpus;
    this.gpu = gpu;
    this.link = link;
    this.paintActions();
  }

  setCheckpoints(list: readonly CheckpointInfo[]): void {
    this.checkpointIds = new Set(list.map((c) => c.id));
    this.paintActions();
  }

  show(tab: Tab): void {
    this.tab = tab;
    for (const [name, button] of Object.entries(this.tabs)) {
      const on = name === tab;
      button.setAttribute("aria-selected", String(on));
      button.tabIndex = on ? 0 : -1;
    }
    this.board.hidden = tab !== "leaderboard";
    const inspector = this.details.parentElement;
    if (inspector) inspector.hidden = tab !== "inspector";
    this.sweep.el.hidden = tab !== "sweep";
    this.sweep.setShown(tab === "sweep");
    this.footer.hidden = tab !== "inspector" || !this.selected;
  }

  // --- Painting ---------------------------------------------------------------------------------

  private paintList(): void {
    const key = usableMetric(this.sort.current, this.entries);
    const focused = document.activeElement;
    const sorted = [...this.entries].sort((a, b) => {
      // Infinities subtract to NaN, hence no arithmetic here.
      const [x, y] = [rankValue(a[key]), rankValue(b[key])];
      return x === y ? a.exp_id.localeCompare(b.exp_id) : x < y ? 1 : -1;
    });
    const rows = sorted.flatMap((entry, i) => {
      const row = this.rows.get(entry.exp_id);
      row?.place(i + 1, key);
      return row ? [row.el] : [];
    });
    const unchanged =
      rows.length === this.list.children.length && rows.every((el, i) => this.list.children[i] === el);
    if (!unchanged) this.list.replaceChildren(...rows);
    if (focused instanceof HTMLElement && this.list.contains(focused)) focused.focus();
  }

  private paintEntry(): void {
    const entry = this.selected;
    this.show(this.tab);
    this.paintActions();
    // Auto-refresh must not reset scroll position or reload pictures of an unchanged entry.
    const key = entry ? JSON.stringify(entry) : "none";
    if (key === this.renderedEntry) return;
    this.renderedEntry = key;
    if (!entry) {
      this.details.replaceChildren(
        h("p", { class: "panel-note" }, "Select a dot in the atlas or a leaderboard row to inspect it."),
      );
      return;
    }

    const config = h(
      "details",
      { open: this.configOpen },
      h("summary", {}, "Full config (JSON)"),
      h("pre", {}, JSON.stringify(entry.config, null, 2)),
    );
    config.addEventListener("toggle", () => (this.configOpen = config.open));

    this.details.replaceChildren(
      h(
        "header",
        {},
        h("h2", {}, entry.exp_id),
        statusTag(entry),
        h("p", {}, `Generation ${entry.generation} · ${entry.preset_name} · seed ${entry.seed}`),
        this.lineage(entry),
      ),
      h(
        "div",
        { class: "shots" },
        picture(
          entry.thumb_url,
          `Whole world of ${entry.exp_id}`,
          entry.hires_url ? "World · click for full resolution" : "World",
          "No world image",
          true,
          entry.hires_url ?? null,
        ),
        picture(entry.best_crop_url, `Best organism of ${entry.exp_id}`, "Best organism", "No organism crop", true),
      ),
      ...(entry.motion_strip_url ? [strip(entry.exp_id, entry.motion_strip_url)] : []),
      ...verdictBox(parseVlmVerdict(entry.vlm_caption)),
      ...lifeformBox(entry),
      metrics("Butterfly", METRICS.butterfly_score.format(entry.butterfly_score), [
        ...(entry.target_cal !== undefined
          ? [
              ["Target calibrated", fmtSigned(entry.target_cal, 2)] as [string, string],
              ["Target margin", fmtSigned(entry.target_sim, 3)] as [string, string],
            ]
          : [["Target sim (legacy)", fmtFixed(entry.target_sim, 3)] as [string, string]]),
        ["Symmetry", fmtFixed(entry.symmetry_score, 3)],
        ...(entry.organism_score !== undefined ? [["Organism quality", fmtFixed(entry.organism_score, 2)] as [string, string]] : []),
        ["Target z (archive)", fmtSigned(entry.target_z, 2)],
      ]),
      metrics("Open-endedness", fmtFixed(entry.oe_score, 3), [
        ["Trend", fmtSigned(entry.oe_trend, 3)],
        ["Lag", fmtFixed(entry.oe_lag, 3)],
        ["Novelty (pop)", fmtFixed(entry.oe_pop, 3)],
        ["Self", fmtFixed(entry.oe_self, 3)],
      ]),
      metrics("World", `tick ${fmtInt(entry.tick)}`, [
        ["Population", `${fmtCompact(entry.live_count)} of ${fmtCompact(entry.target_pop)}`],
        ["Organisms (ROIs)", fmtInt(entry.roi_count)],
        ["Field Gini", fmtFixed(entry.field_gini, 3)],
        ["Mean speed", fmtFixed(entry.mean_speed, 3)],
        ["Grid", `${entry.grid_size}²`],
        ["GPU", entry.adapter_name || "–"],
      ]),
      ...(entry.best_roi ? [organism(entry.best_roi)] : []),
      metrics(
        "Physics",
        "",
        PHYSICS_KEYS.map(([key, label]) => [label, configText(entry.config[key])]),
      ),
      config,
    );
  }

  private lineage(entry: ArchiveEntry): HTMLElement | null {
    const id = entry.parent_exp_id;
    if (!id) return null;
    const parent = h("button", { type: "button", class: "link" }, id);
    parent.addEventListener("click", () => this.actions.select(id));
    return h("p", {}, "Child of ", parent);
  }

  private saveNote(): void {
    window.clearTimeout(this.noteTimer);
    this.noteTimer = undefined;
    if (this.noteFor !== null) this.marks.setNote(this.noteFor, this.noteInput.value);
  }

  private paintMark(): void {
    const entry = this.selected;
    this.markBox.hidden = !entry;
    if (!entry) return;
    const id = entry.exp_id;
    const mark = this.marks.get(id);
    this.starButton.setAttribute("aria-pressed", String(mark.star));
    this.starButton.classList.toggle("is-on", mark.star);
    setText(this.starButton, mark.star ? "★ Favourite" : "☆ Mark as favourite");
    this.tagEditor.set(this.marks.tags(entry));
    this.starButton.title = mark.star
      ? "Marked as a favourite or interesting. Click to unmark. (S)"
      : "Mark this world as a favourite or interesting. (S)";
    if (this.noteFor !== id) {
      // Save what was typed for the previous entry before the field moves on.
      if (this.noteTimer !== undefined) this.saveNote();
      this.noteFor = id;
      this.noteInput.value = mark.note;
    } else if (document.activeElement !== this.noteInput && this.noteTimer === undefined) {
      // Edited elsewhere, e.g. on another device.
      if (this.noteInput.value !== mark.note) this.noteInput.value = mark.note;
    }
  }

  /** The id the server lists this checkpoint under, or the archive's own when it is not listed. */
  private checkpointId(entry: ArchiveEntry, id = entry.checkpoint_id): string | null {
    if (!id || this.checkpointIds?.has(id)) return id;
    return this.checkpointIds?.has(`${id}.flf`) ? `${id}.flf` : id;
  }

  private paintActions(): void {
    const { gpu, link, selected: entry } = this;
    const key = this.gpus.map((g) => g.gpu_id).join();
    if (this.gpuPills.dataset.key !== key) {
      this.gpuPills.dataset.key = key;
      this.gpuPills.replaceChildren(
        ...this.gpus.map((g) => {
          const pill = h("button", { type: "button", "data-gpu": g.gpu_id }, `GPU ${g.gpu_id}`);
          pill.addEventListener("click", () => this.actions.selectGpu(g.gpu_id));
          return pill;
        }),
      );
    }
    this.gpuPills.hidden = this.gpus.length < 2;
    for (const pill of this.gpuPills.querySelectorAll("button")) {
      pill.setAttribute("aria-pressed", String(pill.dataset.gpu === String(gpu)));
    }

    const name = gpu === null ? "GPU" : `GPU ${gpu}`;
    setText(this.launchButton, `Launch Live on ${name}`);
    if (!entry) return;

    const steer = this.sweep.entry(entry.exp_id);
    const steerable = this.sweep.canControl;
    const hasParentConfig = Object.keys(entry.config).length > 0;
    this.pinButton.disabled = !steerable || !hasParentConfig || steer.banned;
    this.pinButton.setAttribute("aria-pressed", String(steer.pinned));
    this.pinButton.classList.toggle("accent", steer.pinned);
    setText(this.pinButton, steer.pinned ? "Breeding From This" : "Breed From This");
    this.pinButton.title = !steerable
      ? "Waiting for the server's sweep status."
      : steer.pinned
        ? "The sweep mutates only the pinned worlds. Click to release this one."
        : "Make the sweep mutate this world (and other pinned ones) instead of choosing parents itself.";
    this.boostDown.disabled = this.boostUp.disabled = !steerable || steer.banned;
    setText(this.boostValue, `Boost ${steer.boost < 0 ? "−" : "+"}${Math.abs(steer.boost).toFixed(2)}`);
    this.boostValue.classList.toggle("is-set", steer.boost !== 0);
    const armed = this.banArmed === entry.exp_id && !steer.banned;
    this.banButton.disabled = !steerable || (!steer.banned && !isActive(entry));
    this.banButton.classList.toggle("danger", armed);
    setText(this.banButton, steer.banned ? "Unban" : armed ? "Confirm Ban" : "Ban");
    this.banButton.title = steer.banned
      ? isActive(entry)
        ? "Take this world off the ban list before the sweep retires it."
        : "Take this world off the ban list. It stays retired."
      : "Retire this world: the sweep stops breeding from it and frees its niche. This cannot be undone.";
    const online = link === "open";
    const hasConfig = Object.keys(entry.config).length > 0;
    const exactSeed = Number.isSafeInteger(entry.seed);
    const checkpoint = this.checkpointId(entry);
    this.launchButton.disabled = !online || !hasConfig || !exactSeed;
    this.checkpointButton.disabled = !online || !checkpoint;
    const mid = this.checkpointId(entry, entry.mid_checkpoint_id ?? null);
    this.midButton.hidden = !mid;
    this.midButton.disabled = !online || !mid;
    setText(this.midButton, entry.mid_tick ? `Load Tick ${fmtInt(entry.mid_tick)}` : "Load Mid-Run");
    this.midButton.title = "Load the checkpoint from part-way through this run";
    const hasCheckpoint = Boolean(entry.checkpoint_id || entry.mid_checkpoint_id);
    this.keepButton.disabled = !steerable || (!steer.kept && !hasCheckpoint);
    this.keepButton.setAttribute("aria-pressed", String(steer.kept));
    this.keepButton.classList.toggle("accent", steer.kept);
    setText(this.keepButton, steer.kept ? "Kept" : "Keep");
    this.keepButton.title = !hasCheckpoint && !steer.kept
      ? "This world has no checkpoint left to keep."
      : steer.kept
        ? "The sweep never deletes this world's checkpoints. Click to let it clear them when it needs room."
        : "Never let the sweep delete this world's checkpoints to make room for better ones.";
    this.focusBest.el.hidden = !checkpoint || !entry.best_roi;

    const breedBlocker = !entry.best_roi
      ? checkpoint
        ? "No organism was tracked in this world, so there is nothing to breed."
        : "Breeding needs a tracked organism and a saved checkpoint; this world has neither."
      : !checkpoint
        ? "No checkpoint was saved for this world, so its organism cannot be extracted."
        : !online
          ? `Waiting for a connection to ${name}.`
          : "";
    setText(this.breedButton, `Breed → Hero ${this.breedScale.current}M`);
    this.breedButton.disabled = breedBlocker !== "";
    this.breedButton.title =
      breedBlocker ||
      `Transplant 4 copies of the best organism into a 1024² world of ${this.breedScale.current}M cells on ${name}`;

    const notes: string[] = [];
    if (!online) notes.push(`Waiting for a connection to ${name}.`);
    else {
      const running = this.gpus.find((g) => g.gpu_id === gpu);
      if (running) notes.push(`Replaces ${running.preset_name}, seed ${running.seed}, on ${name}.`);
      if (!hasConfig) notes.push("This entry has no config, so it cannot be replayed.");
      else if (!exactSeed) notes.push("Its seed is too large for the browser to replay exactly.");
      else if (entry.used_founder_bank) {
        notes.push("Replay starts at tick 0 with the original founder genomes.");
      } else if (
        entry.used_founder_bank == null &&
        (entry.parent_exp_id || entry.config["init_mode"] === "genome_bank")
      ) {
        notes.push("Replay starts at tick 0 without inherited genomes, so it may grow a different world.");
      } else notes.push(`Replay starts at tick 0; this capture is from tick ${fmtInt(entry.tick)}.`);
      if (!checkpoint) notes.push("No checkpoint was saved.");
      else if (this.checkpointIds && !this.checkpointIds.has(checkpoint)) {
        notes.push("Its checkpoint is not in the server's checkpoint folder.");
      }
    }
    setText(this.actionNote, notes.join(" "));
  }
}

/** One leaderboard row, kept across refreshes so pictures and focus survive. */
class Row {
  readonly el: HTMLLIElement;
  private readonly button = h("button", { type: "button" });
  private readonly rank = h("span", { class: "leader-rank" });
  private readonly swatch = h("span", { class: "swatch", "aria-hidden": "true" });
  private readonly job = h("span", { class: "leader-sub" });
  private readonly scores = h("span", { class: "leader-sub mono" });
  private readonly retired = h("span", { class: "tag" }, "Retired");
  private readonly value = h("span", { class: "leader-value" });
  private readonly verdict = h("span", { class: "vlm-pills", hidden: true });
  private readonly shots = h("span", { class: "leader-shots" });
  private readonly star = h("span", { class: "mark-icon mark-icon-star", title: "Favourite", hidden: true }, "★");
  private readonly note = h("span", { class: "mark-icon mark-icon-note", hidden: true });
  private readonly tags = h("span", { class: "leader-tags", hidden: true });
  private entry: ArchiveEntry;
  /** The entry last painted, null before the first paint. */
  private rendered: ArchiveEntry | null = null;
  private readonly id: string;

  constructor(
    entry: ArchiveEntry,
    actions: PanelActions,
    private readonly marks: Marks,
  ) {
    this.entry = entry;
    const id = (this.id = entry.exp_id);
    this.button.append(
      this.rank,
      this.shots,
      h(
        "span",
        { class: "leader-text" },
        h("span", { class: "leader-name" }, this.swatch, h("strong", {}, id), this.star, this.note, this.retired),
        this.job,
        this.scores,
        this.tags,
        this.verdict,
      ),
      this.value,
    );
    this.button.addEventListener("click", () => actions.select(id));
    this.button.addEventListener("pointerenter", () => actions.highlight(id));
    this.button.addEventListener("focus", () => actions.highlight(id));
    this.button.addEventListener("blur", () => actions.highlight(null));
    this.el = h("li", {}, this.button);
    this.paintMark();
  }

  paintMark(): void {
    const mark = this.marks.get(this.id);
    this.star.hidden = !mark.star;
    this.note.hidden = !hasNote(mark);
    this.note.title = mark.note.trim();
    const tags = this.marks.tags(this.entry);
    const key = tags.join("\n");
    if (this.tags.dataset.key !== key) {
      this.tags.dataset.key = key;
      this.tags.replaceChildren(...tagPills(tags));
    }
    this.tags.hidden = tags.length === 0;
  }

  set selected(on: boolean) {
    if (on) this.button.setAttribute("aria-current", "true");
    else this.button.removeAttribute("aria-current");
  }

  update(entry: ArchiveEntry, color: string): void {
    const old = this.rendered;
    this.entry = this.rendered = entry;
    this.paintMark();
    if (!old || old.thumb_url !== entry.thumb_url || old.best_crop_url !== entry.best_crop_url) {
      this.shots.replaceChildren(
        ...[entry.thumb_url, entry.best_crop_url].flatMap((url) => (url ? [picture(url, "", "", "")] : [])),
      );
    }
    if (!old || old.vlm_caption !== entry.vlm_caption) {
      const verdict = parseVlmVerdict(entry.vlm_caption);
      this.verdict.hidden = verdict === null;
      this.verdict.replaceChildren(...(verdict ? vlmPills(verdict) : []));
    }
    this.swatch.style.background = color;
    this.retired.hidden = isActive(entry);
    this.el.classList.toggle("is-retired", !isActive(entry));
    setText(this.job, `gen ${entry.generation} · ${entry.preset_name}`);
    const life = entry.lifeform_score !== undefined ? `L ${fmtFixed(entry.lifeform_score, 2)} ` : "";
    setText(
      this.scores,
      entry.target_cal !== undefined
        ? `${life}cal ${fmtSigned(entry.target_cal, 2)} S ${fmtFixed(entry.symmetry_score, 2)} OE ${fmtFixed(entry.oe_score, 2)}`
        : `${life}z ${fmtSigned(entry.target_z, 1)} S ${fmtFixed(entry.symmetry_score, 2)} OE ${fmtFixed(entry.oe_score, 2)}`,
    );
  }

  place(rank: number, sort: SortKey): void {
    setText(this.rank, String(rank));
    setText(
      this.value,
      sort === "created_unix_ms" ? fmtTime(this.entry.created_unix_ms) : METRICS[sort].format(this.entry[sort] ?? NaN),
    );
  }
}

/** An archive image with its caption; missing or broken files become a quiet placeholder. */
export function picture(
  url: string | null,
  alt: string,
  caption: string,
  placeholder: string,
  link = false,
  /** A larger version of the same picture, which the viewer opens instead. */
  full: string | null = null,
): HTMLElement {
  const frame = h("span", { class: "shot" });
  const missing = () => frame.replaceChildren(h("span", { class: "shot-empty" }, placeholder));
  if (url) {
    const img = h("img", { src: mediaUrl(url), alt, decoding: "async", draggable: false });
    img.addEventListener("error", missing);
    frame.append(link ? viewerLink(mediaUrl(full ?? url), img) : img);
  } else missing();
  return caption ? h("figure", {}, frame, h("figcaption", {}, caption)) : frame;
}

/** A plain click opens the viewer; a modified or middle click still opens the file in a tab. */
function viewerLink(href: string, img: HTMLImageElement): HTMLElement {
  const link = h("a", { class: "shot-link", href, title: "View larger" }, img);
  link.addEventListener("click", (e) => {
    if (e.ctrlKey || e.metaKey || e.shiftKey || e.altKey) return;
    e.preventDefault();
    openViewer(link, link.closest(".entry") ?? document);
  });
  return link;
}

const strip = (id: string, url: string): HTMLElement =>
  h(
    "div",
    { class: "strip" },
    picture(url, `Motion strip of ${id}`, "Tracked motion, 4 frames", "Motion strip unavailable", true),
  );

/** The evaluator does not write every field yet, so only known values are listed. */
const organism = (roi: ArchiveRoiSummary): HTMLElement => {
  const rows: [string, string][] = [
    ["Position", `${fmtFixed(roi.cx, 0)}, ${fmtFixed(roi.cy, 0)}`],
    ["Speed", fmtFixed(roi.speed, 3)],
    ["Persistence", fmtFixed(roi.persistence, 0)],
    ["Lineage purity", fmtFixed(roi.lineage_purity, 2)],
    ...(roi.crop_isolation !== undefined ? [["Crop isolation", fmtFixed(roi.crop_isolation, 2)] as [string, string]] : []),
    ...(roi.void_empty_fraction !== undefined ? [["Empty void ring", fmtFixed(roi.void_empty_fraction, 2)] as [string, string]] : []),
    ["Color regions", fmtInt(roi.color_regions)],
    ["Symmetry", fmtFixed(roi.symmetry_score, 3)],
  ];
  const known = rows.filter(([, value]) => value !== "–");
  return metrics("Best organism", `radius ${fmtFixed(roi.radius, 1)}`, known);
};

/** Empty when the judge has not seen this entry. */
const verdictBox = (verdict: VlmVerdict | null): HTMLElement[] =>
  verdict
    ? [
        h(
          "section",
          { class: "verdict", "aria-label": "VLM judge verdict" },
          h("h3", {}, "VLM judge verdict", h("span", { class: "vlm-pills" }, ...vlmPills(verdict))),
          verdict.text
            ? h("blockquote", { title: "Captioned blind: the judge was not told what to look for" }, verdict.text)
            : h("p", { class: "panel-note" }, "The judge gave no caption."),
        ),
      ]
    : [];

export const statusTag = (entry: ArchiveEntry): HTMLElement =>
  h("span", { class: `tag ${isActive(entry) ? "tag-active" : ""}` }, isActive(entry) ? "Active" : "Retired");

/** Parts of the lifeform score, as `LifeformBreakdown.to_json` in the evaluator's `lifeform.py` writes them. */
const LIFEFORM_PARTS: [string, string][] = [
  ["persistence_score", "Persistence"],
  ["body_consistency", "Keeps its body"],
  ["distinctness_score", "Stands out"],
  ["multi_organ_score", "Organs"],
  ["replication_score", "Replication"],
  ["agency_dynamics_score", "Movement"],
  ["morphology_score", "Shape"],
];

function lifeformBox(entry: ArchiveEntry): HTMLElement[] {
  if (entry.lifeform_score === undefined) return [];
  const parts = entry.lifeform_breakdown ?? {};
  const rows: [string, string][] = [];
  for (const [key, label] of LIFEFORM_PARTS) {
    const value = parts[key];
    if (typeof value === "number") rows.push([label, fmtFixed(value, 2)]);
  }
  if (typeof parts.fission_count === "number") rows.push(["Divisions seen", fmtInt(parts.fission_count)]);
  if (entry.dna_merge_op) {
    const how = { hungarian_crossover: "crossover", symbiotic_merge: "co-seeded", inherit: "inherited" }[entry.dna_merge_op];
    rows.push(["DNA", `${how ?? entry.dna_merge_op} from ${(entry.dna_parents ?? []).join(", ") || "–"}`]);
  }
  return [metrics("Lifeform", METRICS.lifeform_score.format(entry.lifeform_score), rows)];
}

function metrics(title: string, headline: string, rows: [string, string][]): HTMLElement {
  return h(
    "section",
    { class: "metrics" },
    h("h3", {}, title, h("span", {}, headline)),
    h("dl", {}, ...rows.map(([k, v]) => h("div", {}, h("dt", {}, k), h("dd", { title: v }, v)))),
  );
}

function configText(value: unknown): string {
  if (value === undefined || value === null) return "–";
  if (typeof value === "number") return String(Number(value.toPrecision(4)));
  return typeof value === "string" ? value.replaceAll("_", " ") : JSON.stringify(value);
}

const timeOfDay = new Intl.DateTimeFormat(undefined, { hour: "2-digit", minute: "2-digit" });
const dayAndTime = new Intl.DateTimeFormat(undefined, {
  month: "short",
  day: "numeric",
  hour: "2-digit",
  minute: "2-digit",
});

export function fmtTime(ms: number): string {
  if (!(ms > 0)) return "–";
  const date = new Date(ms);
  return (date.toDateString() === new Date().toDateString() ? timeOfDay : dayAndTime).format(date);
}
