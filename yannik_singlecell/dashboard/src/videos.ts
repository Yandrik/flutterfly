import { cancelVideo, deleteVideo, fetchVideos, startVideo, videoUrl } from "./api";
import { Segmented, Slider, Toggle } from "./controls";
import type {
  ExperimentTelemetry,
  Telemetry,
  VideoEntry,
  VideoJob,
  VideoOverlays,
  VideoQuality,
  VideoRequest,
  VideoStart,
  VideoStatus,
  VideoWorld,
  World,
} from "./protocol";
import { fmtCompact, fmtInt, h, loadPref, savePref, setText } from "./util";

const HEIGHTS = [
  [1080, "1080p"],
  [1440, "1440p"],
  [2160, "4K"],
] as const;
const FRAME_RATES = [
  [30, "30"],
  [60, "60"],
] as const;
const QUALITIES = [
  ["compact", "Compact"],
  ["high", "High"],
  ["master", "Master"],
] as const satisfies readonly (readonly [VideoQuality, string])[];
const STARTS = [
  ["now", "Now"],
  ["run_start", "Start of run"],
  ["fork_point", "Fork point"],
] as const satisfies readonly (readonly [VideoStart, string])[];
const WORLDS = [
  ["side_by_side", "Side by side"],
  ["main", "Original"],
  ["fork", "Altered"],
  ["separate", "Two files"],
] as const satisfies readonly (readonly [VideoWorld, string])[];
const FOLLOW_WORLDS = [
  ["main", "Original"],
  ["fork", "Altered"],
] as const satisfies readonly (readonly [World, string])[];
const OVERLAY_LABELS = [
  ["labels", "World labels"],
  ["tick", "Tick counter"],
  ["population", "Populations"],
  ["graph", "Population graph"],
  ["highlight", "Mark the change"],
  ["caption", "Caption"],
] as const satisfies readonly (readonly [keyof VideoOverlays, string])[];

/** The server's defaults: a comparison is labelled, single worlds stay clean. */
function defaultOverlays(world: VideoWorld, start: VideoStart): VideoOverlays {
  const comparison = world === "side_by_side";
  const fromFork = comparison && start === "fork_point";
  return { labels: comparison, tick: comparison, population: comparison, graph: false, highlight: fromFork, caption: fromFork };
}

const BUSY_POLL_MS = 1000;
const IDLE_POLL_MS = 10_000;

interface VideoPrefs {
  height: (typeof HEIGHTS)[number][0];
  fps: (typeof FRAME_RATES)[number][0];
  quality: VideoQuality;
  seconds: number;
  ticksPerFrame: number;
}
const DEFAULTS: VideoPrefs = { height: 1080, fps: 60, quality: "high", seconds: 20, ticksPerFrame: 1 };

export interface VideoHandlers {
  onError(message: string): void;
  onInfo(message: string): void;
}

/** Drawer section that orders offline video renders and lists the finished ones. */
export class VideoPanel {
  readonly order: HTMLElement[];
  readonly list = h("div", { class: "videos" });
  private readonly prefs: VideoPrefs;
  private start: VideoStart = "now";
  private follow = false;
  private world: VideoWorld = "side_by_side";
  private followWorld: World = "main";
  private overlays: VideoOverlays = defaultOverlays("side_by_side", "now");
  private experiment: ExperimentTelemetry | null = null;
  private readonly startControl: Segmented<VideoStart>;
  private readonly forkPointButton: HTMLButtonElement | undefined;
  private readonly worldControl: Segmented<VideoWorld>;
  private readonly overlayToggles = new Map<keyof VideoOverlays, Toggle>();
  private readonly followWorldControl: Segmented<World>;
  /** Choices that only exist while an experiment runs. */
  private readonly experimentGroup = h("div", { class: "subgroup", hidden: true });
  private telemetry: Telemetry | null = null;
  private status: VideoStatus = { jobs: [], videos: [] };
  private painted = "";
  private timer: number | undefined;
  private readonly summary = h("p", { class: "note" });
  private readonly button = h("button", { type: "button", class: "primary" }, "Render Video");

  constructor(private readonly handlers: VideoHandlers) {
    const saved = { ...DEFAULTS, ...loadPref<Partial<VideoPrefs>>("video", {}) };
    this.prefs = {
      height: HEIGHTS.some(([v]) => v === saved.height) ? saved.height : DEFAULTS.height,
      fps: FRAME_RATES.some(([v]) => v === saved.fps) ? saved.fps : DEFAULTS.fps,
      quality: QUALITIES.some(([v]) => v === saved.quality) ? saved.quality : DEFAULTS.quality,
      seconds: Number(saved.seconds) || DEFAULTS.seconds,
      ticksPerFrame: Number(saved.ticksPerFrame) || DEFAULTS.ticksPerFrame,
    };
    this.startControl = new Segmented("From", STARTS, this.start, (start) => {
      this.start = start;
      this.resetOverlays();
      this.paintSummary();
    });
    this.forkPointButton = [...this.startControl.el.querySelectorAll("button")][2];
    this.worldControl = new Segmented("World", WORLDS, this.world, (world) => {
      this.world = world;
      this.resetOverlays();
      this.paintSummary();
    });
    this.followWorldControl = new Segmented("Follow in", FOLLOW_WORLDS, this.followWorld, (w) => {
      this.followWorld = w;
    });
    const overlayEls = OVERLAY_LABELS.map(([key, label]) => {
      const toggle = new Toggle(label, this.overlays[key], (on) => {
        this.overlays = { ...this.overlays, [key]: on };
      });
      this.overlayToggles.set(key, toggle);
      return toggle.el;
    });
    this.experimentGroup.append(this.worldControl.el, ...overlayEls, this.followWorldControl.el);
    this.order = [
      this.startControl.el,
      new Segmented("Video size (16:9)", HEIGHTS, this.prefs.height, (height) => this.update({ height })).el,
      new Segmented("Video FPS", FRAME_RATES, this.prefs.fps, (fps) => this.update({ fps })).el,
      new Segmented("Video quality", QUALITIES, this.prefs.quality, (quality) => this.update({ quality })).el,
      new Slider({
        label: "Length",
        min: 5,
        max: 180,
        step: 5,
        value: this.prefs.seconds,
        format: (v) => `${v} s`,
        onInput: (seconds) => this.update({ seconds }),
      }).el,
      new Slider({
        label: "Ticks per frame",
        min: 0,
        max: 6,
        step: 1,
        value: this.prefs.ticksPerFrame,
        format: String,
        toPosition: Math.log2,
        fromPosition: (p) => 2 ** p,
        onInput: (ticksPerFrame) => this.update({ ticksPerFrame }),
      }).el,
      new Toggle("Follow organism", false, (on) => {
        this.follow = on;
        this.paintExperiment();
      }).el,
      this.experimentGroup,
      this.summary,
      this.button,
    ];
    this.button.addEventListener("click", () => void this.render());
    document.addEventListener("visibilitychange", () => {
      if (!document.hidden) void this.poll();
    });
    this.paintExperiment();
    this.paintSummary();
    void this.poll();
  }

  setTelemetry(t: Telemetry): void {
    this.telemetry = t;
    const experiment = t.experiment ?? null;
    if ((experiment === null) !== (this.experiment === null)) {
      this.experiment = experiment;
      this.paintExperiment();
    }
    this.experiment = experiment;
    this.paintSummary();
  }

  /** "Export video" on the experiment bar: both worlds from the fork, side by side. */
  openForExperiment(): void {
    if (!this.experiment) return;
    this.startControl.commit("fork_point");
    this.worldControl.commit("side_by_side");
  }

  /** Choosing another world or start brings back the defaults for it. */
  private resetOverlays(): void {
    this.overlays = defaultOverlays(this.world, this.start);
    for (const [key, toggle] of this.overlayToggles) {
      toggle.release();
      toggle.sync(this.overlays[key]);
    }
  }

  private paintExperiment(): void {
    const on = this.experiment !== null;
    this.experimentGroup.hidden = !on;
    this.followWorldControl.el.hidden = !this.follow;
    if (this.forkPointButton) {
      this.forkPointButton.disabled = !on;
      this.forkPointButton.title = on ? "" : "Only while an experiment runs";
    }
    if (!on && this.start === "fork_point") {
      this.startControl.release();
      this.startControl.sync("now");
      this.start = "now";
    }
  }

  private update(patch: Partial<VideoPrefs>): void {
    Object.assign(this.prefs, patch);
    savePref("video", this.prefs);
    this.paintSummary();
  }

  private paintSummary(): void {
    const { fps, seconds, ticksPerFrame } = this.prefs;
    const ticks = (fps * seconds - 1) * ticksPerFrame;
    const t = this.telemetry;
    const rate = t ? (fps * ticksPerFrame) / t.target_steps_per_sec : 0;
    const speed = rate ? ` · ${Number(rate.toPrecision(2))}× the live speed` : "";
    const exp = this.experiment;
    const worlds = !exp
      ? ""
      : this.world === "side_by_side"
        ? " Both worlds side by side."
        : this.world === "separate"
          ? " One file per world, same camera."
          : this.world === "fork"
            ? " The altered world."
            : " The original world.";
    if (this.start === "fork_point" && exp) {
      setText(
        this.summary,
        `Ticks ${fmtInt(exp.fork_tick)} to ${fmtInt(exp.fork_tick + ticks)}, from the fork point${speed}.${worlds} Replays the change; the live run is not disturbed.`,
      );
    } else if (this.start === "now") {
      const from = t ? `Ticks ${fmtInt(t.tick)} to ${fmtInt(t.tick + ticks)}` : `${fmtInt(ticks)} ticks`;
      setText(this.summary, `${from}${speed}. Uses the current view and look.${worlds}`);
    } else {
      setText(
        this.summary,
        `The first ${fmtInt(ticks)} ticks${t ? ` (live: ${fmtInt(t.tick)})` : ""}${speed}. Uses the current view and look. Physics changes made during the run are not replayed.`,
      );
    }
  }

  private async render(): Promise<void> {
    if (!this.telemetry) return;
    const { height, fps, quality, seconds, ticksPerFrame } = this.prefs;
    const request: VideoRequest = {
      gpu_id: this.telemetry.gpu_id,
      from_start: this.start === "run_start",
      width: (height * 16) / 9,
      height,
      fps,
      seconds,
      ticks_per_frame: ticksPerFrame,
      quality,
      follow: this.follow,
      start: this.start,
    };
    if (this.experiment) {
      request.world = this.world;
      request.overlays = this.overlays;
      if (this.follow) request.follow_world = this.followWorld;
    }
    this.button.disabled = true;
    await this.act(() => startVideo(request));
    this.button.disabled = false;
  }

  private async act(request: () => Promise<VideoStatus>): Promise<void> {
    try {
      this.accept(await request());
    } catch (err) {
      this.handlers.onError(err instanceof Error ? err.message : String(err));
    }
    this.schedule();
  }

  private async poll(): Promise<void> {
    if (!document.hidden) {
      // A server that is down is already reported by the connection.
      await fetchVideos().then((status) => this.accept(status), () => undefined);
    }
    this.schedule();
  }

  private schedule(): void {
    window.clearTimeout(this.timer);
    const busy = this.status.jobs.some((j) => j.state !== "failed");
    this.timer = window.setTimeout(() => void this.poll(), busy ? BUSY_POLL_MS : IDLE_POLL_MS);
  }

  private accept(next: VideoStatus): void {
    const known = new Set(this.status.videos.map((v) => v.name));
    const wasBusy = this.status.jobs.length > 0;
    this.status = next;
    for (const v of next.videos) {
      if (wasBusy && !known.has(v.name)) this.handlers.onInfo(`Video ready: ${v.name}`);
    }
    // Rebuilding drops keyboard focus and half-made clicks, so progress is updated in place.
    const shape = JSON.stringify([next.jobs.map((j) => [j.id, j.state]), next.videos]);
    if (shape !== this.painted) {
      this.painted = shape;
      // The two files of a `separate` export share one row.
      const byName = new Map(next.videos.map((v) => [v.name, v]));
      const shown = new Set<string>();
      const rows: HTMLElement[] = [];
      for (const v of next.videos) {
        if (shown.has(v.name)) continue;
        shown.add(v.name);
        const pairName = v.info?.pair;
        const pair = pairName ? byName.get(pairName) : undefined;
        if (pair) shown.add(pair.name);
        rows.push(this.videoRow(v, pair));
      }
      this.list.replaceChildren(...next.jobs.map((j) => this.jobRow(j)), ...rows);
    }
    for (const job of next.jobs) this.paintProgress(job);
  }

  private jobRow(job: VideoJob): HTMLElement {
    const failed = job.state === "failed";
    const stop = h("button", { type: "button", disabled: job.state === "cancelling" }, failed ? "Dismiss" : "Cancel");
    stop.addEventListener("click", () => void this.act(() => cancelVideo(job.id)));
    return h(
      "div",
      { class: "video", "data-job": job.id },
      h("strong", {}, job.label),
      !failed && h("progress", { max: job.frames, value: 0, "aria-label": `Rendering ${job.label}` }),
      h("p", { class: failed ? "note video-error" : "note" }),
      h("div", { class: "row" }, stop),
    );
  }

  private paintProgress(job: VideoJob): void {
    const row = this.list.querySelector(`[data-job="${job.id}"]`);
    const note = row?.querySelector<HTMLElement>(".note");
    const bar = row?.querySelector("progress");
    if (bar) bar.value = job.frame;
    if (note) setText(note, describeJob(job));
  }

  private videoRow(video: VideoEntry, pair?: VideoEntry): HTMLElement {
    const files = pair ? [video, pair].sort((a, b) => worldRank(a) - worldRank(b)) : [video];
    const remove = h("button", { type: "button" }, pair ? "Delete both" : "Delete");
    remove.addEventListener("click", () => {
      const names = files.map((f) => f.name);
      if (!window.confirm(`Delete ${names.join(" and ")}?`)) return;
      void this.act(async () => {
        let status: VideoStatus | null = null;
        for (const name of names) status = await deleteVideo(name);
        return status!;
      });
    });
    const { info } = video;
    const forkFacts = info?.fork_tick != null ? `fork at ${fmtInt(info.fork_tick)}` : null;
    const facts = [
      info?.world && capitalize(info.world),
      forkFacts,
      info && `${info.width}×${info.height}`,
      info && `${info.fps} fps`,
      info && `${info.seconds} s`,
      `${fmtCompact(files.reduce((sum, f) => sum + f.bytes, 0) / 1e6)} MB`,
      info && `ticks ${fmtInt(info.start_tick)} to ${fmtInt(info.end_tick)}`,
      new Date(video.created_unix_ms).toLocaleString(),
    ];
    const links = files.flatMap((f) => {
      const url = videoUrl(f.name);
      const which = pair && f.info?.world ? ` ${f.info.world}` : "";
      return [
        h("a", { class: "button", href: url, download: f.name, title: f.name }, `Download${which}`),
        h("a", { class: "button", href: url, target: "_blank", rel: "noopener", title: f.name }, `Play${which}`),
      ];
    });
    const title = info?.description || (info ? `${info.preset_name} · seed ${info.seed}` : video.name);
    return h(
      "div",
      { class: "video" },
      h("strong", { title: files.map((f) => f.name).join("\n") }, title),
      h("p", { class: "note" }, facts.filter(Boolean).join(" · ")),
      h("div", { class: "row wrap" }, ...links, remove),
    );
  }
}

/** Original before altered in a pair. */
function worldRank(v: VideoEntry): number {
  return v.info?.world === "altered" ? 1 : 0;
}

function capitalize(text: string): string {
  return text.charAt(0).toUpperCase() + text.slice(1);
}

function describeJob(job: VideoJob): string {
  switch (job.state) {
    case "queued":
      return "Waiting for the video before it";
    case "cancelling":
      return "Cancelling…";
    case "failed":
      return job.error ?? "Rendering failed";
    case "rendering": {
      const percent = `${Math.floor((100 * job.frame) / job.frames)} %`;
      if (job.frame < 10) return `${percent} · preparing`;
      const left = (job.elapsed_s / job.frame) * (job.frames - job.frame);
      return `${percent} · ${left < 90 ? `${Math.ceil(left)} s` : `${Math.ceil(left / 60)} min`} left`;
    }
  }
}
