import { cancelVideo, deleteVideo, fetchVideos, startVideo, videoUrl } from "./api";
import { Segmented, Slider, Toggle } from "./controls";
import type { Telemetry, VideoEntry, VideoJob, VideoQuality, VideoRequest, VideoStatus } from "./protocol";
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
  ["start", "Start of run"],
] as const;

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
  private start: "now" | "start" = "now";
  private follow = false;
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
    this.order = [
      new Segmented("From", STARTS, this.start, (start) => {
        this.start = start;
        this.paintSummary();
      }).el,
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
      new Toggle("Follow organism", false, (on) => (this.follow = on)).el,
      this.summary,
      this.button,
    ];
    this.button.addEventListener("click", () => void this.render());
    document.addEventListener("visibilitychange", () => {
      if (!document.hidden) void this.poll();
    });
    this.paintSummary();
    void this.poll();
  }

  setTelemetry(t: Telemetry): void {
    this.telemetry = t;
    this.paintSummary();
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
    if (this.start === "now") {
      const from = t ? `Ticks ${fmtInt(t.tick)} to ${fmtInt(t.tick + ticks)}` : `${fmtInt(ticks)} ticks`;
      setText(this.summary, `${from}${speed}. Uses the current view and look.`);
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
      from_start: this.start === "start",
      width: (height * 16) / 9,
      height,
      fps,
      seconds,
      ticks_per_frame: ticksPerFrame,
      quality,
      follow: this.follow,
    };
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
      this.list.replaceChildren(
        ...next.jobs.map((j) => this.jobRow(j)),
        ...next.videos.map((v) => this.videoRow(v)),
      );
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

  private videoRow(video: VideoEntry): HTMLElement {
    const url = videoUrl(video.name);
    const remove = h("button", { type: "button" }, "Delete");
    remove.addEventListener("click", () => {
      if (window.confirm(`Delete ${video.name}?`)) void this.act(() => deleteVideo(video.name));
    });
    const { info } = video;
    const facts = [
      info && `${info.width}×${info.height}`,
      info && `${info.fps} fps`,
      info && `${info.seconds} s`,
      `${fmtCompact(video.bytes / 1e6)} MB`,
      info && `ticks ${fmtInt(info.start_tick)} to ${fmtInt(info.end_tick)}`,
      new Date(video.created_unix_ms).toLocaleString(),
    ];
    return h(
      "div",
      { class: "video" },
      h("strong", { title: video.name }, info ? `${info.preset_name} · seed ${info.seed}` : video.name),
      h("p", { class: "note" }, facts.filter(Boolean).join(" · ")),
      h(
        "div",
        { class: "row" },
        h("a", { class: "button", href: url, download: video.name }, "Download"),
        h("a", { class: "button", href: url, target: "_blank", rel: "noopener" }, "Play"),
        remove,
      ),
    );
  }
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
