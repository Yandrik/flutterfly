/**
 * Runs trials in the background: one world without a canvas, started again for every trial on
 * the same GPU device, measured over the second half of its run and pictured at the end.
 */
import { TRIAL_SAMPLE, TRIAL_THRESHOLD, analyse, type GenomeSample } from "./genomes";
import { simConfig, type SimConfig } from "./space";
import { newEntry, saveEntry, type LocalEntry, type TrialResult } from "./store";
import { createWorld, type AdapterInfo, type TickStats, type World } from "./world";

/** Ticks queued before waiting for the GPU: large enough to keep it busy, small enough to stop soon. */
const CHUNK = 250;
/** Measurements over the second half of a run. */
const SAMPLES = 24;
const PICTURE_PX = 256;

export interface Trial {
  config: SimConfig;
  generation: number;
  parent: string | null;
}

export interface TrialJob {
  /** Trials to run; `next` is asked for each one as it starts, so it can use earlier results. */
  count: number;
  ticks: number;
  /** The look of the pictures. */
  look: Record<string, unknown>;
  next(index: number): Trial;
}

export interface RunnerEvents {
  /** A trial finished and was stored. */
  onEntry(entry: LocalEntry): void;
  onProgress(text: string, share: number): void;
  onDone(summary: string): void;
  onError(message: string): void;
}

export class Runner {
  private world: World | null = null;
  private adapter = "";
  private stopping = false;
  private busy = false;

  constructor(
    private readonly events: RunnerEvents,
    /** Number of the next stored entry. */
    private readonly nextIndex: () => number,
  ) {}

  get running(): boolean {
    return this.busy;
  }

  /** Stops after the trial that is running, which is then discarded. */
  stop(): void {
    this.stopping = true;
  }

  async run(job: TrialJob): Promise<void> {
    if (this.busy) return;
    this.busy = true;
    this.stopping = false;
    let finished = 0;
    let extinct = 0;
    const started = performance.now();
    try {
      for (let i = 0; i < job.count && !this.stopping; i++) {
        const trial = job.next(i);
        const share = (t: number) => (i + t / job.ticks) / job.count;
        this.events.onProgress(`Trial ${i + 1} of ${job.count}: starting`, share(0));
        const result = await this.trial(trial.config, job.ticks, (tick, rate) =>
          this.events.onProgress(
            `Trial ${i + 1} of ${job.count}: tick ${tick.toLocaleString("en")} of ${job.ticks.toLocaleString("en")} · ${Math.round(rate).toLocaleString("en")} ticks/s`,
            share(tick),
          ),
        );
        if (!result) break;
        const w = this.world!;
        w.set_render(JSON.stringify(job.look));
        const picture = result.extinct ? null : await pictureOf(w);
        const entry = await saveEntry(
          newEntry(this.nextIndex(), trial.config, result, trial.generation, trial.parent, this.adapter),
          picture,
        );
        finished++;
        if (result.extinct) extinct++;
        this.events.onEntry(entry);
      }
      const minutes = (performance.now() - started) / 60_000;
      this.events.onDone(
        `${this.stopping ? "Stopped after" : "Finished"} ${finished} trial${finished === 1 ? "" : "s"}` +
          (extinct ? `, ${extinct} died out` : "") +
          ` in ${minutes < 1 ? `${Math.round(minutes * 60)} s` : `${minutes.toFixed(1)} min`}.`,
      );
    } catch (err) {
      // A panic leaves the WebAssembly world unusable; the next run starts a new one.
      this.world = null;
      this.events.onError(err instanceof Error ? err.message : String(err));
    } finally {
      this.busy = false;
    }
  }

  private async trial(config: SimConfig, ticks: number, progress: (tick: number, rate: number) => void): Promise<TrialResult | null> {
    const json = simConfig(config);
    if (!this.world) {
      this.world = await createWorld(null, json);
      const info = JSON.parse(this.world.adapter()) as AdapterInfo & { name?: string };
      this.adapter = info.name || info.backend;
    } else this.world.reset(JSON.stringify(json));
    const w = this.world;
    const start = performance.now();
    const half = Math.floor(ticks / 2);
    const every = Math.max(1, Math.floor((ticks - half) / SAMPLES));
    const samples: TickStats[] = [];
    let tick = 0;
    let lastReport = 0;
    while (tick < ticks) {
      if (this.stopping) return null;
      // Up to the next sample in the second half, or the next chunk in the first.
      const goal = tick < half ? Math.min(half, tick + CHUNK) : Math.min(ticks, tick + every);
      w.step(goal - tick);
      tick = goal;
      if (tick >= half) {
        const stats = JSON.parse((await w.stats()) as string) as TickStats;
        samples.push(stats);
        if (stats.live_count === 0) break;
      } else await w.idle();
      const now = performance.now();
      if (now - lastReport > 200) {
        lastReport = now;
        progress(tick, tick / ((now - start) / 1000));
      }
    }
    const last = samples.at(-1);
    const extinct = !last || last.live_count === 0;
    const mean = (f: (s: TickStats) => number) => samples.reduce((sum, s) => sum + f(s), 0) / Math.max(1, samples.length);
    // Genomes at the end of the run; the seed is the world's, so a replay samples the same cells.
    let genomes: { genome_diversity?: number; strains?: number } = {};
    if (!extinct) {
      const sample = (await w.genomes(TRIAL_SAMPLE, Number(json.seed ?? 0) >>> 0)) as GenomeSample;
      const d = analyse(sample, TRIAL_THRESHOLD);
      if (d.n > 1) genomes = { genome_diversity: d.meanDistance, strains: Math.min(d.effective, d.n) };
    }
    return {
      ...genomes,
      live_count: Math.round(mean((s) => s.live_count)),
      mean_speed: mean((s) => s.mean_speed),
      turnover: mean((s) => (s.births + s.deaths) / Math.max(1, s.live_count)),
      mean_energy: mean((s) => s.mean_energy),
      tick,
      extinct,
      elapsed_ms: performance.now() - start,
    };
  }
}

/** The whole world, as a square picture. */
async function pictureOf(w: World): Promise<Blob> {
  const rgba = (await w.snapshot(PICTURE_PX, PICTURE_PX)) as Uint8Array;
  const canvas = new OffscreenCanvas(PICTURE_PX, PICTURE_PX);
  const ctx = canvas.getContext("2d");
  if (!ctx) throw new Error("No 2D canvas for the picture");
  ctx.putImageData(new ImageData(new Uint8ClampedArray(rgba), PICTURE_PX, PICTURE_PX), 0, 0);
  return canvas.convertToBlob({ type: "image/webp", quality: 0.85 });
}
