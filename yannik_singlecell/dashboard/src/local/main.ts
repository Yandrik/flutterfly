import "../style.css";
import "./local.css";
import { MAX_ZOOM, MIN_ZOOM, wrap } from "../camera";
import { Segmented, Select, Slider, Toggle } from "../controls";
import { Pointers } from "../gesture";
import { clamp, fmtCompact, fmtFixed, fmtInt, h, loadPref, savePref, setText } from "../util";
import { AtlasView, scaleOf } from "./atlas-view";
import { GenomeView } from "./genome-view";
import { presetTrial, simConfig, type TrialScale } from "./space";
import type { LocalEntry } from "./store";
import {
  PRESETS,
  configFor,
  presetConfig,
  createWorld,
  hasWebGpu,
  loadSimulation,
  onDeviceLost,
  type AdapterInfo,
  type PresetName,
  type TickStats,
  type World,
  type WorldScale,
} from "./world";

/** Ticks queued per frame at most, so a frame never waits long behind the simulation. */
const MAX_STEPS_PER_FRAME = 256;
/** Two batches in flight keep the GPU busy while the CPU waits for the older one. */
const MAX_IN_FLIGHT = 2;
const STATS_INTERVAL_MS = 250;
const BENCH_STEPS = 512;

type Look = "stained_glass" | "voronoi_dome" | "brightfield" | "adhesion";
type View = "microscope" | "atlas";

const root = document.getElementById("local") as HTMLElement;
const canvas = h("canvas", { class: "local-view", "aria-label": "The simulated world" });
const notice = h("div", { class: "local-notice", hidden: true });
const hud = {
  tick: h("dd"),
  live: h("dd"),
  turnover: h("dd"),
  speed: h("dd"),
  rate: h("dd"),
  fps: h("dd"),
};
const adapterLine = h("p", { class: "local-adapter" });

let world: World | null = null;
let gridSize = 512;
let camera = { cx: 256, cy: 256, zoom: 1 };
let playing = loadPref("local.playing", true);
let targetRate = loadPref("local.rate", 120);
let unlimited = loadPref("local.unlimited", false);
/** Fractional ticks owed to the target rate. */
let owed = 0;
/** Batches the GPU has not finished; more would only build a backlog behind the picture. */
let inFlight = 0;
let stepsPerFrame = 16;
let statsPending = false;
let lastStatsAt = 0;
let benchmarking = false;
/** The atlas world the microscope shows instead of a preset, if any. */
let watching: LocalEntry | null = null;
/** Smoothed births + deaths per live cell and tick. */
let turnover = 0;
const rate = rateMeter();
const fps = rateMeter();

// --- Controls -----------------------------------------------------------------------------------

const presetChoice = new Select<PresetName>(
  "World",
  PRESETS,
  loadPref<PresetName>("local.preset", "clonal"),
  (name) => {
    savePref("local.preset", name);
    watching = null;
    void restart();
  },
);
const scaleChoice = new Segmented<string>(
  "Size",
  [
    ["1", "Full"],
    ["0.25", "¼"],
    ["0.0625", "1⁄16"],
  ],
  loadPref("local.scale", "0.25"),
  (scale) => {
    savePref("local.scale", scale);
    watching = null;
    void restart();
  },
);
scaleChoice.el.title = "Area of the preset's world. Smaller worlds have fewer cells and run faster.";
const seedInput = h("input", {
  type: "number",
  min: 0,
  step: 1,
  value: String(loadPref("local.seed", 1)),
  "aria-label": "Seed",
});
const playButton = h("button", { type: "button", class: "primary" });
const restartButton = h("button", { type: "button", title: "Start the world again from tick 0" }, "Restart");
const randomButton = h("button", { type: "button", title: "Restart with a new random seed" }, "New seed");
const benchButton = h("button", { type: "button", title: "Measure how many ticks per second this GPU manages" }, "Benchmark");
const addButton = h(
  "button",
  { type: "button", title: "Run this world as a trial, measure it and put it on the atlas" },
  "Add to atlas",
);
const watchLine = h("p", { class: "local-watching", hidden: true });

/** The marks over the picture need drawing again even though the camera did not move. */
let marksDirty = false;
const genomes = new GenomeView({
  world: () => world,
  gridSize: () => gridSize,
  playing: () => playing && !benchmarking,
  focus: (x, y) => setCamera({ cx: x, cy: y, zoom: Math.max(camera.zoom, 4) }),
  changed: () => (marksDirty = true),
});
const genomesToggle = new Toggle("Cell genomes", loadPref("local.genomes", false), (on) => {
  savePref("local.genomes", on);
  showGenomes();
});
genomesToggle.el.title = "How different the cells' genomes are, grouped into strains (G)";

const atlas = new AtlasView({
  watch: (entry) => {
    watching = entry;
    setView("microscope");
    void restart();
  },
  look: () => renderLook(),
});
const viewChoice = new Segmented<View>(
  "View",
  [
    ["microscope", "Microscope"],
    ["atlas", "Atlas"],
  ],
  loadPref<View>("local.view", "microscope"),
  (view) => setView(view),
);
viewChoice.el.classList.add("local-views");
const rateSlider = new Slider({
  label: "Speed",
  min: 0,
  max: 1,
  step: 0.001,
  value: targetRate,
  toPosition: (v) => Math.log(v) / Math.log(4000),
  fromPosition: (p) => Math.max(1, Math.round(4000 ** p)),
  format: (v) => `${fmtInt(v)} ticks/s`,
  onInput: (v) => {
    targetRate = v;
    savePref("local.rate", v);
  },
});
const unlimitedToggle = new Toggle("As fast as possible", unlimited, (on) => {
  unlimited = on;
  rateSlider.disabled = on;
  savePref("local.unlimited", on);
});
rateSlider.disabled = unlimited;
const lookChoice = new Segmented<Look>(
  "Look",
  [
    ["stained_glass", "Glass"],
    ["voronoi_dome", "Dome"],
    ["brightfield", "Bright"],
    ["adhesion", "Adhesion"],
  ],
  loadPref<Look>("local.look", "stained_glass"),
  (look) => {
    savePref("local.look", look);
    applyLook();
  },
);

const contoursToggle = new Toggle("Field contours", loadPref("local.contours", true), (on) => {
  savePref("local.contours", on);
  applyLook();
});
contoursToggle.el.title = "Lines of equal morphogen level, over the cells (C)";

const microscope = h(
  "div",
  { class: "local-section" },
  watchLine,
  presetChoice.el,
  scaleChoice.el,
  h("div", { class: "local-row" }, h("label", { class: "field" }, h("span", { class: "field-label" }, "Seed"), seedInput), randomButton),
  h("div", { class: "local-row" }, playButton, restartButton),
  rateSlider.el,
  unlimitedToggle.el,
  lookChoice.el,
  contoursToggle.el,
  genomesToggle.el,
  h(
    "dl",
    { class: "local-hud" },
    h("dt", {}, "Tick"),
    hud.tick,
    h("dt", {}, "Live cells"),
    hud.live,
    h("dt", { title: "Births and deaths per live cell and tick" }, "Turnover"),
    hud.turnover,
    h("dt", {}, "Mean speed"),
    hud.speed,
    h("dt", {}, "Ticks/s"),
    hud.rate,
    h("dt", {}, "Frames/s"),
    hud.fps,
  ),
  h("div", { class: "local-row" }, addButton, benchButton),
  adapterLine,
);
const panel = h(
  "aside",
  { class: "local-panel", "aria-label": "Controls" },
  h("h1", {}, "Flutterfly ", h("span", {}, "in your browser")),
  viewChoice.el,
  microscope,
  atlas.panel,
);
root.append(canvas, genomes.overlay, atlas.el, panel, genomes.el, notice);

function showGenomes(): void {
  genomes.setVisible(genomesToggle.current && viewChoice.current === "microscope");
}

function setView(view: View): void {
  if (viewChoice.current !== view) viewChoice.commit(view);
  savePref("local.view", view);
  const onAtlas = view === "atlas";
  microscope.hidden = onAtlas;
  canvas.hidden = onAtlas;
  genomes.overlay.hidden = onAtlas;
  atlas.setVisible(onAtlas);
  showGenomes();
  if (onAtlas) notice.hidden = true;
  else if (!world) void restart();
}

addButton.addEventListener("click", () => {
  if (atlas.busy) return;
  const scale = Number(scaleChoice.current) as TrialScale;
  const seed = Math.max(0, Math.floor(Number(seedInput.value) || 0));
  const trial = watching
    ? { config: watching.config, generation: watching.generation, parent: watching.parent_exp_id }
    : { config: presetTrial(presetConfig(presetChoice.current, seed), scale), generation: 0, parent: null };
  setView("atlas");
  void atlas.addTrial(trial);
});

seedInput.addEventListener("change", () => {
  watching = null;
  void restart();
});
randomButton.addEventListener("click", () => {
  watching = null;
  seedInput.value = String(Math.floor(Math.random() * 2 ** 31));
  void restart();
});
restartButton.addEventListener("click", () => void restart());
playButton.addEventListener("click", () => setPlaying(!playing));
benchButton.addEventListener("click", () => void benchmark());
window.addEventListener("keydown", (e) => {
  if (e.target instanceof HTMLInputElement || e.target instanceof HTMLSelectElement) return;
  if (viewChoice.current !== "microscope") return;
  if (e.key === " ") {
    e.preventDefault();
    setPlaying(!playing);
  } else if (e.key === "f" || e.key === "F") resetCamera();
  else if (e.key === "c" || e.key === "C") contoursToggle.commit(!contoursToggle.current);
  else if (e.key === "g" || e.key === "G") genomesToggle.commit(!genomesToggle.current);
});

function setPlaying(on: boolean): void {
  playing = on;
  savePref("local.playing", on);
  setText(playButton, on ? "Pause" : "Play");
}
setPlaying(playing);

// --- World --------------------------------------------------------------------------------------

async function restart(): Promise<void> {
  if (!hasWebGpu()) {
    showNotice(
      "This browser has no WebGPU",
      "Flutterfly simulates every cell on the GPU through WebGPU. Try a current Chrome or Edge, Safari 26, or Firefox on Windows.",
    );
    return;
  }
  const seed = Math.max(0, Math.floor(Number(seedInput.value) || 0));
  savePref("local.seed", seed);
  await loadSimulation();
  const cfg = watching
    ? (simConfig(watching.config) as ReturnType<typeof configFor>)
    : configFor(presetChoice.current, seed, Number(scaleChoice.current) as WorldScale);
  watchLine.hidden = !watching;
  if (watching) {
    const back = h("button", { type: "button" }, "Back to presets");
    back.addEventListener("click", () => {
      watching = null;
      void restart();
    });
    watchLine.replaceChildren(
      h("span", {}, "Watching ", h("strong", {}, watching.exp_id), ` · gen ${watching.generation} · ${scaleLabel(scaleOf(watching))}`),
      back,
    );
  }
  addButton.disabled = Boolean(watching);
  showNotice("Starting the world…", `${fmtInt(cfg.grid_size)}² texels, up to ${fmtInt(cfg.max_cells)} cells`);
  const previous = world;
  world = null;
  previous?.free();
  try {
    sizeCanvas();
    world = await createWorld(canvas, cfg);
    gridSize = cfg.grid_size;
    resetCamera();
    applyLook();
    owed = 0;
    turnover = 0;
    inFlight = 0;
    const adapter = JSON.parse(world.adapter()) as AdapterInfo;
    setText(
      adapterLine,
      `WebGPU · ${adapter.max_storage_buffers_per_shader_stage} storage buffers per stage · ${fmtCompact(adapter.max_buffer_size / 2 ** 20)} MiB buffers`,
    );
    notice.hidden = true;
    genomes.reset();
  } catch (err) {
    world = null;
    showNotice("The world could not start", err instanceof Error ? err.message : String(err));
  }
}

/** The look as a partial render config, for the microscope and for trial pictures. */
function renderLook(): Record<string, unknown> {
  return { mode: lookChoice.current, contours_enabled: contoursToggle.current };
}

function applyLook(): void {
  world?.set_render(JSON.stringify(renderLook()));
}

function showNotice(title: string, text: string): void {
  notice.replaceChildren(h("h2", {}, title), h("p", {}, text));
  notice.hidden = false;
}

// --- Frame loop ---------------------------------------------------------------------------------

let lastFrame = performance.now();

function frame(now: number): void {
  const dt = Math.min(0.25, (now - lastFrame) / 1000);
  lastFrame = now;
  const w = world;
  if (w && !benchmarking && viewChoice.current === "microscope") {
    // Time owed to the target rate keeps adding up while the GPU is busy; a slow GPU then runs
    // larger batches instead of falling behind.
    if (playing && !unlimited) owed = Math.min(owed + targetRate * dt, 2 * MAX_STEPS_PER_FRAME);
    if (playing && inFlight < MAX_IN_FLIGHT) {
      const steps = unlimited ? stepsPerFrame : Math.min(Math.floor(owed), MAX_STEPS_PER_FRAME);
      if (steps > 0) {
        if (!unlimited) owed -= steps;
        try {
          w.step(steps);
        } catch (err) {
          return fail(err);
        }
        rate.add(steps);
        inFlight++;
        const queued = performance.now();
        w.idle().then(
          () => {
            inFlight--;
            // Unlimited: grow the batch while the GPU keeps up with the frame rate.
            const took = performance.now() - queued;
            if (unlimited) {
              stepsPerFrame = clamp(Math.round(stepsPerFrame * (took < 20 ? 1.25 : 0.8)), 1, MAX_STEPS_PER_FRAME);
            }
          },
          () => inFlight--,
        );
      }
    }
    try {
      w.render();
    } catch (err) {
      return fail(err);
    }
    fps.add(1);
    if (genomes.shown || marksDirty) {
      marksDirty = false;
      const k = texelsPerPx();
      genomes.drawOverlay({ cx: camera.cx, cy: camera.cy, k, width: canvas.clientWidth, height: canvas.clientHeight });
    }
    if (!statsPending && now - lastStatsAt > STATS_INTERVAL_MS) pollStats(w);
  }
  requestAnimationFrame(frame);
}

/** Stops on a panic inside the simulation: the WebAssembly instance cannot carry on after one. */
function fail(err: unknown): void {
  world = null;
  showNotice("The simulation stopped", `${err instanceof Error ? err.message : String(err)} Reload the page to start again.`);
  console.error(err);
}

function pollStats(w: World): void {
  statsPending = true;
  lastStatsAt = performance.now();
  (w.stats() as Promise<string>)
    .then((json) => {
      if (w !== world) return;
      paintStats(JSON.parse(json) as TickStats);
    })
    .catch((err: unknown) => console.warn("Stats failed", err))
    .finally(() => (statsPending = false));
}

function paintStats(s: TickStats): void {
  const now = (s.births + s.deaths) / Math.max(1, s.live_count);
  turnover = turnover === 0 ? now : turnover + 0.15 * (now - turnover);
  setText(hud.tick, fmtInt(s.tick));
  setText(hud.live, fmtInt(s.live_count));
  setText(hud.turnover, `${fmtFixed(turnover * 1000, 2)} ‰`);
  setText(hud.speed, fmtFixed(s.mean_speed, 3));
  setText(hud.rate, fmtInt(rate.perSecond()));
  setText(hud.fps, fmtInt(fps.perSecond()));
}

async function benchmark(): Promise<void> {
  const w = world;
  if (!w || benchmarking) return;
  benchmarking = true;
  benchButton.disabled = true;
  setText(benchButton, "Measuring…");
  try {
    await w.idle();
    // One round to warm up, then the best of three.
    let best = 0;
    for (let round = 0; round < 4; round++) {
      const start = performance.now();
      w.step(BENCH_STEPS);
      await w.idle();
      const perSecond = BENCH_STEPS / ((performance.now() - start) / 1000);
      if (round > 0) best = Math.max(best, perSecond);
    }
    setText(benchButton, `${fmtInt(best)} ticks/s · Benchmark again`);
  } catch (err) {
    setText(benchButton, "Benchmark failed");
    console.warn(err);
  } finally {
    benchmarking = false;
    benchButton.disabled = false;
  }
}

// --- Canvas and camera ---------------------------------------------------------------------------

function sizeCanvas(): void {
  const dpr = window.devicePixelRatio || 1;
  const width = Math.max(1, Math.round(canvas.clientWidth * dpr));
  const height = Math.max(1, Math.round(canvas.clientHeight * dpr));
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }
  world?.resize(width, height);
}
new ResizeObserver(sizeCanvas).observe(canvas);

function setCamera(next: { cx: number; cy: number; zoom: number }): void {
  camera = { cx: wrap(next.cx, gridSize), cy: wrap(next.cy, gridSize), zoom: clamp(next.zoom, MIN_ZOOM, MAX_ZOOM) };
  world?.set_camera(camera.cx, camera.cy, camera.zoom);
}

function resetCamera(): void {
  setCamera({ cx: gridSize / 2, cy: gridSize / 2, zoom: 1 });
}

/** World texels per CSS pixel: the shorter side of the canvas spans grid / zoom texels. */
const texelsPerPx = (): number => gridSize / camera.zoom / Math.max(1, Math.min(canvas.clientWidth, canvas.clientHeight));

/** Zooms by `factor`, keeping the world point under client position (x, y) where it is. */
function zoomAt(factor: number, x: number, y: number): void {
  const box = canvas.getBoundingClientRect();
  const before = texelsPerPx();
  const zoom = clamp(camera.zoom * factor, MIN_ZOOM, MAX_ZOOM);
  const after = gridSize / zoom / Math.max(1, Math.min(box.width, box.height));
  const ox = x - box.left - box.width / 2;
  const oy = y - box.top - box.height / 2;
  setCamera({ cx: camera.cx + ox * (before - after), cy: camera.cy + oy * (before - after), zoom });
}

const pointers = new Pointers();
canvas.addEventListener("pointerdown", (e) => {
  canvas.setPointerCapture(e.pointerId);
  pointers.down(e);
  canvas.classList.add("is-dragging");
});
canvas.addEventListener("pointermove", (e) => {
  const step = pointers.move(e);
  if (!step) return;
  const k = texelsPerPx();
  setCamera({ cx: camera.cx - step.dx * k, cy: camera.cy - step.dy * k, zoom: camera.zoom });
  if (step.scale !== 1) zoomAt(step.scale, step.x, step.y);
});
const release = (e: PointerEvent) => {
  pointers.up(e);
  if (pointers.count === 0) canvas.classList.remove("is-dragging");
};
canvas.addEventListener("pointerup", release);
canvas.addEventListener("pointercancel", release);
canvas.addEventListener("dblclick", resetCamera);
canvas.addEventListener(
  "wheel",
  (e) => {
    e.preventDefault();
    const unit = e.deltaMode === 1 ? 30 : e.deltaMode === 2 ? 400 : 1;
    // Trackpad pinches arrive as ctrl+wheel with much smaller deltas.
    const speed = e.ctrlKey && Math.abs(e.deltaY) < 50 ? 0.01 : 0.0018;
    zoomAt(Math.exp(-clamp(e.deltaY * unit, -300, 300) * speed), e.clientX, e.clientY);
  },
  { passive: false },
);

/** Events per second over the last two seconds. */
function rateMeter(): { add(n: number): void; perSecond(): number } {
  const events: { t: number; n: number }[] = [];
  const trim = (now: number) => {
    while (events[0] && now - events[0].t > 2000) events.shift();
  };
  return {
    add(n) {
      const now = performance.now();
      events.push({ t: now, n });
      trim(now);
    },
    perSecond() {
      const now = performance.now();
      trim(now);
      const first = events[0];
      if (!first) return 0;
      const span = Math.max(0.25, (now - first.t) / 1000);
      return events.reduce((sum, e) => sum + e.n, 0) / span;
    },
  };
}

onDeviceLost((reason) => {
  if (!world) return;
  world = null;
  showNotice("The GPU dropped the world", `${reason} Press Restart to start it again.`);
});
function scaleLabel(scale: TrialScale): string {
  return scale === 1 ? "full size" : scale === 0.25 ? "¼ size" : "1⁄16 size";
}

setView(viewChoice.current);
if (viewChoice.current === "atlas") void loadSimulation();
requestAnimationFrame(frame);
