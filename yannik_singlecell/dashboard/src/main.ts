import "./style.css";
import "./atlas.css";
import { fetchCheckpoints, fetchExperiments, fetchGpus, fetchPresets } from "./api";
import { Atlas } from "./atlas";
import { CameraLink } from "./camera";
import { Connection, type LinkState } from "./connection";
import { Drawer } from "./drawer";
import { FieldLegend } from "./field";
import { ForkController } from "./fork";
import { Hud } from "./hud";
import { Inspector } from "./inspector";
import type {
  ArchiveEntry,
  BreedSpecimen,
  Camera,
  ClientMessage,
  GpuInfo,
  LoadJob,
  ServerMessage,
  Telemetry,
} from "./protocol";
import { PopulationGraph } from "./population";
import { ALTERED_COLOR, ORIGINAL_COLOR, Stage } from "./stage";
import { StreamControl } from "./stream";
import { Toasts } from "./toasts";
import { clamp, fmtInt, loadPref, savePref, setText } from "./util";
import { TriesPanel } from "./tries";
import { VideoPanel } from "./videos";

const GPU_POLL_MS = 4000;
const DRAWER_WIDTH = 336;
/** Below this width the drawer overlays the picture instead of pushing it aside. */
const OVERLAY_BREAKPOINT = 860;
/** Received fps needs a moment to settle after resuming the stream. */
const RESUME_SETTLE_MS = 3000;
const HERO_GRID = 1024;
/** Where `breed_specimen` leaves the server's camera: close up on the middle copy. */
const HERO_CAMERA: Camera = { cx: HERO_GRID / 2, cy: HERO_GRID / 2, zoom: 8 };
const CINEMA_HINT = "Cinema mode — press K or Esc to restore UI";

type Mode = "live" | "atlas";

const byId = <T extends HTMLElement>(id: string): T => {
  const el = document.getElementById(id);
  if (!el) throw new Error(`Missing #${id}`);
  return el as T;
};

const drawerEl = byId("drawer");
const drawerToggle = byId<HTMLButtonElement>("drawer-toggle");
const notice = byId("notice");
const specimen = byId("specimen");
const atlasCount = byId("atlas-count");

let gpus: GpuInfo[] = [];
let selectedGpu: number | null = null;
let telemetry: Telemetry | null = null;
let gpuListFailed = false;
/** A save was requested; refresh the list once the server confirms it. */
let awaitingSave = false;
let lostMessage = "";
/** A world was requested and the server has not confirmed it yet. */
let awaitingLoad = false;
/** Centre on this discovery's best organism once its world is confirmed. */
let awaitingFocus: ArchiveEntry | null = null;
/** The discovery on screen whose best organism can still be revisited. */
let shownSpecimen: ArchiveEntry | null = null;
/** The hero world being grown. The server answers nothing else meanwhile. */
let breeding: { exp: string; millions: number } | null = null;
let mode: Mode = "live";
let resumedAt = -Infinity;
/** The pixel of the last right-click, to read the cell there again once the world is paused. */
let lastInspect: { px: number; py: number } | null = null;
/** The experiment whose population history was asked for and not yet answered. */
let historyAsked: number | null = null;

const toasts = new Toasts(byId("toasts"));
const hud = new Hud(byId("hud"), byId("scale"));
const fieldLegend = new FieldLegend(byId("field-legend"));
const inspector = new Inspector(byId("inspector"), {
  canFork: () => !telemetry?.experiment,
  onFork: (cell) => fork.forkFrom(cell),
});

const connection = new Connection({
  onState: onLinkState,
  onMessage,
  onFrame: (header, source) => {
    stage.present(header, source);
    paintNotice();
  },
  onVideoFail: (reason) => {
    toasts.show("error", `H.264 stream failed (${reason}); using JPEG`);
    stream.h264Failed(reason);
  },
});
const camera = new CameraLink((cam) => connection.send({ type: "camera_set", ...cam }));
const stage: Stage = new Stage(byId<HTMLCanvasElement>("view"), camera, {
  onInspect: (px, py, x, y) => {
    if (inCinema()) return;
    lastInspect = { px, py };
    if (!send({ type: "inspect_pixel", px, py })) return;
    // While choosing a cell to fork, the right-click picks it instead of opening the card.
    if (!fork.open || fork.running) inspector.open(x, y);
  },
  onClick: (x, y) => {
    if (!inCinema()) fork.onStageClick(x, y);
  },
  onViewChange: paintView,
});
const population = new PopulationGraph(() => layoutStage());
document.body.append(population.root);
const stream = new StreamControl((msg) => {
  if (msg.type === "viewport_set") connection.setFrameRate(msg.target_fps);
  connection.send(msg);
});
stream.onDecoder = (kind) => connection.setDecoder(kind);
const videos = new VideoPanel({
  onError: (message) => toasts.show("error", message),
  onInfo: (message) => toasts.show("ok", message),
});
const tries = new TriesPanel({
  openTry: (run, index) => {
    if (breeding) return;
    inspector.close();
    fork.cancel();
    // The server centres the camera on the change.
    camera.release();
    drawer.adoptJob();
    fork.openTry(run, index);
  },
  onError: (message) => toasts.show("error", message),
  onInfo: (message) => toasts.show("ok", message),
});
const fork: ForkController = new ForkController(stage, {
  send,
  pause: () => {
    if (!telemetry?.paused) send({ type: "sim_control", paused: true });
  },
  reinspect: () => {
    if (lastInspect) send({ type: "inspect_pixel", ...lastInspect });
  },
  openVideo: () => {
    videos.openForExperiment();
    setDrawer(true);
    videos.order[0]?.scrollIntoView({ block: "start", behavior: "smooth" });
  },
  info: (message) => toasts.show("info", message),
  error: (message) => toasts.show("error", message),
  savedChanged: () => void refreshExperiments(),
});
document.body.append(fork.bar, fork.panel);
const drawer = new Drawer(
  drawerEl,
  {
    send,
    selectGpu,
    loadJob,
    saveCheckpoint: (name) => {
      awaitingSave = send(name ? { type: "save_checkpoint", name } : { type: "save_checkpoint" });
    },
    refreshCheckpoints: () => void refreshCheckpoints(true),
    enterCinema: () => setCinema(true),
    forkWorld: () => {
      inspector.close();
      fork.beginPick();
    },
    loadExperiment: (id) => {
      if (breeding) return;
      inspector.close();
      fork.cancel();
      // The saved experiment brings its own camera.
      camera.release();
      drawer.adoptJob();
      fork.load(id);
    },
    refreshExperiments: () => void refreshExperiments(),
  },
  stream,
  videos,
  tries,
);
const atlas = new Atlas(byId("atlas"), {
  selectGpu,
  launch: (entry) => {
    const job: LoadJob = { config: entry.config, seed: entry.seed };
    if (entry.used_founder_bank) job.genome_bank_id = `runs/${entry.exp_id}/founders.flgb`;
    if (entry.initial_state_hash) job.initial_state_hash = entry.initial_state_hash;
    if (loadJob(job)) setMode("live");
  },
  loadCheckpoint: (entry, checkpointId, focus) => {
    if (!loadJob({ checkpoint_id: checkpointId })) return;
    if (entry.best_roi) showSpecimen(entry);
    awaitingFocus = focus ? entry : null;
    setMode("live");
  },
  breed: (entry, checkpointId, roi, millions) => {
    const sent = breed(entry.exp_id, millions, {
      checkpoint_id: checkpointId,
      cx: roi.cx,
      cy: roi.cy,
      // Some margin, so the cut does not clip the wings.
      radius: Math.max(roi.radius * 1.4, 16),
      copies: 4,
      hero_grid_size: HERO_GRID,
      hero_target_pop: millions * 1_000_000,
      warmup_ticks: 60,
    });
    if (sent) setMode("live");
  },
  onArchive: (active) => {
    setText(atlasCount, fmtInt(active));
    atlasCount.hidden = false;
    atlasCount.title = `${fmtInt(active)} active`;
    if (mode === "atlas") void refreshCheckpoints(false);
  },
  onError: (message) => toasts.show("error", message),
  onInfo: (message) => toasts.show("info", message),
});

// --- Server events ------------------------------------------------------------------------------

function send(msg: ClientMessage): boolean {
  const sent = connection.send(msg);
  if (!sent) toasts.show("error", "Not connected, so that change was not sent.");
  return sent;
}

function loadJob(job: LoadJob): boolean {
  return replaceWorld({ type: "load_job", ...job });
}

function breed(exp: string, millions: number, job: BreedSpecimen): boolean {
  if (!replaceWorld({ type: "breed_specimen", ...job })) return false;
  toasts.show("info", `Breeding ${exp} into ${HERO_GRID}² Hero...`);
  setBreeding({ exp, millions });
  return true;
}

/** Locks the view on the old world until the hero world is ready. */
function setBreeding(next: typeof breeding): void {
  breeding = next;
  connection.expectSilence = next !== null;
  paintNotice();
}

/** Replaces the world on the selected GPU. */
function replaceWorld(msg: ClientMessage): boolean {
  if (breeding) {
    toasts.show("info", `Still breeding ${breeding.exp}. Try again once it is live.`);
    return false;
  }
  if (!send(msg)) return false;
  // The server recentres the camera for a new world; follow it.
  camera.release();
  drawer.adoptJob();
  inspector.close();
  showSpecimen(null);
  awaitingLoad = true;
  return true;
}

function showSpecimen(entry: ArchiveEntry | null): void {
  shownSpecimen = entry;
  awaitingFocus = null;
  specimen.hidden = entry === null;
  const name = specimen.querySelector("span");
  if (name) setText(name, entry?.exp_id ?? "");
}

function focusOrganism(entry: ArchiveEntry): void {
  const roi = entry.best_roi;
  if (!roi) return;
  // Telemetry for the new world may not have arrived yet, and positions wrap at its grid size.
  if (camera.grid !== entry.grid_size) camera.reset(camera.current, entry.grid_size);
  camera.move({ cx: roi.cx, cy: roi.cy, zoom: roi.zoom });
  camera.flush();
  stage.cameraChanged();
}

function focusHero(): void {
  camera.reset(HERO_CAMERA, HERO_GRID);
  // Sent as well, in case a camera move was still queued behind the breeding.
  camera.move(HERO_CAMERA);
  camera.flush();
  stage.cameraChanged();
}

function onLinkState(state: LinkState): void {
  hud.setLink(state);
  drawer.setLink(state);
  atlas.setGpu(gpus, selectedGpu, state);
  if (state === "open") {
    toasts.retract("error", lostMessage);
    toasts.show("ok", `Connected to GPU ${selectedGpu}`);
    stream.announce();
    camera.release();
    drawer.adoptJob();
    if (!drawer.hasPresets) void refreshPresets();
    void refreshCheckpoints(false);
    void refreshExperiments();
  } else if (state === "retrying" && telemetry) {
    lostMessage = `Lost the connection to GPU ${selectedGpu}. Reconnecting…`;
    toasts.show("error", lostMessage);
    telemetry = null;
    // Replies to whatever was requested are lost with the socket.
    awaitingSave = awaitingLoad = false;
    awaitingFocus = null;
    setBreeding(null);
    inspector.close();
    resetExperiment();
  }
  paintNotice();
}

/** Forgets everything about an experiment that the socket held. */
function resetExperiment(): void {
  fork.reset();
  population.reset();
  historyAsked = null;
  stage.setLabels(null);
  stage.setSelection(null);
  stage.setGhost(null);
}

function onExperimentTelemetry(t: Telemetry): void {
  const exp = t.experiment ?? null;
  const was = population.inset;
  population.setExperiment(exp, t.tick);
  if (exp && population.needsHistory(exp) && historyAsked !== exp.id) {
    historyAsked = send({ type: "fork_history" }) ? exp.id : null;
  }
  if (!exp) historyAsked = null;
  stage.setLabels(
    exp
      ? {
          main: { text: "Original", detail: fmtInt(exp.main_pop), color: ORIGINAL_COLOR },
          fork: { text: "Altered", detail: fmtInt(exp.fork_pop), color: ALTERED_COLOR },
        }
      : null,
  );
  if (was !== population.inset || splitAspect(t) !== lastSplit) layoutStage();
}

function onMessage(msg: ServerMessage): void {
  switch (msg.type) {
    case "telemetry":
      if (telemetry && msg.tick < telemetry.tick) inspector.close();
      telemetry = msg;
      if (camera.onTelemetry(msg.camera, msg.grid_size)) stage.cameraChanged();
      hud.setTelemetry(msg);
      drawer.setTelemetry(msg);
      fork.setTelemetry(msg);
      onExperimentTelemetry(msg);
      fieldLegend.update(msg.render_style);
      break;
    case "status":
      toasts.show(msg.ok ? "ok" : "error", msg.message);
      if (!msg.ok && inspector.pending) inspector.close();
      if (fork.onStatus(msg)) break;
      if (awaitingSave) {
        awaitingSave = false;
        void refreshCheckpoints(false);
      } else if (awaitingLoad) {
        awaitingLoad = false;
        if (breeding && msg.ok) focusHero();
        setBreeding(null);
        if (!msg.ok) showSpecimen(null);
        else if (awaitingFocus) focusOrganism(awaitingFocus);
        awaitingFocus = null;
      }
      break;
    case "cell_inspect":
      if (fork.onInspect(msg)) break;
      inspector.show(msg);
      if (msg.alive) stage.markCell(msg.pos[0], msg.pos[1]);
      break;
    case "fork_preview":
      fork.onPreview(msg);
      break;
    case "fork_history":
      historyAsked = null;
      population.setHistory(msg.id, msg.fork_tick, msg.samples);
      break;
  }
}

// --- GPU selection and HTTP lists ---------------------------------------------------------------

function selectGpu(id: number): void {
  if (id === selectedGpu) return;
  selectedGpu = id;
  savePref("gpu", id);
  telemetry = null;
  stage.clear();
  inspector.close();
  resetExperiment();
  awaitingLoad = false;
  setBreeding(null);
  showSpecimen(null);
  paintTitle();
  const gpu = gpus.find((g) => g.gpu_id === id);
  if (gpu) camera.reset({ cx: gpu.grid_size / 2, cy: gpu.grid_size / 2, zoom: 1 }, gpu.grid_size);
  stage.cameraChanged();
  connection.connect(gpu?.ws_path || `/ws/gpu/${id}`);
  drawer.setGpus(gpus, selectedGpu, connection.state);
  atlas.setGpu(gpus, selectedGpu, connection.state);
  paintNotice();
}

async function pollGpus(): Promise<void> {
  try {
    gpus = (await fetchGpus()).sort((a, b) => a.gpu_id - b.gpu_id);
    gpuListFailed = false;
    const preferred = gpus.find((g) => g.gpu_id === loadPref("gpu", 0)) ?? gpus[0];
    if (selectedGpu === null && preferred) selectGpu(preferred.gpu_id);
    drawer.setGpus(gpus, selectedGpu, connection.state);
    atlas.setGpu(gpus, selectedGpu, connection.state);
    if (!gpus.length) drawer.setGpuError("sim-server is running but reports no GPUs.");
  } catch {
    gpuListFailed = true;
    drawer.setGpuError("sim-server is not answering. Retrying…");
  }
  paintNotice();
  window.setTimeout(() => void pollGpus(), GPU_POLL_MS);
}

async function refreshPresets(): Promise<void> {
  try {
    drawer.setPresets(await fetchPresets());
  } catch {
    toasts.show("error", "Could not load the preset list.");
  }
}

async function refreshCheckpoints(announce: boolean): Promise<void> {
  try {
    const list = await fetchCheckpoints();
    drawer.setCheckpoints(list);
    atlas.setCheckpoints(list);
    if (announce) toasts.show("info", `${list.length} checkpoint${list.length === 1 ? "" : "s"} found`);
  } catch {
    toasts.show("error", "Could not load the checkpoint list.");
  }
}

async function refreshExperiments(): Promise<void> {
  try {
    drawer.setExperiments(await fetchExperiments());
  } catch {
    // Older servers have no saved experiments; the section stays empty.
    drawer.setExperiments([]);
  }
}

// --- Painting -----------------------------------------------------------------------------------

function paintView(): void {
  // Stage lays itself out while `stage` is still being constructed.
  queueMicrotask(() => hud.setView(camera.current, stage.worldPerCssPx()));
}

function paintNotice(): void {
  const { state } = connection;
  let text = "";
  if (selectedGpu === null) {
    text = gpuListFailed ? "sim-server is not answering. Retrying…" : "Looking for GPUs…";
  } else if (state === "connecting") text = `Connecting to GPU ${selectedGpu}…`;
  else if (state === "retrying") text = `Reconnecting to GPU ${selectedGpu}…`;
  else if (breeding) text = `Breeding ${breeding.exp} into Hero ${breeding.millions}M…`;
  else if (!stage.hasFrame) text = "Waiting for the first frame…";
  setText(notice, text);
  notice.hidden = text === "";
  document.body.classList.toggle("is-stale", stage.hasFrame && (state !== "open" || breeding !== null));
  document.body.classList.toggle("is-breeding", breeding !== null);
}

function paintTitle(): void {
  const view = mode === "atlas" ? "Discovery Atlas" : selectedGpu === null ? "" : `GPU ${selectedGpu}`;
  document.title = view ? `${view} · Flutterfly` : "Flutterfly";
}

/** Switches views. The socket stays open either way; only the picture pauses. */
function setMode(next: Mode): void {
  if (mode === "atlas" && next === "live") resumedAt = performance.now();
  mode = next;
  const inAtlas = next === "atlas";
  if (inAtlas) setCinema(false);
  document.body.classList.toggle("in-atlas", inAtlas);
  byId("mode-live").setAttribute("aria-pressed", String(!inAtlas));
  byId("mode-atlas").setAttribute("aria-pressed", String(inAtlas));
  connection.setPaused(inAtlas);
  stage.setActive(!inAtlas);
  atlas.setVisible(inAtlas);
  if (inAtlas) {
    inspector.close();
    if (connection.state === "open") void refreshCheckpoints(false);
  }
  // In the URL, so reloading or sharing the link opens the same view.
  history.replaceState(null, "", inAtlas ? "#atlas" : location.pathname + location.search);
  paintTitle();
}

function setDrawer(open: boolean): void {
  document.body.classList.toggle("drawer-open", open);
  drawerEl.inert = !open;
  drawerToggle.setAttribute("aria-expanded", String(open));
  drawerToggle.title = open ? "Hide controls (Tab)" : "Show controls (Tab)";
  layoutStage();
  savePref("drawer", open);
}

let lastSplit: number | null = null;

/** Makes room for the drawer, or in cinema mode streams a picture that fills the window. */
function layoutStage(): void {
  const cinema = inCinema();
  const beside = !cinema && drawerOpen() && window.innerWidth >= OVERLAY_BREAKPOINT;
  const right = beside ? DRAWER_WIDTH : 0;
  stage.setInsets(right, cinema ? 0 : population.inset);
  stream.fill(cinema ? window.innerWidth / Math.max(1, window.innerHeight) : null);
  lastSplit = telemetry ? splitAspect(telemetry) : null;
  stream.split(lastSplit);
}

/**
 * Width over height of each pane while both worlds are shown, so the two halves together fill
 * the space next to the drawer and above the graph. Null shows a single world.
 */
function splitAspect(t: Telemetry): number | null {
  if (t.experiment?.view !== "both") return null;
  const cinema = inCinema();
  const beside = !cinema && drawerOpen() && window.innerWidth >= OVERLAY_BREAKPOINT;
  const w = window.innerWidth - (beside ? DRAWER_WIDTH : 0);
  const h = window.innerHeight - (cinema ? 0 : population.inset);
  const half = w / Math.max(1, h) / 2;
  if (cinema) return clamp(half, 0.5, 3);
  const format = stream.settings.format === "wide" ? 16 / 9 : 1;
  return Math.round(clamp(half, Math.min(1, format), format) * 100) / 100;
}

/** Cinema mode hides every overlay of the live view and leaves only the picture. */
function setCinema(on: boolean): void {
  if (on === inCinema() || (on && mode !== "live")) return;
  document.body.classList.toggle("cinema-mode", on);
  if (on) {
    inspector.close();
    if (document.activeElement instanceof HTMLElement) document.activeElement.blur();
    toasts.show("hint", CINEMA_HINT);
  } else toasts.retract("hint", CINEMA_HINT);
  layoutStage();
}

function setHud(visible: boolean): void {
  document.body.classList.toggle("hud-hidden", !visible);
  savePref("hud", visible);
}

// Declarations, not constants: the stage and drawer callbacks above may ask at any time.
function drawerOpen(): boolean {
  return document.body.classList.contains("drawer-open");
}
function inCinema(): boolean {
  return document.body.classList.contains("cinema-mode");
}

// --- Keyboard -----------------------------------------------------------------------------------

const TEXT_ENTRY = 'input:not([type="range"]):not([type="checkbox"]), select, textarea';

// A mouse click should not leave a button focused, or Space and Tab would act on it instead of
// the simulation. Keyboard focus is kept, so the drawer stays fully operable without a mouse.
document.addEventListener("pointerup", () => {
  window.setTimeout(() => {
    const el = document.activeElement;
    if (el instanceof HTMLElement && el !== document.body && !el.matches(TEXT_ENTRY)) el.blur();
  });
});

window.addEventListener("keydown", (e) => {
  const focused = document.activeElement;
  if (e.key === "Escape") {
    if (inCinema()) {
      setCinema(false);
      return;
    }
    if (mode === "atlas" && !focused?.matches(TEXT_ENTRY)) atlas.clearSelection();
    if (fork.open) fork.cancel();
    inspector.close();
    if (focused instanceof HTMLElement) focused.blur();
    return;
  }
  // AltGr types [ and ] on many layouts and reports as ctrl+alt, so let those through.
  const bracket = e.key === "[" || e.key === "]";
  if (e.metaKey || ((e.ctrlKey || e.altKey) && !bracket)) return;
  if (focused?.matches(TEXT_ENTRY)) return;
  const onControl = focused !== null && focused !== document.body;
  const plain = !e.ctrlKey && !e.altKey && !e.shiftKey && !e.repeat;
  const letter = e.key.toLowerCase();
  if (plain && letter === "a") {
    setMode(mode === "live" ? "atlas" : "live");
    e.preventDefault();
    return;
  }
  // The remaining shortcuts steer the simulation, which is out of sight in the atlas.
  if (mode === "atlas") {
    if (plain && letter === "f") atlas.fit();
    if (plain && letter === "s") atlas.toggleStar();
    return;
  }
  if (plain && letter === "k") {
    setCinema(!inCinema());
    e.preventDefault();
    return;
  }
  // These two only rearrange overlays that cinema mode hides.
  if (inCinema() && (e.key === "Tab" || letter === "h")) {
    e.preventDefault();
    return;
  }

  switch (e.key) {
    case " ":
      if (onControl && !focused.matches('input[type="range"]')) return;
      if (!e.repeat) drawer.togglePause();
      break;
    case "Tab":
      // Shift+Tab, or Tab from a focused control, keeps normal focus navigation.
      if (e.shiftKey || onControl) return;
      if (!e.repeat) setDrawer(!drawerOpen());
      break;
    case ",":
      if (!e.repeat) drawer.rewind();
      break;
    case ".":
      drawer.stepOnce();
      break;
    case "[":
      drawer.scaleSteps(0.5);
      break;
    case "]":
      drawer.scaleSteps(2);
      break;
    default:
      if (e.repeat || e.shiftKey) return;
      switch (e.key.toLowerCase()) {
        case "r":
          stage.resetCamera();
          break;
        case "c":
          drawer.contours.commit(!drawer.contours.current);
          break;
        case "f":
          drawer.toggleField();
          break;
        case "m":
          drawer.mode.cycle();
          break;
        case "h":
          setHud(document.body.classList.contains("hud-hidden"));
          break;
        default:
          return;
      }
  }
  e.preventDefault();
});

// --- Start --------------------------------------------------------------------------------------

byId("mode-live").addEventListener("click", () => setMode("live"));
byId("mode-atlas").addEventListener("click", () => setMode("atlas"));
specimen.querySelector("button")?.addEventListener("click", () => {
  if (shownSpecimen) focusOrganism(shownSpecimen);
});
drawerToggle.addEventListener("click", () => setDrawer(!drawerOpen()));
window.addEventListener("resize", () => setDrawer(drawerOpen()));
setDrawer(loadPref("drawer", window.innerWidth >= OVERLAY_BREAKPOINT));
setHud(loadPref("hud", true));
setMode(location.hash === "#atlas" ? "atlas" : "live");

window.setInterval(() => {
  const note = streamNote();
  hud.setStream(connection.stats(), telemetry?.render_fps, note.label, note.detail);
}, 250);
window.setInterval(() => {
  const streaming = mode === "live" && performance.now() - resumedAt > RESUME_SETTLE_MS;
  if (streaming && telemetry && !telemetry.paused && !document.hidden) {
    stream.adapt(connection.stats().fps, telemetry.render_fps);
  }
}, 2000);

/** What the HUD says about the stream's codec: a short label and a tooltip. */
function streamNote(): { label: string; detail: string } {
  const { codec } = connection.stats();
  if (codec === "webcodecs" || codec === "mse") {
    const kbps = telemetry?.h264_kbps ?? 0;
    const cap = kbps > 0 ? `, averaging at most ${(kbps / 1000).toFixed(kbps < 10_000 ? 1 : 0)} Mbit/s` : "";
    const how = codec === "mse" ? "through a <video> element (plain HTTP)" : "with WebCodecs";
    return { label: "H.264", detail: `H.264${cap}, decoded ${how}` };
  }
  const label = telemetry ? `q${telemetry.jpeg_quality}` : "";
  const why =
    stream.h264Note() ??
    (stream.codec() === "h264" && telemetry?.h264_available === false ? "this GPU has no H.264 encoder" : null);
  return { label: why ? `JPEG ${label}`.trim() : label, detail: why ? `JPEG: ${why}` : "JPEG" };
}

void pollGpus();
