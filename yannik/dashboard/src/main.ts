import "./style.css";
import "./atlas.css";
import { fetchCheckpoints, fetchGpus, fetchPresets } from "./api";
import { Atlas } from "./atlas";
import { CameraLink } from "./camera";
import { Connection, type LinkState } from "./connection";
import { Drawer } from "./drawer";
import { Hud } from "./hud";
import { Inspector } from "./inspector";
import type { ArchiveEntry, ClientMessage, GpuInfo, LoadJob, ServerMessage, Telemetry } from "./protocol";
import { Stage } from "./stage";
import { StreamControl } from "./stream";
import { Toasts } from "./toasts";
import { fmtInt, loadPref, savePref, setText } from "./util";

const GPU_POLL_MS = 4000;
const DRAWER_WIDTH = 336;
/** Below this width the drawer overlays the picture instead of pushing it aside. */
const OVERLAY_BREAKPOINT = 860;
/** Received fps needs a moment to settle after resuming the stream. */
const RESUME_SETTLE_MS = 3000;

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
let mode: Mode = "live";
let resumedAt = -Infinity;

const toasts = new Toasts(byId("toasts"));
const hud = new Hud(byId("hud"), byId("scale"));
const inspector = new Inspector(byId("inspector"));

const connection = new Connection({
  onState: onLinkState,
  onMessage,
  onFrame: (header, bitmap) => {
    stage.present(header, bitmap);
    paintNotice();
  },
});
const camera = new CameraLink((cam) => connection.send({ type: "camera_set", ...cam }));
const stage: Stage = new Stage(byId<HTMLCanvasElement>("view"), camera, {
  onInspect: (px, py, x, y) => {
    if (send({ type: "inspect_pixel", px, py })) inspector.open(x, y);
  },
  onViewChange: paintView,
});
const stream = new StreamControl((msg) => connection.send(msg));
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
  },
  stream,
);
const atlas = new Atlas(byId("atlas"), {
  selectGpu,
  launch: (entry) => {
    if (loadJob({ config: entry.config, seed: entry.seed })) setMode("live");
  },
  loadCheckpoint: (entry, checkpointId, focus) => {
    if (!loadJob({ checkpoint_id: checkpointId })) return;
    if (entry.best_roi) showSpecimen(entry);
    awaitingFocus = focus ? entry : null;
    setMode("live");
  },
  onArchive: (active) => {
    setText(atlasCount, fmtInt(active));
    atlasCount.hidden = false;
    atlasCount.title = `${fmtInt(active)} active`;
    if (mode === "atlas") void refreshCheckpoints(false);
  },
  onError: (message) => toasts.show("error", message),
});

// --- Server events ------------------------------------------------------------------------------

function send(msg: ClientMessage): boolean {
  const sent = connection.send(msg);
  if (!sent) toasts.show("error", "Not connected, so that change was not sent.");
  return sent;
}

/** Replaces the world on the selected GPU. */
function loadJob(job: LoadJob): boolean {
  if (!send({ type: "load_job", ...job })) return false;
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
  } else if (state === "retrying" && telemetry) {
    lostMessage = `Lost the connection to GPU ${selectedGpu}. Reconnecting…`;
    toasts.show("error", lostMessage);
    telemetry = null;
    inspector.close();
  }
  paintNotice();
}

function onMessage(msg: ServerMessage): void {
  switch (msg.type) {
    case "telemetry":
      telemetry = msg;
      if (camera.onTelemetry(msg.camera, msg.grid_size)) stage.cameraChanged();
      hud.setTelemetry(msg);
      drawer.setTelemetry(msg);
      break;
    case "status":
      toasts.show(msg.ok ? "ok" : "error", msg.message);
      if (!msg.ok && inspector.pending) inspector.close();
      if (awaitingSave) {
        awaitingSave = false;
        void refreshCheckpoints(false);
      } else if (awaitingLoad) {
        awaitingLoad = false;
        if (!msg.ok) showSpecimen(null);
        else if (awaitingFocus) focusOrganism(awaitingFocus);
        awaitingFocus = null;
      }
      break;
    case "cell_inspect":
      inspector.show(msg);
      if (msg.alive) stage.markCell(msg.pos[0], msg.pos[1]);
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
  awaitingLoad = false;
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
  else if (!stage.hasFrame) text = "Waiting for the first frame…";
  setText(notice, text);
  notice.hidden = text === "";
  document.body.classList.toggle("is-stale", stage.hasFrame && state !== "open");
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
  stage.setInset(open && window.innerWidth >= OVERLAY_BREAKPOINT ? DRAWER_WIDTH : 0);
  savePref("drawer", open);
}

function setHud(visible: boolean): void {
  document.body.classList.toggle("hud-hidden", !visible);
  savePref("hud", visible);
}

const drawerOpen = () => document.body.classList.contains("drawer-open");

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
    if (mode === "atlas" && !focused?.matches(TEXT_ENTRY)) atlas.clearSelection();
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
  hud.setStream(connection.stats(), telemetry?.render_fps, telemetry?.jpeg_quality);
}, 250);
window.setInterval(() => {
  const streaming = mode === "live" && performance.now() - resumedAt > RESUME_SETTLE_MS;
  if (streaming && telemetry && !telemetry.paused && !document.hidden) {
    stream.adapt(connection.stats().fps, telemetry.render_fps);
  }
}, 2000);

void pollGpus();
