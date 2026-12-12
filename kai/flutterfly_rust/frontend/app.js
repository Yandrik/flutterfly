// ============================================================
// FLUTTER triptych monitor — standalone frontend.
// Polls the flutterfly_rust inspection API (default
// http://127.0.0.1:7878) and renders worlds A/B/C side by side.
// No build step, no dependencies: open index.html directly or
// serve this folder statically.
// ============================================================

"use strict";

const state = {
  paused: false,
  timer: null,
  fieldN: 96,
  gridN: 192, // toroidal domain side in texels; refreshed from /health
  panels: [], // per world: { canvas, ctx, meta, cells, field, tick, capturedAt }
};

async function refreshHealth() {
  try {
    const h = await getJson("/health");
    if (h.field_n) state.fieldN = h.field_n;
    if (h.grid_n) state.gridN = h.grid_n;
    if (typeof h.paused === "boolean") setSimBtn(h.paused);
    return true;
  } catch (e) {
    return false;
  }
}

// Keep the sim pause button label in sync with the backend state.
function setSimBtn(paused) {
  const btn = document.getElementById("simBtn");
  if (!btn) return;
  btn.textContent = paused ? "Resume sim" : "Pause sim";
  btn.classList.toggle("active", paused);
}

// ---------- setup ----------

function setupPanels() {
  const sections = document.querySelectorAll("section.world");
  state.panels = Array.from(sections).map((sec) => {
    const canvas = sec.querySelector('[data-role="canvas"]');
    return {
      world: Number(sec.dataset.world),
      canvas,
      ctx: canvas.getContext("2d"),
      meta: sec.querySelector('[data-role="meta"]'),
      cells: [],
      field: [],
      tick: 0,
      capturedAt: 0,
      lastError: null,
    };
  });
}

function resizeCanvases() {
  for (const p of state.panels) {
    const rect = p.canvas.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    const w = Math.max(1, Math.round(rect.width * dpr));
    const h = Math.max(1, Math.round(rect.height * dpr));
    if (p.canvas.width !== w || p.canvas.height !== h) {
      p.canvas.width = w;
      p.canvas.height = h;
    }
  }
}

// ---------- API ----------

function apiBase() {
  return document.getElementById("apiBase").value.replace(/\/+$/, "");
}

function pollMs() {
  return Math.max(100, Number(document.getElementById("pollMs").value) || 500);
}

async function getJson(path) {
  const res = await fetch(apiBase() + path, { cache: "no-store" });
  if (!res.ok) throw new Error(`HTTP ${res.status} for ${path}`);
  return res.json();
}

async function pollWorld(p) {
  const [cellsResp, fieldResp] = await Promise.all([
    getJson(`/cells?world=${p.world}`),
    getJson(`/field?world=${p.world}`),
  ]);
  p.cells = cellsResp.cells || [];
  p.tick = cellsResp.tick || 0;
  p.capturedAt = cellsResp.captured_at_ms || 0;
  p.field = fieldResp.field || [];
  if (fieldResp.n) state.fieldN = Math.round(Math.sqrt(fieldResp.n));
  p.lastError = null;
}

async function pollAll() {
  if (state.paused) return;
  await refreshHealth();
  const results = await Promise.allSettled(
    state.panels.map((p) => pollWorld(p))
  );
  const ok = results.filter((r) => r.status === "fulfilled").length;
  const firstErr = results.find((r) => r.status === "rejected");
  setStatus(
    ok === state.panels.length,
    firstErr && firstErr.status === "rejected"
      ? `error: ${firstErr.reason.message}`
      : `${ok}/${state.panels.length} worlds · tick ${state.panels[0]?.tick ?? "?"}`
  );
  drawAll();
}

function setStatus(ok, text) {
  const el = document.getElementById("status");
  el.textContent = text;
  el.className = "status " + (ok ? "ok" : "err");
}

// ---------- rendering ----------

// Energy colormap matching render.wgsl: near-black -> deep blue ->
// teal -> warm amber.
function energyColor(t) {
  t = Math.min(1, Math.max(0, t));
  const c1 = [0.02, 0.05, 0.14];
  const c2 = [0.0, 0.3, 0.38];
  const c3 = [0.9, 0.58, 0.16];
  let r, g, b;
  if (t < 0.5) {
    const k = t * 2;
    r = c1[0] + (c2[0] - c1[0]) * k;
    g = c1[1] + (c2[1] - c1[1]) * k;
    b = c1[2] + (c2[2] - c1[2]) * k;
  } else {
    const k = t * 2 - 1;
    r = c2[0] + (c3[0] - c2[0]) * k;
    g = c2[1] + (c3[1] - c2[1]) * k;
    b = c2[2] + (c3[2] - c2[2]) * k;
  }
  return `rgb(${(r * 255) | 0},${(g * 255) | 0},${(b * 255) | 0})`;
}

function drawField(p) {
  const { ctx, canvas } = p;
  const n = state.fieldN;
  if (!n || p.field.length !== n * n) return;

  // Draw the coarse field into an offscreen canvas, then scale up with
  // smoothing so the heatmap looks continuous.
  const off = getOffscreen(n);
  const octx = off.ctx;
  const img = octx.createImageData(n, n);
  for (let i = 0; i < n * n; i++) {
    const col = energyColor(p.field[i] * 0.45);
    // parse rgb(...) once via a tiny cache
    const [r, g, b] = parseRgb(col);
    img.data[i * 4] = r;
    img.data[i * 4 + 1] = g;
    img.data[i * 4 + 2] = b;
    img.data[i * 4 + 3] = 255;
  }
  octx.putImageData(img, 0, 0);
  ctx.imageSmoothingEnabled = true;
  ctx.drawImage(off.canvas, 0, 0, canvas.width, canvas.height);
}

const _offCache = new Map();
function getOffscreen(n) {
  if (_offCache.has(n)) return _offCache.get(n);
  const canvas = document.createElement("canvas");
  canvas.width = n;
  canvas.height = n;
  const entry = { canvas, ctx: canvas.getContext("2d") };
  _offCache.set(n, entry);
  return entry;
}

const _rgbCache = new Map();
function parseRgb(str) {
  if (_rgbCache.has(str)) return _rgbCache.get(str);
  const m = str.match(/(\d+),(\d+),(\d+)/);
  const v = m ? [Number(m[1]), Number(m[2]), Number(m[3])] : [0, 0, 0];
  _rgbCache.set(str, v);
  return v;
}

// Trait identity colors, indexed by the dominant trait:
//   0 energy production  -> amber / gold
//   1 reproduction       -> green
//   2 structural         -> steel blue
//   3 movement           -> cyan
//   4 overtaking         -> red / magenta
const TRAIT_COLORS = [
  [255, 196, 60],
  [90, 220, 110],
  [90, 150, 255],
  [70, 225, 225],
  [255, 90, 120],
];

// Returns the index of the cell's most expressed trait (highest value).
// Falls back to 0 when traits are missing or all equal.
function dominantTrait(c) {
  const t = c.traits;
  if (!t || t.length < 5) return 0;
  let best = 0;
  for (let i = 1; i < 5; i++) {
    if (t[i] > t[best]) best = i;
  }
  return best;
}

function drawCells(p) {
  const { ctx, canvas } = p;
  // World coordinates are texels on the toroidal domain [0,G); G is
  // reported by /health as grid_n.
  const g = state.gridN;
  if (g <= 0) return;
  const scale = canvas.width / g;

  const r = Math.max(1.5, 2.2 * (window.devicePixelRatio || 1));
  for (const c of p.cells) {
    const x = c.x * scale;
    const y = c.y * scale;
    const e = Math.min(1, c.energy / 8);
    const bright = 0.45 + 0.55 * e;
    // Color by the cell's most expressed trait; brightness by energy.
    const [tr, tg, tb] = TRAIT_COLORS[dominantTrait(c)];
    ctx.fillStyle = `rgba(${(tr * bright) | 0},${(tg * bright) | 0},${(tb * bright) | 0},0.9)`;
    ctx.beginPath();
    ctx.arc(x, y, r, 0, Math.PI * 2);
    ctx.fill();
    // Velocity tick: short line showing heading (amplified for visibility).
    const vmag = Math.hypot(c.vx, c.vy);
    if (vmag > 1e-4) {
      const len = 6 * (window.devicePixelRatio || 1);
      ctx.strokeStyle = "rgba(255,255,255,0.35)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(x, y);
      ctx.lineTo(x + (c.vx / vmag) * len, y + (c.vy / vmag) * len);
      ctx.stroke();
    }
  }
}

function drawAll() {
  resizeCanvases();
  for (const p of state.panels) {
    const { ctx, canvas } = p;
    ctx.fillStyle = "#01030a";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    if (document.getElementById("showField").checked) drawField(p);
    if (document.getElementById("showCells").checked) drawCells(p);

    const speeds = p.cells.map((c) => c.speed);
    const avgSpeed = speeds.length
      ? (speeds.reduce((a, b) => a + b, 0) / speeds.length).toFixed(3)
      : "—";
    p.meta.textContent = `tick ${p.tick} · ${p.cells.length} cells · v̄ ${avgSpeed}`;
  }
}

// ---------- polling loop ----------

function restartPolling() {
  if (state.timer) clearInterval(state.timer);
  state.timer = setInterval(pollAll, pollMs());
  pollAll();
}

// ---------- init ----------

function init() {
  setupPanels();
  window.addEventListener("resize", drawAll);
  document.getElementById("pollMs").addEventListener("change", restartPolling);
  document.getElementById("apiBase").addEventListener("change", restartPolling);
  document
    .getElementById("showField")
    .addEventListener("change", drawAll);
  document
    .getElementById("showCells")
    .addEventListener("change", drawAll);
  document.getElementById("pauseBtn").addEventListener("click", (e) => {
    state.paused = !state.paused;
    e.target.textContent = state.paused ? "Resume polling" : "Pause polling";
  });
  document.getElementById("simBtn").addEventListener("click", async () => {
    // Toggle the backend simulation pause; the next /health poll
    // will reconcile the button state if the request fails.
    try {
      const h = await getJson("/health");
      const target = h.paused ? 0 : 1;
      await getJson(`/pause?${target}`);
      setSimBtn(target === 1);
    } catch (e) {
      setStatus(false, `pause failed: ${e.message}`);
    }
  });
  restartPolling();
}

document.addEventListener("DOMContentLoaded", init);