// Main observatory consumer for finished GPU frames. Simulation and presentation controls
// travel independently; this file never reconstructs cells or reads authoritative state.
(() => {
  const $ = id => document.getElementById(id);
  const activePhases = new Set(['starting', 'validating', 'running', 'paused', 'pausing', 'resuming']);
  const terminalPhases = new Set(['completed', 'stopped']);
  const terminalFetched = new Set();
  const frames = new Map(), loops = new Map();
  let boundRun = null, controlSignature = '', lastControlAt = 0;
  let controlSequence = 0; const presentedAt = new Map();
  let controlBusy = false, queuedSettings = null;
  let lastMetrics = null, lastMessage = '', stopped = false;
  const viewerId = crypto.randomUUID ? crypto.randomUUID().replaceAll('-', '') : (() => {
    const bytes = crypto.getRandomValues(new Uint8Array(16));
    return Array.from(bytes, b => b.toString(16).padStart(2, '0')).join('');
  })();
  let viewerRun = null, viewerLastSent = 0, viewerBusy = false, viewerPending = null;

  function context() { return window.flutterNativeContext?.() || null; }
  function isNewer(a, b) { return a !== b && ((a - b) >>> 0) < 0x80000000; }
  function setMessage(value) {
    if (value === lastMessage) return;
    lastMessage = value;
    const el = $('nativeStats');
    if (el) el.title = value;
  }
  function stopLoops() {
    for (const c of loops.values()) c.abort();
    loops.clear();
  }
  function queueViewer(run, active) {
    viewerPending = { run, active };
    if (viewerBusy) return;
    viewerBusy = true;
    (async () => {
      while (viewerPending) {
        const next = viewerPending; viewerPending = null;
        const ctx = context();
        if (!ctx?.meta?.token) continue;
        try {
          await fetch('/api/native/viewer', {
            method: 'POST', cache: 'no-store',
            headers: { 'Content-Type': 'application/json', 'X-Flutter-Token': ctx.meta.token },
            body: JSON.stringify({ run: next.run, viewer: viewerId, active: next.active }),
          });
        } catch { /* The lease expires automatically if a tab is suspended or disconnected. */ }
      }
      viewerBusy = false;
    })();
  }
  function syncViewer(ctx) {
    const state = ctx.currentStatus;
    const active = !!state.native_observation && activePhases.has(state.phase)
      && state.view_mode !== 'fast' && !document.hidden && !!ctx.meta?.token;
    if (active) {
      if (viewerRun !== ctx.run) { viewerRun = ctx.run; viewerLastSent = -Infinity; }
      const now = performance.now();
      if (now - viewerLastSent >= 1000) {
        viewerLastSent = now;
        queueViewer(ctx.run, true);
      }
    } else if (viewerRun) {
      const oldRun = viewerRun;
      viewerRun = null; viewerLastSent = 0;
      queueViewer(oldRun, false);
    }
  }
  function canvasFor(panel, cls) {
    if (!panel?.c) return null;
    const stack = panel.c.parentElement;
    let canvas = panel[cls === 'native-frame' ? 'nativeCanvas' : 'nativeBoundary'];
    if (!canvas) {
      canvas = document.createElement('canvas');
      canvas.className = cls;
      canvas.setAttribute('aria-hidden', 'true');
      canvas.hidden = cls === 'native-boundary';
      stack.append(canvas);
      if (cls === 'native-frame') panel.nativeCanvas = canvas;
      else panel.nativeBoundary = canvas;
    }
    return canvas;
  }
  function attach(ctx) {
    const count = ctx.last?.worlds?.length || (ctx.currentStatus?.config?.experiment_mode === 1 ? 1 : 3);
    if (ctx.currentStatus?.native_observation) for (let i = 0; i < count; i++) {
      const panel = ctx.panels[i];
      if (!panel) continue;
      canvasFor(panel, 'native-frame');
      canvasFor(panel, 'native-boundary');
    }
    const native = !!ctx.currentStatus?.native_observation;
    for (let i = 0; i < ctx.panels.length; i++) {
      const panel = ctx.panels[i];
      if (!panel?.c) continue;
      const stack = panel.c.parentElement;
      stack.classList.toggle('native-active', native && i < count);
      if (!native || i >= count) { stack.style.removeProperty('aspect-ratio'); stack.style.removeProperty('--native-aspect'); }
      const frame = panel.nativeCanvas;
      if (frame) {
        frame.hidden = !(native && i < count);
        const size = ctx.currentStatus?.native_presentation;
        if (native && !frames.has(i) && size?.width && size?.height) {
          stack.style.setProperty('--native-aspect', `${size.width}/${size.height}`);
          stack.style.aspectRatio = `${size.width} / ${size.height}`;
        }
        stack.classList.toggle('native-waiting', native && i < count && !frames.has(i));
      }
      const boundary = panel.nativeBoundary;
      if (boundary) boundary.hidden = !(native && i < count && $('worldBoundary')?.checked);
    }
    document.body.classList.toggle('native-observation-active', native);
    // Backend and capability controls are owned by app.js; do not override next-run choices.
  }
  async function present(frame, ctx, deliveredAt, managerQueueMs, tag, deliveryMs) {
    const old = frames.get(frame.world);
    if (old && !isNewer(frame.seq, old.protocol.seq)) return;
    const panel = ctx.panels[frame.world];
    const canvas = canvasFor(panel, 'native-frame');
    const boundary = canvasFor(panel, 'native-boundary');
    if (!canvas || !boundary) return;
    let bitmap = null;
    const decodeStart = performance.now();
    if (frame.format === 1) {
      bitmap = await createImageBitmap(new Blob([frame.bytes], { type: 'image/jpeg' }));
    }
    const decodeMs = performance.now() - decodeStart;
    const active = context();
    if (!active || active.run !== ctx.run || !active.currentStatus?.native_observation || active.panels[frame.world] !== panel) {
      bitmap?.close();
      return;
    }
    const previous = frames.get(frame.world);
    if (previous && !isNewer(frame.seq, previous.protocol.seq)) {
      bitmap?.close();
      return;
    }
    if (canvas.width !== frame.w || canvas.height !== frame.h) {
      canvas.width = boundary.width = frame.w;
      canvas.height = boundary.height = frame.h;
    } else if (boundary.width !== frame.w || boundary.height !== frame.h) {
      boundary.width = frame.w; boundary.height = frame.h;
    }
    const stack = canvas.parentElement;
    stack.style.setProperty('--native-aspect', `${frame.w}/${frame.h}`);
    stack.style.aspectRatio = `${frame.w} / ${frame.h}`;
    const ctx2d = canvas.getContext('2d', { alpha: false });
    ctx2d.imageSmoothingEnabled = true;
    const presentStart = performance.now();
    if (bitmap) {
      ctx2d.drawImage(bitmap, 0, 0, frame.w, frame.h);
      bitmap.close();
    } else {
      ctx2d.putImageData(new ImageData(new Uint8ClampedArray(frame.bytes.buffer, frame.bytes.byteOffset, frame.bytes.byteLength), frame.w, frame.h), 0, 0);
    }
    const presentMs = performance.now() - presentStart;
    const receivedAt = performance.now();
    const value = { protocol: frame, receivedAt, deliveredAt, managerQueueMs, decodeMs, presentMs, tag, deliveryMs };
    frames.set(frame.world, value);
    const times = presentedAt.get(frame.world) || [];
    times.push(receivedAt);
    while (times.length && times[0] < receivedAt - 1000) times.shift();
    presentedAt.set(frame.world, times);
    drawBoundary(frame.world, active);
    attach(active);
    lastMetrics = value;
    const label = $('liveTick'); if (label) { label.textContent = `View tick ${frame.tick.toLocaleString()} · details ${active.last?.tick ?? 'on demand'}`; label.classList.remove('view-stale'); }
  }
  function drawBoundary(world, ctx) {
    const frame = frames.get(world), panel = ctx.panels[world], canvas = panel?.nativeBoundary;
    if (!frame || !canvas || !$('worldBoundary')?.checked || !ctx.currentStatus?.native_observation) return;
    const g = ctx.last?.grid || ctx.currentStatus?.config?.grid;
    const size = Math.min(canvas.width, canvas.height);
    if (!g || !size) return;
    const view = ctx.view, settings = ctx.nativeSettings?.(), zoom = settings?.camera?.[2] ?? Math.min(250, view.z), cellPx = size * zoom / g, worldPx = g * cellPx;
    const cx = view.x * g, cy = view.y * g;
    const left = canvas.width / 2 - cx * cellPx, top = canvas.height / 2 - cy * cellPx;
    const c = canvas.getContext('2d');
    c.clearRect(0, 0, canvas.width, canvas.height);
    c.save(); c.strokeStyle = 'rgba(240,190,110,.68)'; c.lineWidth = Math.max(1, size / 900); c.setLineDash([size / 90, size / 110]);
    for (let x = Math.floor(-left / worldPx); x <= Math.ceil((canvas.width - left) / worldPx); x++)
      for (let y = Math.floor(-top / worldPx); y <= Math.ceil((canvas.height - top) / worldPx); y++)
        c.strokeRect(left + x * worldPx, top + y * worldPx, worldPx, worldPx);
    c.restore();
  }
  function delay(ms, signal) {
    if (signal.aborted) return Promise.resolve();
    return new Promise(resolve => {
      const finish = () => { clearTimeout(timer); signal.removeEventListener('abort', finish); resolve(); };
      const timer = setTimeout(finish, ms);
      signal.addEventListener('abort', finish, { once: true });
    });
  }
  async function pollWorld(world, run, after, controller) {
    let retryMs = 250;
    try {
      while (!stopped && !document.hidden && !controller.signal.aborted) {
        const live = context();
        if (!live || live.run !== run || !live.currentStatus?.native_observation) return;
        const terminal = terminalPhases.has(live.currentStatus.phase);
        if (terminal && terminalFetched.has(world)) return;
        const started = performance.now();
        try {
          const response = await fetch(`/api/native?run=${encodeURIComponent(run)}&world=${world}&after=${encodeURIComponent(after)}&wait=${terminal ? 0 : 1}`, {
            cache: 'no-store', signal: controller.signal,
          });
          if (response.status === 204) {
            if (terminal) { terminalFetched.add(world); return; }
            after = response.headers.get('ETag') || after;
            // During engine initialization there may not be a FrameStream yet. Avoid a busy loop.
            if (performance.now() - started < 40) await delay(75, controller.signal);
            retryMs = 250;
            continue;
          }
          if (!response.ok) throw new Error(`HTTP ${response.status}`);
          const tag = response.headers.get('ETag') || after;
          const body = new Uint8Array(await response.arrayBuffer());
          const deliveredAt = performance.now();
          const protocol = window.NativeProtocol?.parse(body);
          if (!protocol || protocol.world !== world) {
            setMessage(`Rejected malformed native frame for world ${world}.`);
            after = tag;
            await delay(75, controller.signal);
            continue;
          }
          if (controller.signal.aborted) return;
          await present(protocol, live, deliveredAt, Number(response.headers.get('X-Frame-Queue-Age-Ms')) || 0, tag, deliveredAt - started);
          after = tag;
          if (terminal) { terminalFetched.add(world); return; }
          retryMs = 250;
        } catch (error) {
          if (controller.signal.aborted) return;
          if (terminal) { terminalFetched.add(world); return; }
          setMessage(`Native stream reconnecting: ${error.message}`);
          await delay(retryMs, controller.signal);
          retryMs = Math.min(retryMs * 2, 5000);
        }
      }
    } finally {
      if (loops.get(world) === controller) loops.delete(world);
    }
  }
  function ensureStreams(ctx) {
    const terminal = terminalPhases.has(ctx.currentStatus.phase);
    const native = !!ctx.currentStatus?.native_observation && (activePhases.has(ctx.currentStatus.phase) || terminal) && ctx.run;
    if (!native || document.hidden || (!terminal && ctx.currentStatus.view_mode === 'fast')) { stopLoops(); return; }
    const count = ctx.currentStatus.config?.experiment_mode === 1 ? 1 : 3;
    for (let i = 0; i < count; i++) if (!loops.has(i) && !(terminal && terminalFetched.has(i))) {
      const tag = frames.get(i)?.tag || '';
      const controller = new AbortController();
      loops.set(i, controller);
      void pollWorld(i, ctx.run, tag, controller);
    }
  }
  async function sendControl(ctx, settings) {
    const { backend, ...control } = settings;
    const response = await fetch('/api/native/control', {
      method: 'POST', cache: 'no-store',
      headers: { 'Content-Type': 'application/json', 'X-Flutter-Token': ctx.meta.token },
      body: JSON.stringify({ run: ctx.run, ...control }),
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || response.status);
    controlSequence = result.sequence;
    const start = performance.now();
    while (performance.now() - start < 2500 && context()?.run === ctx.run) {
      await new Promise(resolve => setTimeout(resolve, 75));
      const ackResponse = await fetch(`/api/native/control?run=${encodeURIComponent(ctx.run)}&sequence=${controlSequence}`, { cache: 'no-store' });
      if (ackResponse.status === 204) continue;
      const ack = await ackResponse.json();
      if (!ack.ok) throw new Error(ack.error || 'Presentation control rejected');
      return;
    }
    throw new Error('Presentation control acknowledgement timed out');
  }
  function sync() {
    const ctx = context();
    if (!ctx?.run || !ctx.currentStatus) { stopLoops(); return; }
    if (ctx.run !== boundRun) {
      stopLoops(); frames.clear(); presentedAt.clear(); terminalFetched.clear(); lastMetrics = null; lastMessage = '';
      boundRun = ctx.run; controlSignature = ''; controlSequence = 0; queuedSettings = null;
      for (const panel of ctx.panels) {
        if (panel?.nativeCanvas) { panel.nativeCanvas.width = panel.nativeCanvas.height = 1; panel.nativeCanvas.hidden = true; }
        if (panel?.nativeBoundary) panel.nativeBoundary.hidden = true;
      }
    }
    attach(ctx);
    syncViewer(ctx);
    ensureStreams(ctx);
    if (ctx.currentStatus.native_observation && activePhases.has(ctx.currentStatus.phase)) {
      const settings = ctx.nativeSettings?.();
      if (settings) {
        const signature = JSON.stringify(settings);
        if (signature !== controlSignature) {
          controlSignature = signature;
          queuedSettings = settings;
        }
        if (queuedSettings && !controlBusy && performance.now() - lastControlAt > 100) {
          const next = queuedSettings;
          queuedSettings = null;
          controlBusy = true;
          lastControlAt = performance.now();
          sendControl(ctx, next).catch(error => { controlSignature = ''; setMessage(error.message); }).finally(() => {
            controlBusy = false;
            if (queuedSettings) setTimeout(sync, 0);
          });
        }
      }
    }
    for (const [world] of frames) drawBoundary(world, ctx);
    updateStats();
  }
  function updateStats() {
    const el = $('nativeStats');
    if (!el) return;
    const state = context()?.currentStatus;
    const now = performance.now();
    for (const times of presentedAt.values()) while (times.length && times[0] < now - 1000) times.shift();
    if (!state?.native_observation) {
      el.textContent = state?.native_fallback ? 'Legacy browser renderer active (native initialization fallback)' : 'Legacy browser renderer';
      return;
    }
    if (state.view_mode === 'fast') { el.textContent = 'Compute only · image stream suspended'; return; }
    if (!lastMetrics) { el.textContent = 'Waiting for native frames'; return; }
    const f = lastMetrics.protocol;
    el.textContent = `Native ${(presentedAt.get(f.world)||[]).length} FPS · ${f.w}×${f.h} ${f.format ? 'JPEG q' + f.quality : 'RGBA'} · render ${f.render == null ? 'N/A' : f.render.toFixed(2) + ' ms'} · submit ${f.hostSubmit.toFixed(2)} · readback ${f.readback.toFixed(2)} · encode ${f.encode.toFixed(2)} · delivery ${lastMetrics.deliveryMs.toFixed(1)} ms · present ${lastMetrics.presentMs.toFixed(1)} ms · manager queue ${lastMetrics.managerQueueMs.toFixed(1)} ms · drops ${f.dropped}`;
    el.title = `World ${f.world}, image tick ${f.tick}, committed tick ${f.committed}; browser decode ${lastMetrics.decodeMs.toFixed(1)} ms; displayed ${Math.max(0, now-lastMetrics.receivedAt).toFixed(0)} ms ago. Render time is N/A unless the adapter supplies GPU timestamp queries.`;
    if (lastMessage) el.title += ` ${lastMessage}`;
  }
  async function pick(world, event, canvas) {
    const ctx = context(), value = frames.get(world);
    if (!ctx?.run || !value || !ctx.meta?.token) { setMessage('Wait for a native frame before picking.'); return; }
    const rect = canvas.getBoundingClientRect();
    const x = Math.max(0, Math.min(value.protocol.w - 1, Math.floor((event.clientX - rect.left) / rect.width * value.protocol.w)));
    const y = Math.max(0, Math.min(value.protocol.h - 1, Math.floor((event.clientY - rect.top) / rect.height * value.protocol.h)));
    try {
      const response = await fetch('/api/native/pick', {
        method: 'POST', cache: 'no-store',
        headers: { 'Content-Type': 'application/json', 'X-Flutter-Token': ctx.meta.token },
        body: JSON.stringify({ run: ctx.run, value: `${world} ${x} ${y} ${value.protocol.seq}` }),
      });
      const request = await response.json();
      if (!response.ok) throw new Error(request.error || response.status);
      const started = performance.now();
      while (performance.now() - started < 1800 && context()?.run === ctx.run) {
        await new Promise(resolve => setTimeout(resolve, 50));
        const ackResponse = await fetch(`/api/native/pick?run=${encodeURIComponent(ctx.run)}&id=${request.request_id}`, { cache: 'no-store' });
        if (ackResponse.status === 204) continue;
        const ack = await ackResponse.json();
        if (ack.error) throw new Error('Frame changed before the pick completed; click the cell again.');
        window.flutterNativeCellPicked?.(ack, world);
        return;
      }
      throw new Error('Native pick acknowledgement timed out');
    } catch (error) { setMessage(error.message); }
  }
  function frame(world) { return frames.get(world) || null; }
  document.addEventListener('visibilitychange', () => {
    if (document.hidden) { stopLoops(); sync(); }
    else sync();
  });
  window.addEventListener('pagehide', () => {
    stopped = true; stopLoops();
    if (viewerRun) {
      const ctx = context(), run = viewerRun;
      viewerRun = null; viewerPending = null;
      if (ctx?.meta?.token) fetch('/api/native/viewer', {
        method: 'POST', keepalive: true, cache: 'no-store',
        headers: { 'Content-Type': 'application/json', 'X-Flutter-Token': ctx.meta.token },
        body: JSON.stringify({ run, viewer: viewerId, active: false }),
      }).catch(() => {});
    }
  });
  window.addEventListener('pageshow', () => { stopped = false; sync(); });
  window.FlutterNative = { sync, frame, pick };
  setInterval(sync, 100);
})();
