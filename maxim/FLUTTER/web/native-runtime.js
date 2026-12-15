// Main observatory consumer for finished GPU frames. Simulation and presentation controls
// travel independently; this file never reconstructs cells or reads authoritative state.
(() => {
  const $ = id => document.getElementById(id);
  const activePhases = new Set(['starting', 'validating', 'running', 'paused', 'pausing', 'resuming']);
  const terminalPhases = new Set(['completed', 'stopped']);
  const terminalFetched = new Set();
  const frames = new Map(), loops = new Map();
  let boundRun = null, controlSignature = '', lastControlAt = 0;
  let controlSequence = 0; const presentedAt = new Map(), fetchedAt = new Map(), browserDrops = new Map();
  let controlBusy = false, queuedSettings = null;
  let lastMessage = '', stopped = false, lastStatsAt = -Infinity, legacy = null;
  const STATS_WINDOW_MS = 2000;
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
  function fitNativeImage(stack, ratio) {
    const w = stack.clientWidth, h = stack.clientHeight;
    if (!w || !h || !Number.isFinite(ratio) || ratio <= 0) return;
    const fitW = Math.max(w, h * ratio), fitH = fitW / ratio;
    const signature = `${fitW.toFixed(3)},${fitH.toFixed(3)}`;
    if (stack.dataset.nativeFit === signature) return;
    stack.dataset.nativeFit = signature;
    stack.style.setProperty('--native-fit-w', `${fitW}px`);
    stack.style.setProperty('--native-fit-h', `${fitH}px`);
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
      if (!native || i >= count) { stack.style.removeProperty('aspect-ratio'); stack.style.removeProperty('--native-aspect'); stack.style.removeProperty('--native-ratio'); stack.style.removeProperty('--native-fit-w'); stack.style.removeProperty('--native-fit-h'); delete stack.dataset.nativeFit; }
      const frame = panel.nativeCanvas;
      if (frame) {
        frame.hidden = !(native && i < count);
        const size = ctx.currentStatus?.native_presentation;
        if (native && !frames.has(i) && size?.width && size?.height) {
          stack.style.setProperty('--native-ratio', String(size.width / size.height));
          stack.style.removeProperty('aspect-ratio');
        }
        stack.classList.toggle('native-waiting', native && i < count && !frames.has(i));
        if (native && i < count && panel.c.getClientRects().length) {
          const shown = frames.get(i)?.protocol;
          fitNativeImage(stack, shown ? shown.w / shown.h : (size?.width && size?.height ? size.width / size.height : 1));
        }
      }
      const boundary = panel.nativeBoundary;
      if (boundary) boundary.hidden = !(native && i < count && $('worldBoundary')?.checked);
    }
    document.body.classList.toggle('native-observation-active', native);
    // Backend and capability controls are owned by app.js; do not override next-run choices.
  }
  async function present(frame, ctx, deliveredAt, managerQueueMs, tag, deliveryMs, signal) {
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
    if (signal?.aborted || !active || active.run !== ctx.run || !active.currentStatus?.native_observation || active.panels[frame.world] !== panel) {
      bitmap?.close();
      return;
    }
    const previous = frames.get(frame.world);
    if (previous && !isNewer(frame.seq, previous.protocol.seq)) {
      bitmap?.close();
      return;
    }
    if (canvas.width !== frame.w || canvas.height !== frame.h) {
      panel.nativeBoundarySignature = null;
      canvas.width = boundary.width = frame.w;
      canvas.height = boundary.height = frame.h;
    } else if (boundary.width !== frame.w || boundary.height !== frame.h) {
      panel.nativeBoundarySignature = null;
      boundary.width = frame.w; boundary.height = frame.h;
    }
    const stack = canvas.parentElement;
    stack.style.setProperty('--native-ratio', String(frame.w / frame.h));
    fitNativeImage(stack, frame.w / frame.h);
    stack.style.removeProperty('aspect-ratio');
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
    const { bytes: _payload, ...metadata } = frame;
    const value = { protocol: metadata, receivedAt, deliveredAt, managerQueueMs, decodeMs, presentMs, tag, deliveryMs, payloadBytes: frame.bytes.byteLength };
    frames.set(frame.world, value);
    const times = presentedAt.get(frame.world) || [];
    times.push({ at: receivedAt, bytes: value.payloadBytes });
    while (times.length && times[0].at < receivedAt - STATS_WINDOW_MS) times.shift();
    presentedAt.set(frame.world, times);
    drawBoundary(frame.world, active);
    stack.classList.remove('native-waiting');
    updateStats();
    const label = $('liveTick'); if (label) { label.textContent = `View tick ${frame.tick.toLocaleString()} · details ${active.last?.tick ?? 'on demand'}`; label.classList.remove('view-stale'); }
  }
  function drawBoundary(world, ctx) {
    const frame = frames.get(world), panel = ctx.panels[world], canvas = panel?.nativeBoundary;
    if (!frame || !canvas || !$('worldBoundary')?.checked || !ctx.currentStatus?.native_observation) { if(panel)panel.nativeBoundarySignature=null; return; }
    const g = ctx.last?.grid || ctx.currentStatus?.config?.grid;
    const size = Math.min(canvas.width, canvas.height);
    if (!g || !size) return;
    const view = ctx.view, zoom = Math.max(.5, Math.min(250, view.z)), cellPx = size * zoom / g, worldPx = g * cellPx;
    const cx = view.x * g, cy = view.y * g;
    const signature = `${canvas.width},${canvas.height},${g},${cx},${cy},${zoom}`;
    if (panel.nativeBoundarySignature === signature) return;
    panel.nativeBoundarySignature = signature;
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
    let pending = null, decoding = null, wakeSpace = null;
    function waitForSpace() {
      if (!pending || controller.signal.aborted) return Promise.resolve();
      return new Promise(resolve => {
        const wake = () => {
          controller.signal.removeEventListener('abort', wake);
          if (wakeSpace === wake) wakeSpace = null;
          resolve();
        };
        wakeSpace = wake;
        controller.signal.addEventListener('abort', wake, {once:true});
      });
    }
    function enqueue(job) {
      if (pending) browserDrops.set(world, (browserDrops.get(world) || 0) + 1);
      pending = job;
      if (decoding) return;
      // A single consumer per world. Never queue a second decode while the first
      // is running; keep only the latest independent image waiting behind it.
      decoding = (async () => {
        try {
          while (pending && !controller.signal.aborted) {
          const item = pending; pending = null; wakeSpace?.();
          try {
            await present(item.protocol, item.live, item.deliveredAt, item.queueAge, item.tag, item.deliveryMs, controller.signal);
          } catch (error) {
            if (!controller.signal.aborted) {
              browserDrops.set(world, (browserDrops.get(world) || 0) + 1);
              setMessage(`Native image rejected: ${error.message}`);
            }
          }
          }
        } finally { decoding = null; }
      })();
    }
    try {
      while (!stopped && !document.hidden && !controller.signal.aborted) {
        // Overlap fetching with the current decode, but do not pull a third
        // frame while one is already waiting. The manager's latest-only cache
        // discards obsolete frames before we pay for transfer or decoding.
        await waitForSpace();
        if (controller.signal.aborted) return;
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
            if (terminal) { await decoding; terminalFetched.add(world); return; }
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
          const arrivals = fetchedAt.get(world) || [];
          arrivals.push({at: deliveredAt, bytes: protocol.bytes.byteLength});
          while (arrivals.length && arrivals[0].at < deliveredAt - STATS_WINDOW_MS) arrivals.shift();
          fetchedAt.set(world, arrivals);
          after = tag;
          enqueue({protocol, live, deliveredAt, queueAge: Number(response.headers.get('X-Frame-Queue-Age-Ms')) || 0, tag, deliveryMs: deliveredAt - started});
          if (terminal) { await decoding; terminalFetched.add(world); return; }
          retryMs = 250;
        } catch (error) {
          if (controller.signal.aborted) return;
          if (terminal) { await decoding; terminalFetched.add(world); return; }
          setMessage(`Native stream reconnecting: ${error.message}`);
          await delay(retryMs, controller.signal);
          retryMs = Math.min(retryMs * 2, 5000);
        }
      }
    } finally {
      pending = null; wakeSpace?.();
      if (loops.get(world) === controller) loops.delete(world);
    }
  }
  function ensureStreams(ctx) {
    const terminal = terminalPhases.has(ctx.currentStatus.phase);
    const native = !!ctx.currentStatus?.native_observation && (activePhases.has(ctx.currentStatus.phase) || terminal) && ctx.run;
    if (!native || document.hidden || (!terminal && ctx.currentStatus.view_mode === 'fast')) { stopLoops(); return; }
    const count = ctx.currentStatus.config?.experiment_mode === 1 ? 1 : 3;
    const expanded = document.fullscreenElement || document.querySelector('.canvas-stack.viewport-expanded');
    const visible = i => !!ctx.panels[i]?.c.getClientRects().length && (!expanded || expanded.contains(ctx.panels[i].c));
    // Each hidden world's producer remains available, but don't decode or transfer
    // images which cannot be presented in the current layout.
    for (const [world, controller] of loops) if (!visible(world)) { controller.abort(); loops.delete(world); }
    for (let i = 0; i < count; i++) if (visible(i) && !loops.has(i) && !(terminal && terminalFetched.has(i))) {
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
      await new Promise(resolve => setTimeout(resolve, 50));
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
      stopLoops(); frames.clear(); presentedAt.clear(); fetchedAt.clear(); browserDrops.clear(); terminalFetched.clear(); legacy = null; lastMessage = ''; lastStatsAt = -Infinity;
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
        if (queuedSettings && !controlBusy && performance.now() - lastControlAt > 50) {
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
    if (ctx.currentStatus.native_observation && ctx.currentStatus.config?.grid) {
      // Camera feedback must not wait for an analytical snapshot.
      const z = Math.max(.5, Math.min(250, ctx.view.z));
      const description = `${z.toFixed(z < 10 ? 1 : 0)}×, ${Number((ctx.currentStatus.config.grid / z).toPrecision(3))} field units across short axis`;
      const info = $('viewInfo'); if (info && info.textContent !== description) info.textContent = description;
    }
    for (const [world] of frames) drawBoundary(world, ctx);
    updateStats();
  }
  function setText(el, value) { if (el && el.textContent !== value) el.textContent = value; }
  function showRows(rows) {
    const dl = $('renderRows');
    if (!dl) return;
    const keys = rows.map(r => r[0]).join('|');
    if (dl.dataset.keys !== keys) {
      dl.replaceChildren();
      for (const [name] of rows) {
        const term = document.createElement('dt'), value = document.createElement('dd');
        term.textContent = name;
        dl.append(term, value);
      }
      dl.dataset.keys = keys;
    }
    rows.forEach((row, i) => {
      const term = dl.children[2*i], value = dl.children[2*i+1];
      setText(value, row[1]);
      if (row[2]) term.title = row[2]; else term.removeAttribute('title');
    });
  }
  const ms = n => Number.isFinite(n) ? `${n.toFixed(1)} ms` : '—';
  const integer = n => Number.isFinite(n) ? n.toLocaleString() : '—';
  function visibleWorlds(ctx) {
    const count = ctx?.currentStatus?.config?.experiment_mode === 1 ? 1 : 3;
    const expanded = document.fullscreenElement || document.querySelector('.canvas-stack.viewport-expanded');
    return Array.from({length: count}, (_, i) => i).filter(i => {
      const c = ctx?.panels[i]?.c;
      return c?.getClientRects().length && (!expanded || expanded.contains(c));
    });
  }
  // Displayed-frame rate is a rolling two-second count, not browser rAF or GPU
  // throughput. Packet timings remain per-frame. All units have explicit meaning.
  function updateStats() {
    const now = performance.now();
    if (now - lastStatsAt < 250) return;
    lastStatsAt = now;
    const el = $('nativeStats'), ctx = context(), state = ctx?.currentStatus;
    if (!el) return;
    for (const samples of [presentedAt, fetchedAt]) for (const times of samples.values()) while (times.length && times[0].at < now - STATS_WINDOW_MS) times.shift();
    const liveTick = $('liveTick');
    if (liveTick) liveTick.hidden = !!state?.native_observation;
    if (!state?.native_observation) {
      setText(el, state?.native_fallback ? 'Browser fallback' : (legacy?.kind || 'Browser'));
      el.title = state?.native_fallback ? 'Native initialization failed; browser renderer active.' : '';
      showRows([
        ['FPS / cap', `${legacy ? legacy.fps.toFixed(0) : '—'} / ${$('redrawCap')?.value || '—'}`, 'Actual browser particle redraws per second / requested limit.'],
        ['Live samples', legacy ? `${legacy.liveHz.toFixed(1)} Hz` : '—'],
        ['Draw CPU', ms(legacy?.cpuMs), 'Mean browser CPU time per particle redraw; not GPU timing.'],
      ]);
      return;
    }
    const worlds = visibleWorlds(ctx), world = worlds.find(i => frames.has(i)) ?? worlds[0];
    const target = Number(state.native_presentation?.fps || $('nativeFps')?.value || 0);
    const phase = state.view_mode === 'fast' ? 'Suspended' : state.phase === 'paused' ? 'Paused' : !activePhases.has(state.phase) ? 'Stopped' : document.hidden ? 'Hidden' : 'Native GPU';
    const name = worlds.length > 1 && world != null ? `${phase} · ${'ABC'[world]}` : phase;
    const sample = frames.get(world);
    setText(el, sample ? name : (phase === 'Native GPU' ? 'Waiting' : phase));
    el.title = lastMessage || 'Native GPU image stream';
    const times = presentedAt.get(world) || [];
    const rate = times.length * 1000 / STATS_WINDOW_MS;
    const fps = `${sample ? rate.toFixed(1) : '—'} / ${target || '—'}`;
    const rows = [['FPS / cap', fps, 'Canvas presentations per second over the last two seconds / requested presentation FPS. Not monitor refresh rate.']];
    if (worlds.length > 1) rows.push(['A/B/C FPS', worlds.map(i => `${'ABC'[i]} ${( (presentedAt.get(i)?.length || 0)*1000/STATS_WINDOW_MS).toFixed(0)}`).join(' · '), 'Visible worlds only; other rows describe the world shown in the header.']);
    if (!sample) { showRows(rows); return; }
    const f = sample.protocol;
    const arrivals = fetchedAt.get(world) || [];
    const payloadRate = arrivals.reduce((sum, item) => sum + item.bytes, 0) * 1000 / STATS_WINDOW_MS / 1e6;
    // Target LOD is derived from manager-accepted controls, not guessed from
    // the image colors. A queued frame may still use the preceding camera.
    const settings = state.native_presentation, config = state.config;
    if (settings?.optical_style === 'flutter' && config?.grid && settings.camera) {
      const spacing = Math.max(.25, Math.min(4, config.grid / Math.sqrt(Math.max(1, config.initial || config.capacity || 1))));
      const radius = Math.min(Math.max(.5, spacing*1.6), settings.max_border_radius ?? 2.5);
      const footprint = Math.min(spacing, 2*radius) * Math.min(settings.width || f.w, settings.height || f.h) * settings.camera[2] / config.grid;
      const lod = settings.optics?.[0] === 0 || footprint <= 8 ? 'Points' : footprint < 18 ? 'Exterior fade' : footprint <= 20 ? 'Exterior' : footprint < 32 ? 'Contact fade' : 'Contacts';
      rows.push(['LOD target', lod, `${footprint.toFixed(1)} px reference footprint; accepted presentation settings, not frame metadata.`]);
    }
    rows.push(
      ['Image', `${f.w} × ${f.h}`],
      ['Codec', f.format ? `JPEG ${f.quality}` : 'RGBA'],
      ['Payload', `${(sample.payloadBytes/1024).toFixed(0)} KiB`],
      ['Receive', `${(arrivals.length*1000/STATS_WINDOW_MS).toFixed(1)} FPS`, 'Valid frames received before browser-side decode.'],
      ['Throughput', `${payloadRate.toFixed(2)} MB/s`, 'Received image payload including locally skipped frames; excludes HTTP overhead.'],
      ['GPU render', ms(f.render), 'GPU timestamp span from native projection through composite; excludes simulation live packing and image copy.'],
      ['Submit CPU', ms(f.hostSubmit)],
      ['Readback', ms(f.readback)],
      ['Encode', ms(f.encode)],
      ['HTTP poll', ms(sample.deliveryMs), 'Includes time waiting for a frame, not network latency alone.'],
      ['Queue age', ms(sample.managerQueueMs)],
      ['Decode', ms(sample.decodeMs)],
      ['Canvas CPU', ms(sample.presentMs), 'Canvas upload/draw call time, not compositor timing.'],
      ['Last image', `${Math.max(0,now-sample.receivedAt).toFixed(0)} ms ago`, 'Time since local presentation, not end-to-end frame latency.'],
      ['Drops', `${integer(f.dropped)} / ${browserDrops.get(world) || 0}`, 'Producer drops / browser skips or decode errors (not manager cache skips).'],
      ['Image tick', integer(f.tick)],
      ['Commit tick', integer(f.committed)],
      ['Details tick', ctx.last ? integer(ctx.last.tick) : 'On demand'],
    );
    showRows(rows);
  }
  function legacyStats(value) { legacy = value; updateStats(); }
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
  window.FlutterNative = { sync, frame, pick, legacyStats };
  setInterval(sync, 50);
})();
