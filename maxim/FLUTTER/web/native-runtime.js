// Main observatory consumer for finished GPU frames. Simulation and presentation controls
// travel independently; this file never reconstructs cells or reads authoritative state.
(() => {
  const $ = id => document.getElementById(id);
  const activePhases = new Set(['starting', 'validating', 'running', 'paused', 'pausing', 'resuming']);
  const terminalPhases = new Set(['completed', 'stopped']);
  const terminalFetched = new Set();
  const frames = new Map(), loops = new Map();
  let boundRun = null, controlSignature = '', lastControlAt = 0;
  let controlSequence = 0; const presentedAt = new Map(), fetchedAt = new Map(), browserDrops = new Map(), streamResyncs = new Map();
  let controlBusy = false, queuedSettings = null, pendingAck = null, ackBusy = false;
  const CONTROL_SEND_INTERVAL_MS=8;
  let lastMessage = '', stopped = false, lastStatsAt = -Infinity, legacy = null;
  const STATS_WINDOW_MS = 2000, TIMING_WINDOW_MS = 5000;
  // Fixed-size numeric history, no frame/payload retention. 512 samples covers
  // five seconds at the maximum native presentation rate (60 FPS) with headroom.
  const TIMING_CAP = 512, timings = new Map();
  const skipCounts=new Map();
  const PAN_TRACE_CAP=2048;
  function recordPanTrace(bucket,event){
    const state=window.__flutterRenderDiag,items=state?.[bucket];
    if(!state?.active||!Array.isArray(items))return;
    items.push({at:performance.now(),...event});
    if(items.length>PAN_TRACE_CAP)items.splice(0,items.length-PAN_TRACE_CAP);
  }
  function cameraForView(ctx){
    const view=ctx?.view,grid=ctx?.currentStatus?.config?.grid||ctx?.last?.grid;
    return view&&grid?[view.x*grid,view.y*grid,view.z]:null;
  }
  function recentSkips(world,now){
    return (skipCounts.get(world)?.at||[]).filter(t=>t>=now-STATS_WINDOW_MS).length;
  }
  function skipped(world,reason){
    const counts=skipCounts.get(world)||{ready:0,gpu:0,image:0,at:[]};
    counts.at.push(performance.now());if(counts.at.length>512)counts.at.shift();
    counts[reason]++;skipCounts.set(world,counts);
    browserDrops.set(world,(browserDrops.get(world)||0)+1);
  }
  class TimingRing {
    constructor() { this.at=new Float64Array(TIMING_CAP); this.v=new Float32Array(TIMING_CAP); this.next=0; this.count=0; }
    add(at,v) {
      if (!Number.isFinite(v) || v<0) return;
      this.at[this.next]=at; this.v[this.next]=v;
      this.next=(this.next+1)%TIMING_CAP; this.count=Math.min(this.count+1,TIMING_CAP);
    }
    summary(now) {
      const values=[];
      for(let i=0;i<this.count;i++) if(this.at[i]>=now-TIMING_WINDOW_MS) values.push(this.v[i]);
      if(!values.length)return null;
      values.sort((a,b)=>a-b);
      const at=p=>+values[Math.ceil(values.length*p)-1].toFixed(2);
      return {samples:values.length,min:+values[0].toFixed(2),p50:at(.5),p95:at(.95),max:at(1)};
    }
    range(now) {
      let min=Infinity,max=-Infinity,latest=null;
      for(let i=0;i<this.count;i++) {
        const j=(this.next-1-i+TIMING_CAP)%TIMING_CAP;
        if(this.at[j]<now-TIMING_WINDOW_MS)break;
        const v=this.v[j]; if(latest===null)latest=v;
        min=Math.min(min,v);max=Math.max(max,v);
      }
      return latest===null?null:[latest,min,max];
    }
  }
  function timingState(frame) {
    const key=`${frame.format}/${frame.w}/${frame.h}/${frame.quality}`;
    let state=timings.get(frame.world);
    if(!state || state.key!==key) { state={key,rings:Object.create(null)};timings.set(frame.world,state); }
    return state;
  }
  function recordTiming(state,name,at,v) { (state.rings[name] ||= new TimingRing()).add(at,v); }
  function recordArrival(frame,at,wait,age,cached=false,wire=null) {
    const state=timingState(frame);
    recordTiming(state,'render',at,frame.render);recordTiming(state,'submit',at,frame.hostSubmit);
    recordTiming(state,'readback',at,frame.readback);recordTiming(state,'encode',at,frame.encode);
    recordTiming(state,'wait',at,wait);recordTiming(state,cached?'cache':'age',at,age);recordTiming(state,'wire',at,wire);
    return state;
  }
  function timingText(state,name,now) {
    const r=state?.rings[name]?.range(now);
    return r?`${r[0].toFixed(1)} (${r[1].toFixed(1)}–${r[2].toFixed(1)})`:'—';
  }
  const videoFormats = new Set(['av1','h264']);
  const diagnosticFormat = new URLSearchParams(location.search).get('stream');
  let workerDisabled=false, workerFailure="", videoTransportUnavailable=false;
  const videoRecovery=new Map();
  const fault=(stage,message)=>Object.assign(new Error(String(message?.message||message)),{stage});
  let videoCandidates = [], videoFailures = new Set(), videoProbe = null, videoFailure = '', videoReady=false;
  const browserChecks = {}; let hardwareSignature='';
  function preferredFormat() {
    if (diagnosticFormat === 'rgba' || diagnosticFormat === 'jpeg') return diagnosticFormat;
    if ($('streamPreference')?.value === 'jpeg' || videoTransportUnavailable) return 'jpeg';
    return videoCandidates.find(c=>!videoFailures.has(c)) || 'jpeg';
  }
  function prepareVideo(meta) {
    if (videoProbe || !meta) return videoProbe;
    videoProbe = (async()=>{
      if (!meta.native_video) return;
      if (Object.keys(meta.native_video).length && meta.native_decode_worker===1 && diagnosticFormat!=='rgba' && diagnosticFormat!=='jpeg' && new URLSearchParams(location.search).get('present')!=='2d') void window.FlutterPresenter?.prepareGPU();
      if (!window.VideoDecoder || !window.EncodedVideoChunk) { browserChecks.av1=browserChecks.h264='WebCodecs unavailable'; return; }
      for (const [name,codec] of [['h264','avc1.640033'],['av1','av01.0.08M.08']]) {
        if (!meta.native_video[name]) continue;
        try {
          const testedCodec=meta.video_hardware?.checks?.[meta.native_video[name]]?.codec||codec;
          const config={codec:testedCodec,hardwareAcceleration:'prefer-hardware',optimizeForLatency:true};
          if ((await VideoDecoder.isConfigSupported(config)).supported) { videoCandidates.push(name); browserChecks[name]='Supported (hardware preferred)'; }
          else browserChecks[name]='Browser codec unsupported';
        } catch(e) { browserChecks[name]=e.message||'Browser probe failed'; }
      }
    })().finally(()=>{videoReady=true;sync();});
    return videoProbe;
  }
  function rejectVideo(mode,error) {
    videoFailures.add(mode); videoFailure = `${mode.toUpperCase()}: ${error.message || error}`;
    setMessage(`Video fallback · ${videoFailure}`);
    controlSignature=''; queuedSettings=null;
    setTimeout(sync,0);
  }
  let simSample = null, simRate = null, simSampleAt = -Infinity;
  function simTps(state, now) {
    const t = state?.telemetry;
    if (t && Number.isInteger(t.tick) && Number.isFinite(t.active_seconds)) {
      if (!simSample || t.tick !== simSample.tick || t.active_seconds !== simSample.active_seconds) {
        const elapsed = t.active_seconds - (simSample?.active_seconds ?? t.active_seconds);
        const delta = t.tick - (simSample?.tick ?? t.tick);
        simRate = elapsed > 0 && delta >= 0 ? delta / elapsed : null;
        simSample = t; simSampleAt = now;
      }
    }
    if (state?.phase === 'paused') return '0 (paused)';
    if (state?.phase !== 'running') return '—';
    return Number.isFinite(simRate) && now - simSampleAt <= 3500 ? simRate.toFixed(1) : '—';
  }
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
  // The input mapping must use the unwarped viewport, not the transformed image.
  function inputRect(canvas) {
    const stack = canvas.parentElement;
    const r = stack.getBoundingClientRect();
    const width = canvas.offsetWidth || r.width, height = canvas.offsetHeight || r.height;
    return {left:r.left+(r.width-width)/2, top:r.top+(r.height-height)/2, width, height};
  }
  function frameGeometry(canvas,protocol,view,grid,now,receivedAt){
    if(!canvas||!protocol?.camera||!view||!(grid>0))return null;
    const viewport=inputRect(canvas),rect=canvas.getBoundingClientRect();
    const overlapW=Math.max(0,Math.min(rect.right,viewport.left+viewport.width)-Math.max(rect.left,viewport.left));
    const overlapH=Math.max(0,Math.min(rect.bottom,viewport.top+viewport.height)-Math.max(rect.top,viewport.top));
    const area=Math.max(1,viewport.width*viewport.height),warp=window.NativeProtocol?.reproject(protocol.camera,[view.x*grid,view.y*grid,view.z],grid,Math.min(viewport.width,viewport.height));
    return {
      viewCamera:[view.x*grid,view.y*grid,view.z],sourceCamera:[...protocol.camera],
      sourceOffsetPx:warp?Math.hypot(warp.x,warp.y):null,warpScale:warp?.scale??null,
      uncoveredFraction:Math.max(0,Math.min(1,1-(overlapW*overlapH)/area)),
      frameAgeMs:Number.isFinite(receivedAt)?Math.max(0,now-receivedAt):null,
    };
  }
  function applyCamera(world, ctx) {
    const panel = ctx.panels[world], canvas = panel?.nativeCanvas;
    const frame = frames.get(world)?.protocol;
    if (!canvas || !frame) return;
    const grid = ctx.currentStatus?.config?.grid || ctx.last?.grid;
    const v = ctx.view, fit = canvas.parentElement.dataset.nativeFit;
    const cache = panel.nativeWarp ||= {};
    const camera=frame.camera;
    if (cache.cx===camera?.[0] && cache.cy===camera?.[1] && cache.cz===camera?.[2] && cache.grid===grid && cache.fit===fit
        && cache.x===v.x && cache.y===v.y && cache.z===v.z) return;
    cache.cx=camera?.[0];cache.cy=camera?.[1];cache.cz=camera?.[2];cache.grid=grid;cache.fit=fit;
    cache.x = v.x; cache.y = v.y; cache.z = v.z;
    const warp = window.NativeProtocol?.reproject(frame.camera, [v.x*grid,v.y*grid,v.z],grid,Math.min(canvas.offsetWidth,canvas.offsetHeight));
    // The CSS translate(-50%,-50%) centers the source. Translation is in display
    // pixels and scale acts about its center. No accumulated transform or motion guess.
    const transform = warp ? `translate(-50%, -50%) translate(${warp.x}px, ${warp.y}px) scale(${warp.scale})` : '';
    if (canvas.style.transform !== transform) {
      canvas.style.transform = transform;
      recordPanTrace('transforms',{phase:'css-transform-set',view:[v.x,v.y,v.z],targetCamera:cameraForView(ctx),
        sourceCamera:camera?[...camera]:null,frameSeq:frame.seq,frameTick:frame.tick,
        warp:warp?{x:warp.x,y:warp.y,scale:warp.scale}:null});
    }
  }
  function cameraFrame() {
    const ctx = context();
    if (!ctx?.currentStatus?.native_observation || ctx.run !== boundRun || document.hidden) return;
    for (const [world] of frames) { applyCamera(world,ctx); drawBoundary(world,ctx); }
  }
  function nextRefresh(signal) {
    return new Promise(resolve => {
      if (signal?.aborted) { resolve(); return; }
      const finish = () => { cancelAnimationFrame(id); signal?.removeEventListener('abort',finish); resolve(); };
      const id = requestAnimationFrame(finish);
      signal?.addEventListener('abort',finish,{once:true});
    });
  }
  function decoderPathFor(world){return loops.get(world)?.decoderPath||'Main thread';}
  async function present(frame, ctx, deliveredAt, managerQueueMs, tag, deliveryMs, signal, decoded=null, decodedMs=null, atRefresh=false, timing=null, decodedAt=null) {
    const old = frames.get(frame.world);
    if (old && !isNewer(frame.seq, old.protocol.seq)) { decoded?.close(); return; }
    const panel = ctx.panels[frame.world];
    let canvas = canvasFor(panel, 'native-frame');
    const boundary = canvasFor(panel, 'native-boundary');
    if (!canvas || !boundary) { decoded?.close(); return; }
    let bitmap = decoded;
    const decodeStart = performance.now();
    if (frame.format === 1) {
      bitmap = await createImageBitmap(new Blob([frame.bytes], { type: 'image/jpeg' }));
    }
    const decodeMs = decodedMs ?? (performance.now() - decodeStart);
    const readyAt = decodedAt ?? performance.now();
    if (timing && decodedMs===null && frame.format===1) recordTiming(timing,'decode',readyAt,decodeMs);
    if (!atRefresh) await nextRefresh(signal);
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
    const ratio = String(frame.w / frame.h);
    if (stack.style.getPropertyValue('--native-ratio') !== ratio) stack.style.setProperty('--native-ratio', ratio);
    if (!stack.dataset.nativeFit || !previous || previous.protocol.w*frame.h!==frame.w*previous.protocol.h) fitNativeImage(stack, frame.w / frame.h);
    if (stack.style.aspectRatio) stack.style.removeProperty('aspect-ratio');
    const presentStart = performance.now();
    if(timing) recordTiming(timing,'ready',presentStart,presentStart-readyAt);
    const presenter=window.FlutterPresenter;
    const wantGPU=!!frame.video && presenter?.available(bitmap);
    // Latest-only display policy: don't build a third GPU command backlog.
    // Terminal frames must still be displayed (Canvas2D fallback if busy).
    const busy=wantGPU && presenter.busy();
    if(busy && !terminalPhases.has(active.currentStatus.phase)) {
      bitmap.close();skipped(frame.world,'gpu');return;
    }
    let path='Canvas2D';
    function replaceCanvas(next){
      if(panel.nativePresentationPath==='WebGPU')canvas.getContext('webgpu')?.unconfigure();
      canvas.replaceWith(next);canvas=next;panel.nativeCanvas=next;
      panel.nativeContext2d=null;panel.nativeWarp=null;
    }
    try {
      if(wantGPU && !busy){
        const candidate=panel.nativePresentationPath==='WebGPU'?canvas:canvas.cloneNode(false);
        if(presenter.draw(candidate,bitmap)){
          if(candidate!==canvas)replaceCanvas(candidate);path='WebGPU';
        }
      }
      if(path==='Canvas2D'){
        // A canvas cannot change context type. Only replace on backend change.
        if(panel.nativePresentationPath==='WebGPU')replaceCanvas(canvas.cloneNode(false));
        const ctx2d=panel.nativeContext2d ||= canvas.getContext('2d',{alpha:false});
        if(bitmap)ctx2d.drawImage(bitmap,0,0,frame.w,frame.h);
        else ctx2d.putImageData(new ImageData(new Uint8ClampedArray(frame.bytes.buffer,frame.bytes.byteOffset,frame.bytes.byteLength),frame.w,frame.h),0,0);
      }
    } finally {bitmap?.close();}
    panel.nativePresentationPath=path;
    const presentMs = performance.now() - presentStart;
    const receivedAt = performance.now();
    if(timing) {
      recordTiming(timing,'canvas',receivedAt,presentMs);
    }
    const { bytes: _payload, ...metadata } = frame;
    const value = { protocol: metadata, receivedAt, deliveredAt, managerQueueMs, decodeMs, presentMs, tag, deliveryMs, payloadBytes: frame.bytes.byteLength, timing, presenter:path, decoder:frame.video?decoderPathFor(frame.world):'—' };
    frames.set(frame.world, value);
    applyCamera(frame.world, active);
    const geometry=frameGeometry(canvas,metadata,active.view,active.currentStatus?.config?.grid,receivedAt,receivedAt);
    recordPanTrace('frames',{phase:'presented',seq:metadata.seq,tick:metadata.tick,sourceCamera:geometry?.sourceCamera||null,
      viewCamera:geometry?.viewCamera||null,sourceOffsetPx:geometry?.sourceOffsetPx??null,warpScale:geometry?.warpScale??null,
      uncoveredFraction:geometry?.uncoveredFraction??null,receivedAt,deliveredAt,decodedAt:readyAt,decodeMs,
      readyWaitMs:presentStart-readyAt,presentMs});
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
      if (pending) skipped(world,'image');
      pending = job;
      if (decoding) return;
      // A single consumer per world. Never queue a second decode while the first
      // is running; keep only the latest independent image waiting behind it.
      decoding = (async () => {
        try {
          while (pending && !controller.signal.aborted) {
          const item = pending; pending = null; wakeSpace?.();
          try {
            await present(item.protocol, item.live, item.deliveredAt, item.queueAge, item.tag, item.deliveryMs, controller.signal,null,null,false,item.timing);
          } catch (error) {
            if (!controller.signal.aborted) {
              skipped(world,'image');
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
          const queueAge=Number(response.headers.get('X-Frame-Queue-Age-Ms'))||0, deliveryMs=deliveredAt-started;
          const timing=recordArrival(protocol,deliveredAt,deliveryMs,queueAge);
          enqueue({protocol,live,deliveredAt,queueAge,tag,deliveryMs,timing});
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
  // Inter-frame access units must be decoded in order. Only decoded display frames
  // can be coalesced safely. Each stream owns one decoder, a bounded metadata map,
  // and a two-frame ready queue. The queue absorbs short decoder bursts while
  // staying bounded to one refresh of presentation latency. A missing GOP starts at a fresh keyframe.
  async function pollVideo(world, run, mode, controller) {
    const signal=controller.signal;
    let decoder=null, epoch=null, index=0, codec=null, dims='', after='', error=null;
    let pending=[], raf=0, lastProgress=performance.now(), gotFrame=false, lastPhase=null;
    let usingWorker=false,retry=false,retryDelay=0;
    const recoveryKey=`${world}:${mode}`;
    let requestRecovery=videoRecovery.has(`${recoveryKey}:encoder`);
    function recover(stage,reason){
      // A transport retry never blacklists a decoder. Keep retry state bounded per world/codec.
      const now=performance.now(), key=`${recoveryKey}:${stage}`, previous=videoRecovery.get(key);
      const count=previous&&now-previous.at<15000?previous.count+1:1;
      videoRecovery.set(key,{count,at:now});
      browserChecks[`${mode} ${stage}`]=String(reason.message||reason);
      return count;
    }
    const jobs=new Map();
    let wakeDecoder=null;
    const notifyDecoder=()=>wakeDecoder?.();
    function waitForDecoder() {
      if(signal.aborted)return Promise.resolve();
      return new Promise(resolve=>{
        const wake=()=>{clearTimeout(timer);signal.removeEventListener('abort',wake);if(wakeDecoder===wake)wakeDecoder=null;resolve();};
        const timer=setTimeout(wake,Math.max(1,2000-(performance.now()-lastProgress)));
        wakeDecoder=wake;signal.addEventListener('abort',wake,{once:true});
      });
    }
    let lastResync=-Infinity;
    const timed=context()?.meta?.native_stream_timing===2;
    // Bound both the headers and long-poll body. A successful stream owns its
    // own per-record deadline after headers arrive.
    async function request(url,stream=false){
      const attempt=new AbortController(),abort=()=>attempt.abort();
      signal.addEventListener('abort',abort,{once:true});
      const timer=setTimeout(abort,5000);
      try {
        const response=await fetch(url,{cache:'no-store',signal:attempt.signal});
        if(stream || response.status===204)return {response};
        return {response,data:await response.arrayBuffer()};
      } finally {
        clearTimeout(timer);signal.removeEventListener('abort',abort);
      }
    }
    let streamReader=null, useStream=context()?.meta?.native_stream_version===1 && !videoRecovery.has(`${recoveryKey}:transport`), reconnects=0;
    controller.delivery='Long poll';
    const closeStream=()=>{streamReader?.close();streamReader=null;};
    const closeDecoder=()=>{
      const old=decoder; decoder=null; notifyDecoder();
      if(old && old.state!=='closed') old.close();
      jobs.clear();
      if(raf) cancelAnimationFrame(raf); raf=0;
      for(const item of pending)item.image.close();
      pending.length=0;
      controller.readyQueueDepth=0;
    };
    function presentNext() {
      raf=0;
      const item=pending.shift();
      controller.readyQueueDepth=pending.length;
      if(item)recordPanTrace('frames',{phase:'ready-dequeue',seq:item.protocol.seq,queueDepth:pending.length});
      if(!item)return;
      if(signal.aborted)item.image.close();
      else present(item.protocol,item.live,item.deliveredAt,item.queueAge,item.tag,item.deliveryMs,signal,item.image,item.decodeMs,true,item.timing,item.decodedAt)
        .catch(e=>{try{item.image.close();}catch{}error=fault('presentation',e);notifyDecoder();});
      if(pending.length&&!raf)raf=requestAnimationFrame(presentNext);
    }
    function queueReady(item) {
      let dropped=false;
      if(pending.length>=2){pending.shift().image.close();skipped(world,'ready');dropped=true;}
      pending.push(item);
      controller.readyQueueDepth=pending.length;
      recordPanTrace('frames',{phase:'ready-enqueue',seq:item.protocol.seq,tick:item.protocol.tick,queueDepth:pending.length,dropped});
      if(!raf)raf=requestAnimationFrame(presentNext);
    }
    signal.addEventListener('abort',closeStream,{once:true});
    signal.addEventListener('abort',closeDecoder,{once:true});
    function open(frame) {
      closeDecoder();
      const v=frame.video;
      if (!v.key) throw fault('transport','Missing video random-access frame');
      epoch=v.epoch; index=v.index-1; codec=v.codec; dims=`${frame.w}x${frame.h}`;
      const callbacks={
        output:(image,workerReadyAt)=>{
          if(signal.aborted || decoder!==d) {image.close();return;}
          const job=jobs.get(image.timestamp); jobs.delete(image.timestamp);
          if(!job) {image.close();error=fault('decoder','Unmatched decoded frame');notifyDecoder();return;}
          gotFrame=true;lastProgress=performance.now();
          videoRecovery.delete(`${recoveryKey}:transport`);
          const decodeMs=lastProgress-job.decodeStart;
          recordTiming(job.timing,'decode',lastProgress,decodeMs);
          if(Number.isFinite(workerReadyAt))recordTiming(job.timing,'handoff',lastProgress,Math.max(0,lastProgress+performance.timeOrigin-workerReadyAt));
          notifyDecoder();
          queueReady({...job,image,decodeMs,decodedAt:lastProgress});
        },
        error:e=>{if(decoder===d&&!signal.aborted){error=fault('decoder',e);notifyDecoder();}}
      };
      usingWorker=!workerDisabled && context()?.meta?.native_decode_worker===1 && typeof Worker==='function' && !!window.FlutterPresenter && new URLSearchParams(location.search).get('decode')!=='main';
      let d;
      try {
        d=usingWorker?new window.FlutterPresenter.WorkerDecoder(callbacks):new VideoDecoder(callbacks);
        controller.decoderPath=usingWorker?'Worker':'Main thread';
        decoder=d;
        d.addEventListener?.('dequeue',notifyDecoder);
        d.configure({codec,codedWidth:frame.w,codedHeight:frame.h,hardwareAcceleration:'prefer-hardware',optimizeForLatency:true});
      } catch(e){throw fault('decoder',e);}
    }
    try {
      while (!stopped && !signal.aborted && !document.hidden) {
        if(error) throw error;
        const live=context();
        if(!live || live.run!==run || !live.currentStatus?.native_observation)return;
        const terminal=terminalPhases.has(live.currentStatus.phase);
        if(lastPhase!==live.currentStatus.phase){lastPhase=live.currentStatus.phase;if(!jobs.size)lastProgress=performance.now();}
        if(jobs.size>=4 || (decoder?.decodeQueueSize||0)>=3) {
          if(performance.now()-lastProgress>2000)throw fault('decoder','Decoder has outstanding frames but no output');
          await waitForDecoder();continue;
        }
        const started=performance.now();
        let record=null,tag='',queueAge=0,body=null,done=false,idle=false,cached=false,sentMs=0;
        if(useStream) {
          try {
            if(!streamReader) {
              const {response}=await request(`/api/native/stream?run=${encodeURIComponent(run)}&world=${world}&mode=${mode}&after=${encodeURIComponent(after)}${requestRecovery&&!after?'&recover=1':''}${timed?'&timing=2':''}`,true);
              if(signal.aborted){response.body?.cancel().catch(()=>{});return;}
              if(response.status===204)idle=true;
              else if(!response.ok || !response.body)throw Error(`Stream HTTP ${response.status}`);
              else {streamReader=new window.NativeProtocol.VideoStreamReader(response.body,timed);controller.delivery='HTTP stream';}
            }
            if(streamReader){
              let timer;try{record=await Promise.race([streamReader.next(),new Promise((_,reject)=>{timer=setTimeout(()=>reject(Error('No stream record for 5 seconds')),5000);})]);}finally{clearTimeout(timer);}
            }
            if(record?.eof){closeStream();if(++reconnects>2){useStream=false;controller.delivery='Long poll';}await delay(20,signal);continue;}
            if(record?.data){reconnects=0;body=record.data;queueAge=record.queueAge;cached=!!record.cached;sentMs=record.sentMs;}
            else if(record?.terminal)done=true;
            else if(!record?.error)idle=true;
          } catch(e) {
            closeStream();if(signal.aborted)return;
            // A transport failure is not a codec failure. Continue from the
            // last decoded input cursor via the existing bounded long-poll path.
            browserChecks[`${mode} transport`]=`HTTP stream failed: ${e.message||e}; trying long poll`;
            useStream=false;controller.delivery='Long poll';continue;
          }
          if(record?.error)throw fault('encoder',record.error);
        } else {
          const {response,data}=await request(`/api/native?run=${encodeURIComponent(run)}&world=${world}&video=1&after=${encodeURIComponent(after)}&wait=${terminal?0:1}${requestRecovery&&!after?'&recover=1':''}`);
          if(response.status===204){done=terminal;idle=!terminal;}
          else {
            if(!response.ok){let reason=`HTTP ${response.status}`,stage='transport';try{const detail=JSON.parse(new TextDecoder().decode(data));reason=detail.error||reason;if(detail.stage==='encoder')stage='encoder';}catch{}throw fault(stage,reason);}
            tag=response.headers.get('ETag')||'';
            body=new Uint8Array(data);
            cached=response.headers.get('X-Frame-Cached')==='1';
            sentMs=Number(response.headers.get('X-Frame-Sent-Ms'));
            queueAge=Number(response.headers.get('X-Frame-Queue-Age-Ms'))||0;
          }
        }
        if(signal.aborted)return;
        if(done){
          if(decoder && decoder.state==='configured') await Promise.race([decoder.flush(),delay(2000,signal).then(()=>{throw fault('decoder','Final video flush timed out');})]);
          if(error)throw error;
          if(!gotFrame && !frames.has(world))throw fault('encoder','No final video frame available');
          await nextRefresh(signal);
          if(error)throw error;
          if(!signal.aborted && context()?.run===run)terminalFetched.add(world);
          return;
        }
        if(idle){
          const elapsed=performance.now()-lastProgress;
          if(jobs.size && elapsed>2000)throw fault('decoder','Decoder has outstanding frames but no output');
          // A paused/static world or startup may legitimately produce no access units.
          // Running worlds with no fresh access units need transport recovery.
          if(live.currentStatus.phase==='running' && elapsed>6000)throw fault('transport','No video access units received');
          if(performance.now()-started<40)await delay(50,signal);
          continue;
        }
        requestRecovery=false;
        const protocol=window.NativeProtocol?.parse(body);
        const deliveredAt=performance.now();
        if(signal.aborted)return;
        if(!protocol?.video || protocol.world!==world || protocol.format!==(mode==='av1'?2:3))throw fault('transport','Invalid video packet');
        const expectedTag=`v${protocol.video.epoch}:${protocol.video.index}`;
        if(tag && tag!==expectedTag)throw fault('transport','Invalid video cursor');
        tag=expectedTag;
        const v=protocol.video;
        // Cache replay can be arbitrarily old after pause or tab reactivation.
        // Distinguish it from a slow socket or a blocked JS event loop.
        const wire=sentMs?Math.max(0,Date.now()-sentMs):null;
        const stale=(!cached && queueAge>500) || (wire>500 && wire<60000);
        if(useStream && gotFrame && live.currentStatus.phase==='running' && stale && deliveredAt-lastResync>1500) {
          lastResync=deliveredAt;
          streamResyncs.set(world,(streamResyncs.get(world)||0)+1);
          recordArrival(protocol,deliveredAt,deliveredAt-started,queueAge,cached,wire);
          closeStream();closeDecoder();after='';lastProgress=deliveredAt;
          continue;
        }
        if(!decoder || epoch!==v.epoch || index+1!==v.index || codec!==v.codec || dims!==`${protocol.w}x${protocol.h}`)open(protocol);
        const arrivals=fetchedAt.get(world)||[];arrivals.push({at:deliveredAt,bytes:protocol.bytes.byteLength});
        while(arrivals.length&&arrivals[0].at<deliveredAt-STATS_WINDOW_MS)arrivals.shift();fetchedAt.set(world,arrivals);
        if(!jobs.size)lastProgress=performance.now();
        const deliveryMs=deliveredAt-started, timing=recordArrival(protocol,deliveredAt,deliveryMs,queueAge,cached,wire);
        jobs.set(v.index,{protocol,live,deliveredAt,queueAge,tag,deliveryMs,timing,decodeStart:performance.now()});
        try {
          if(usingWorker)decoder.decodeBytes(v.key,v.index,protocol.bytes);
          else decoder.decode(new EncodedVideoChunk({type:v.key?'key':'delta',timestamp:v.index,data:protocol.bytes}));
        } catch(e){throw fault('decoder',e);}
        index=v.index;after=tag;
      }
    } catch(e) {
      if(!signal.aborted && context()?.run===run && preferredFormat()===mode){
        const stage=e.stage||'transport', count=recover(stage,e);
        if(stage==='decoder' && usingWorker){
          workerDisabled=true;workerFailure=String(e.message||e);retry=true;
          setMessage(`Decoder worker fallback: ${workerFailure}`);
        } else if(stage==='transport' && !terminalPhases.has(context()?.currentStatus?.phase)){
          if(count>=3){
            // Both the persistent route and long-poll recovery failed. Preserve the
            // codec qualification result; use JPEG for this run, not a false codec blacklist.
            videoTransportUnavailable=true;videoFailure=`Transport: ${e.message||e}`;
            controlSignature='';queuedSettings=null;setMessage(`Video fallback · ${videoFailure}`);setTimeout(sync,0);
          }else{retry=true;retryDelay=Math.min(2000,100*2**Math.min(count-1,5));setMessage(`Video transport reconnecting: ${e.message||e}`);}
        } else if((stage==='decoder'||stage==='presentation'||(stage==='encoder'&&!terminalPhases.has(context()?.currentStatus?.phase))) && count===1){
          retry=true;retryDelay=100;
          setMessage(`Retrying ${mode.toUpperCase()} ${stage}: ${e.message||e}`);
        } else rejectVideo(mode,`${stage}: ${e.message||e}`);
      }
    } finally {
      signal.removeEventListener('abort',closeStream);
      signal.removeEventListener('abort',closeDecoder);closeStream();closeDecoder();
      // Keep the controller registered during backoff so sync cannot spawn a competing loop.
      if(retry && retryDelay && !signal.aborted)await delay(retryDelay,signal);
      if(loops.get(world)===controller)loops.delete(world);
      if(retry && !signal.aborted)setTimeout(sync,0);
    }
  }
  function ensureStreams(ctx) {
    const terminal = terminalPhases.has(ctx.currentStatus.phase);
    const native = !!ctx.currentStatus?.native_observation && (activePhases.has(ctx.currentStatus.phase) || terminal) && ctx.run;
    if (!native || document.hidden || (!terminal && ctx.currentStatus.view_mode === 'fast')) { stopLoops(); return; }
    const accepted=ctx.currentStatus.native_presentation?.format||'jpeg';
    if(!videoReady && videoFormats.has(accepted))return;
    const desired=preferredFormat();
    const transport=videoFormats.has(accepted) ?
      (terminal ? (videoCandidates.includes(accepted)&&!videoFailures.has(accepted)?accepted:'image') : (accepted===desired?accepted:null)) : 'image';
    const count = ctx.currentStatus.config?.experiment_mode === 1 ? 1 : 3;
    const expanded = document.fullscreenElement || document.querySelector('.canvas-stack.viewport-expanded');
    const visible = i => !!ctx.panels[i]?.c.getClientRects().length && (!expanded || expanded.contains(ctx.panels[i].c));
    for (const [world, controller] of loops) if (!visible(world)||controller.transport!==transport) { controller.abort(); loops.delete(world); }
    if(!transport)return; // Preserve displayed pixels during codec renegotiation.
    for (let i = 0; i < count; i++) if (visible(i) && !loops.has(i) && !(terminal && terminalFetched.has(i))) {
      const tag = frames.get(i)?.tag || '';
      const controller = new AbortController();controller.transport=transport;controller.readyQueueDepth=0;
      loops.set(i, controller);
      if(transport==='image')void pollWorld(i,ctx.run,tag.startsWith('v')?'':tag,controller);
      else void pollVideo(i,ctx.run,transport,controller);
    }
  }
  async function sendControl(ctx, settings) {
    const { backend, ...control } = settings;
    const sentAt=performance.now(),targetCamera=cameraForView(ctx),sentCamera=Array.isArray(control.camera)?[...control.camera]:null;
    recordPanTrace('controls',{phase:'send',targetCamera,sentCamera});
    const response = await fetch('/api/native/control', {
      method: 'POST', cache: 'no-store',
      headers: { 'Content-Type': 'application/json', 'X-Flutter-Token': ctx.meta.token },
      body: JSON.stringify({ run: ctx.run, ...control }),
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || response.status);
    if (context()?.run !== ctx.run) return;
    controlSequence = result.sequence;
    const acceptedAt=performance.now();
    recordPanTrace('controls',{phase:'manager-accepted',sequence:result.sequence,targetCamera,sentCamera,managerLatencyMs:acceptedAt-sentAt});
    // Full settings snapshots are coalesced by the manager. Only the latest
    // accepted sequence needs acknowledgement; never block newer camera input.
    pendingAck = {run:ctx.run, sequence:result.sequence, at:acceptedAt, sentAt, targetCamera, sentCamera};
  }
  async function checkAck() {
    const request = pendingAck;
    if (!request || ackBusy) return;
    ackBusy = true;
    try {
      const response = await fetch(`/api/native/control?run=${encodeURIComponent(request.run)}&sequence=${request.sequence}`, {cache:'no-store'});
      if (pendingAck !== request) return;
      if (response.status === 204) {
        if (performance.now()-request.at > 2500) { pendingAck=null; setMessage('Latest presentation control not acknowledged'); }
        return;
      }
      if (!response.ok) throw new Error(`Control acknowledgement HTTP ${response.status}`);
      const ack = await response.json();
      if (pendingAck !== request) return;
      const observedAt=performance.now();
      recordPanTrace('controls',{phase:'engine-ack-observed',sequence:request.sequence,ok:!!ack.ok,
        managerLatencyMs:request.at-request.sentAt,ackObservedMs:observedAt-request.at,ackPollResolutionMs:100});
      pendingAck = null;
      if (!ack.ok) setMessage(ack.error || 'Presentation control rejected');
    } catch (error) {
      if (pendingAck === request && performance.now()-request.at > 2500) { pendingAck=null; setMessage(error.message); }
    } finally { ackBusy=false; }
  }
  // Render a slightly wider field during motion at the existing encoder size.
  // CSS reprojects from the packet camera to the exact requested field of view.
  // No new stream epoch, no extra surfaces, no drift after the last input.
  let motion=null;
  const padMotion=new URLSearchParams(location.search).get('overscan')!=='0';
  function motionSettings(settings,now){
    if(!padMotion || !settings?.camera || !settings.width || !settings.height)return settings;
    const [x,y,z]=settings.camera;
    if(!motion)motion={x,y,z,until:0};
    if(x!==motion.x || y!==motion.y || z!==motion.z)motion={x,y,z,until:now+160};
    if(now>=motion.until || z<=.5)return settings;
    return {...settings,camera:[x,y,Math.max(.5,z/1.10)]};
  }
  function sync() {
    const ctx = context();
    if(ctx?.meta)prepareVideo(ctx.meta);
    if (!ctx?.run || !ctx.currentStatus) { stopLoops(); updateStats(); return; }
    if (ctx.run !== boundRun) {
      motion=null;
      stopLoops(); frames.clear(); timings.clear(); presentedAt.clear(); fetchedAt.clear(); browserDrops.clear(); skipCounts.clear(); streamResyncs.clear(); terminalFetched.clear(); legacy = null; lastMessage = ''; lastStatsAt = -Infinity;
      videoFailures.clear();videoRecovery.clear();videoFailure='';videoTransportUnavailable=false;workerDisabled=false;workerFailure='';
      for(const key of Object.keys(browserChecks))if(key.includes(' '))delete browserChecks[key];
      simSample = null; simRate = null; simSampleAt = -Infinity;
      boundRun = ctx.run; controlSignature = ''; controlSequence = 0; queuedSettings = null; pendingAck=null; lastControlAt=-Infinity;
      for (const panel of ctx.panels) {
        if (panel?.nativeCanvas) { panel.nativeCanvas.width = panel.nativeCanvas.height = 1; panel.nativeCanvas.style.transform = ''; panel.nativeCanvas.hidden = true; panel.nativeWarp = null; }
        if (panel?.nativeBoundary) panel.nativeBoundary.hidden = true;
      }
    }
    attach(ctx);
    syncViewer(ctx);
    ensureStreams(ctx);
    if (videoReady && ctx.currentStatus.native_observation && activePhases.has(ctx.currentStatus.phase)) {
      const input=ctx.nativeSettings?.();
      const settings = diagnosticFormat==='rgba' ? input : motionSettings(input,performance.now());
      if (settings) {
        const signature = JSON.stringify(settings);
        if (signature !== controlSignature) {
          const coalesced=!!queuedSettings;
          controlSignature = signature;
          queuedSettings = settings;
          recordPanTrace('controls',{phase:'queued',targetCamera:cameraForView(ctx),
            sentCamera:Array.isArray(settings.camera)?[...settings.camera]:null,coalesced});
        }
        if (queuedSettings && !controlBusy && performance.now() - lastControlAt >= CONTROL_SEND_INTERVAL_MS) {
          const next = queuedSettings;
          queuedSettings = null;
          controlBusy = true;
          lastControlAt = performance.now();
          sendControl(ctx, next).catch(error => { if (context()?.run === ctx.run) { controlSignature = ''; setMessage(error.message); } }).finally(() => {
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
    cameraFrame();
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
      if(value.title!==(row[2]||''))value.title=row[2]||'';
      value.classList.toggle('timing-range',row[1].includes('–') && row[1].includes('('));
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
  function updateHardware(ctx) {
    if (!$('streamHardware') || !ctx?.meta) return;
    const meta=ctx.meta,state=ctx.currentStatus,report=meta.video_hardware||{},active=!!state?.native_observation;
    const world=visibleWorlds(ctx).find(i=>frames.has(i)),f=active?frames.get(world)?.protocol:null;
    const accepted=active?state.native_presentation?.format:null,desired=preferredFormat();
    const mode=f?(f.format===2?'av1':f.format===3?'h264':f.format===1?'jpeg':'rgba'):null;
    const label=m=>({av1:'AV1',h264:'H.264',jpeg:'JPEG',rgba:'Raw RGBA'})[m]||'—';
    const selected=$('adapters')?.value;const ids=state?.selection?.length?state.selection:selected&&selected!=='auto'?selected.split(','):meta.auto_adapters||[];
    const gpus=[...new Set(ids.slice(0,(state?.config?.experiment_mode??Number($('c_experiment_mode')?.value))===1?1:3))].map(i=>{const a=meta.adapter_limits?.[i];return a?`${a.name} · ${a.backend}`:meta.adapters?.[i]||`Adapter ${i}`;});
    setText($('streamGPU'),gpus.join(' / ')||'—');
    setText($('streamFormat'),mode?label(mode)+(mode==='jpeg'?` ${f.quality}`:''):active?`Waiting · ${label(accepted)}`:`Next: ${label(desired)}`);
    $('streamFormat').title=f?.video?.codec||'';
    setText($('streamEncoder'),mode==='jpeg'?'CPU JPEG':mode==='rgba'?'None':mode?meta.native_video?.[mode]||'Video':meta.native_video?.[desired]||'—');
    setText($('streamTransport'),videoFormats.has(mode)?loops.get(world)?.delivery||'—':mode?'Long poll':'—');
    const http=meta.http_info;
    setText($('streamServer'),(meta.http_backend||'—')+(http?.port?' · '+http.port:''));
    setText($('streamRequested'),http?.requested?`${http.requested} · ${http.source==='command line'?'CLI':http.source==='default'?'default':'env'}${http.fallback?' · fallback':''}`:'—');
    setText($('streamPresenter'),frames.get(world)?.presenter||'—');
    setText($('streamDecoder'),mode==='jpeg'?'Browser JPEG':mode==='rgba'?'None':mode?`WebCodecs · ${frames.get(world)?.decoder||decoderPathFor(world)} (HW preferred)`:'—');
    const encoder=meta.native_video?.[mode];
    const draw=state?.native_draw?.[world];
    setText($('streamDraw'),draw==='indirect'?'Ordered indirect':draw==='direct'?(meta.compact_requested?'Direct · fallback':'Direct'):'—');
    setText($('streamInput'),state?.native_input_formats?.[world]||'—');
    setText($('streamChroma'),mode==='jpeg'?(f.quality>=90?'4:4:4':'JPEG'):mode==='rgba'?'RGBA8':videoFormats.has(mode)?'4:2:0 (8-bit)':'—');
    const rate=report.checks?.[encoder]?.rate_control;
    setText($('streamRate'),videoFormats.has(mode)&&rate?rate.cq!=null?`${rate.mode.toUpperCase()} · CQ ${rate.cq}`:rate.mode.toUpperCase():'—');
    setText($('streamFFmpeg'),report.ffmpeg?'Available':report.checks?'Unavailable':'Not reported');
    $('streamFFmpeg').title=report.ffmpeg||'';
    const reason=diagnosticFormat==='rgba'||diagnosticFormat==='jpeg'?'Diagnostic override':$('streamPreference')?.value==='jpeg'?'Full-chroma JPEG selected':!videoReady?'Checking browser decoder':videoFailure?`Fallback: ${videoFailure}`:report.checks&&!report.ffmpeg?'JPEG fallback: FFmpeg unavailable':!Object.keys(meta.native_video||{}).length?'JPEG fallback: no qualified hardware encoder':desired==='jpeg'?'JPEG fallback: no compatible browser video decoder':active&&accepted!==desired?`Negotiating ${label(desired)}`:'Automatic selection · decoder acceleration not guaranteed';
    setText($('streamReason'),reason);
    const presenterStatus=window.FlutterPresenter?.status?.()||'Unavailable';
    const checks={...browserChecks,...(http?.fallback?{'Server fallback':http.fallback}:{}),
      'NV12 policy':({'1':'Forced','0':'Disabled'})[meta.nv12_policy]||'Automatic','Decoder worker':workerFailure?`Fallback: ${workerFailure}`:typeof Worker!=='function'?'Worker API unavailable':meta.native_decode_worker!==1?'Not advertised by server':new URLSearchParams(location.search).get('decode')==='main'?'Disabled by diagnostic override':frames.get(world)?.decoder==='Worker'?'Active':'Not active',
      'WebGPU presenter':new URLSearchParams(location.search).get('present')==='2d'?'Disabled by diagnostic override':presenterStatus};
    const signature=JSON.stringify([report.checks,checks]);
    if(signature!==hardwareSignature){
      hardwareSignature=signature;const dl=$('streamChecks');dl.replaceChildren();
      for(const [name,check] of Object.entries(report.checks||{}).concat(Object.entries(checks).map(([k,v])=>[k.includes(' ')?k:`${k.toUpperCase()} browser`,{status:v}]))){
        const dt=document.createElement('dt'),dd=document.createElement('dd');dt.textContent=name;dd.textContent=check.status;dd.title=check.reason||check.codec||'';if(check.reason||check.nv12){const detail=document.createElement('small');detail.textContent=[check.reason,check.nv12?`NV12: ${check.nv12.status}${check.nv12.reason?' · '+check.nv12.reason:''}`:''].filter(Boolean).join(' · ');dd.append(detail);}dl.append(dt,dd);
      }
    }
  }
  // Displayed-frame rate is a rolling two-second count, not browser rAF or GPU
  // throughput. Packet timings remain per-frame. All units have explicit meaning.
  function updateStats() {
    const now = performance.now();
    if (now - lastStatsAt < 250) return;
    lastStatsAt = now;
    const el = $('nativeStats'), ctx = context(), state = ctx?.currentStatus;
    updateHardware(ctx);
    if (!el) return;
    for (const samples of [presentedAt, fetchedAt]) for (const times of samples.values()) while (times.length && times[0].at < now - STATS_WINDOW_MS) times.shift();
    const timingLegend=$('timingLegend'); if(timingLegend)timingLegend.hidden=!state?.native_observation;
    const liveTick = $('liveTick');
    if (liveTick) liveTick.hidden = !!state?.native_observation;
    if (!state?.native_observation) {
      setText(el, state?.native_fallback ? 'Browser fallback' : (legacy?.kind || 'Browser'));
      el.title = state?.native_fallback ? 'Native initialization failed; browser renderer active.' : '';
      showRows([
        ['Sim TPS', simTps(state, now), 'Completed simulation ticks per active wall second, from successive engine telemetry samples.'],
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
    const rows = [['Sim TPS', simTps(state, now), 'Completed simulation ticks per active wall second, from successive engine telemetry samples. Excludes explicit pauses.'], ['FPS / cap', fps, 'Canvas presentations per second over the last two seconds / requested presentation FPS. Not monitor refresh rate.']];
    if (worlds.length > 1) rows.push(['A/B/C FPS', worlds.map(i => `${'ABC'[i]} ${( (presentedAt.get(i)?.length || 0)*1000/STATS_WINDOW_MS).toFixed(0)}`).join(' · '), 'Visible worlds only; other rows describe the world shown in the header.']);
    if (!sample) { showRows(rows); return; }
    if (times.length > 2) {
      const gaps = times.slice(1).map((item, i) => item.at - times[i].at).sort((a,b) => a-b);
      const p95 = gaps[Math.ceil(gaps.length*.95)-1];
      rows.push(['Frame gap p95', `${p95.toFixed(1)} (${gaps[0].toFixed(1)}–${gaps.at(-1).toFixed(1)})`, '95th percentile (min–max) presented-frame interval in milliseconds over the last two seconds.']);
    }
    const f = sample.protocol;
    if(f.camera && ctx.view?.z>f.camera[2]*1.005)rows.push(['Camera scale', (ctx.view.z/f.camera[2]).toFixed(2)+'×','Display reprojection during motion. Returns to full resolution when the camera settles.']);
    const timing=sample.timing;
    const tm=name=>timingText(timing,name,now);
    const timingNote='Milliseconds: latest (min–max), rolling 5 seconds. Received/decoded samples include frames skipped before display. ';
    const arrivals = fetchedAt.get(world) || [];
    while(arrivals.length && arrivals[0].at<now-STATS_WINDOW_MS)arrivals.shift();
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
      ['Codec', f.video ? `${f.format===2?'AV1':'H.264'} · ${ctx.meta?.native_video?.[f.format===2?'av1':'h264']||'video'}` : f.format ? `JPEG ${f.quality}` : 'RGBA',videoFailure||'Automatic capability selection; hardware decode is requested, not guaranteed.'],
      ['Payload', `${(sample.payloadBytes/1024).toFixed(0)} KiB`],
      ['Receive', `${(arrivals.length*1000/STATS_WINDOW_MS).toFixed(1)} FPS`, 'Valid frames received before browser-side decode.'],
      ['Throughput', `${payloadRate.toFixed(2)} MB/s`, 'Received image payload including locally skipped frames; excludes HTTP overhead.'],
      ['GPU render', tm('render'), timingNote+'GPU timestamps, projection through composite; excludes simulation and image copy.'],
      ['Submit CPU', tm('submit'), timingNote+'Host command recording and submission.'],
      ['Readback', tm('readback'), timingNote+'Map request to map callback; includes GPU queue and polling delay, excludes retirement copy.'],
      ['Encode', tm('encode'), timingNote+(f.video?'CPU upload, conversion, hardware encoder and packet assembly; excludes engine readback.':'CPU image encode.')],
      ['Transport', f.video ? loops.get(world)?.delivery||'—' : 'Long poll'],
      ['Frame wait', tm('wait'), timingNote+'Awaiting and receiving a frame; not network latency alone.'],
      ['Queue age', tm('age'), timingNote+'Publish to manager send. Excludes cached video already available when the request opened.'],
      ...(timing?.rings.cache?.range(now)?[['Cached age',tm('cache'),timingNote+'Video available before subscription or poll, including keyframe replay after a pause.']]:[]),
      ...(timing?.rings.wire?.range(now)?[['Delivery',tm('wire'),timingNote+'Approximate manager send to completed JS read on the same machine. Includes HTTP buffering, JS scheduling and timer rounding.']]:[]),
      ['Decode', tm('decode'), timingNote+'Submission to decoder output callback; includes browser scheduling and worker handoff. Raw RGBA does not decode.'],
      ...(sample.decoder==='Worker'?[['Decode handoff',tm('handoff'),timingNote+'Worker output to main-thread callback, including transfer and scheduling.']]:[]),
      ['Ready wait', tm('ready'), timingNote+'Decoded output ready to start of canvas draw, including refresh scheduling.'],
      ['Presenter',sample.presenter||'Canvas2D'],
      ['Canvas CPU', tm('canvas'), timingNote+'Canvas draw or WebGPU submission CPU time, not GPU compositor timing.'],
      ['Last image', `${Math.max(0,now-sample.receivedAt).toFixed(0)} ms ago`, 'Time since local presentation, not end-to-end frame latency.'],
      ['Drops', `${integer(f.dropped)} / ${f.video?.drops||0} / ${browserDrops.get(world) || 0}`, 'Engine drops / pre-encode coalescing / browser display skips or errors (not manager GOP resets).'],
      ...(f.video?[['Skips · 2s',String(recentSkips(world,now)),'Browser display skips over the same two seconds as FPS. Cumulative counts appear above.']]:[]),
      ['Stream resyncs', String(streamResyncs.get(world)||0), 'Stale-chain reconnects to a fresh random-access point; independent of display drops.'],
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
    // The transformed rectangle maps directly back to the original source pixels.
    const x = Math.floor((event.clientX - rect.left) / rect.width * value.protocol.w);
    const y = Math.floor((event.clientY - rect.top) / rect.height * value.protocol.h);
    if (!(x>=0 && x<value.protocol.w && y>=0 && y<value.protocol.h)) { setMessage('Waiting for freshly rendered pixels in this region.'); return; }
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
  function diagnostics(){
    const ctx=context(),meta=ctx?.meta||{},s=ctx?.currentStatus,now=performance.now();
    const recent=(map,i)=>(map.get(i)||[]).filter(v=>v.at>=now-STATS_WINDOW_MS);
    // Explicit allowlist. Never serialize the manager token, paths, frames or cell data.
    return {version:meta.version,http:meta.http_info?{requested:meta.http_info.requested,active:meta.http_info.active,source:meta.http_info.source,port:meta.http_info.port,fallback:!!meta.http_info.fallback}:null,server:meta.http_backend,nv12:meta.nv12_policy,
      phase:s?.phase,grid:s?.config?.grid,seed:s?.config?.seed,simTPS:simRate,
      nativeControl:{managerSequence:controlSequence,statusSequence:s?.native_control_sequence??null,
        pendingSequence:pendingAck?.sequence??null,pendingAgeMs:pendingAck?Math.max(0,now-pendingAck.at):null,
        controlBusy,settingsQueued:!!queuedSettings,lastSendAgeMs:Number.isFinite(lastControlAt)?Math.max(0,now-lastControlAt):null},
      timingWindowMs:TIMING_WINDOW_MS,fpsWindowMs:STATS_WINDOW_MS,
      worlds:Array.from(frames,([i,sample])=>{
        const f=sample.protocol,mode=f.format===2?'av1':f.format===3?'h264':f.format===1?'jpeg':'rgba';
        const {at,...skips}=skipCounts.get(i)||{};
        const panel=ctx?.panels?.[i],geometry=frameGeometry(panel?.nativeCanvas,f,ctx?.view,s?.config?.grid,now,sample.receivedAt);
        return {world:i,tick:f.tick,size:[f.w,f.h],zoom:f.camera?.[2],mode,codec:f.video?.codec,
          encoder:meta.native_video?.[mode],input:s?.native_input_formats?.[i],decoder:sample.decoder,
          draw:s?.native_draw?.[i],presenter:sample.presenter,transport:loops.get(i)?.delivery,cap:s?.native_presentation?.fps,
          readyQueueDepth:loops.get(i)?.readyQueueDepth??0,cameraState:geometry,
          receiveFPS:recent(fetchedAt,i).length/2,presentFPS:recent(presentedAt,i).length/2,
          skips2s:recentSkips(i,now),browserSkips:skips,engineDrops:f.dropped,encoderDrops:f.video?.drops,
          resyncs:streamResyncs.get(i)||0,ms:Object.fromEntries(Object.entries(sample.timing?.rings||{}).map(([k,v])=>[k,v.summary(now)]))};
      })};
  }
  $('streamExport')?.addEventListener('click',()=>{
    const anchor=document.createElement('a');
    anchor.href=URL.createObjectURL(new Blob([JSON.stringify(diagnostics(),null,2)],{type:'application/json'}));
    anchor.download='flutter-rendering.json';anchor.click();setTimeout(()=>URL.revokeObjectURL(anchor.href),1000);
  });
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
  window.FlutterNative = { sync, diagnostics, frame, pick, legacyStats, cameraFrame, inputRect, preferredFormat, prepareVideo };
  setInterval(sync, 50);
  setInterval(checkAck, 100);
})();
