import { MAX_ZOOM, MIN_ZOOM, wrapDelta, type CameraLink } from "./camera";
import type { Camera, FrameHeader } from "./protocol";
import { clamp } from "./util";

interface Rect {
  x: number;
  y: number;
  w: number;
  h: number;
}

export interface StageHandlers {
  /** Right-click, in stream pixels plus the pointer position for placing the card. */
  onInspect(px: number, py: number, clientX: number, clientY: number): void;
  onViewChange(): void;
}

const ZOOM_EASE_MS = 65;
const RETICLE_MS = 1600;

/** Full-viewport canvas: draws streamed frames and turns pointer input into camera moves. */
export class Stage {
  /** Where the stream is shown, in CSS pixels. */
  rect: Rect = { x: 0, y: 0, w: 1, h: 1 };
  private readonly ctx: CanvasRenderingContext2D;
  /** Holds the last frame so it can be redrawn while panning; bitmaps are closed at once. */
  private readonly frame = document.createElement("canvas");
  private readonly frameCtx: CanvasRenderingContext2D;
  private frameCam: Camera | null = null;
  private insetRight = 0;
  private dirty = false;
  private active = true;
  private drag: { id: number; x: number; y: number } | null = null;
  private zoomAnim: { target: number; x: number; y: number; last: number } | null = null;
  private reticle: { x: number; y: number; at: number } | null = null;

  constructor(
    private readonly canvas: HTMLCanvasElement,
    private readonly camera: CameraLink,
    private readonly handlers: StageHandlers,
  ) {
    this.ctx = context2d(canvas);
    this.frameCtx = context2d(this.frame);
    this.frame.width = 1920;
    this.frame.height = 1080;
    window.addEventListener("resize", () => this.layout());
    this.bindInput();
    this.layout();
  }

  get hasFrame(): boolean {
    return this.frameCam !== null;
  }

  /** While inactive nothing is drawn; activating repaints the latest state. */
  setActive(active: boolean): void {
    this.active = active;
    this.zoomAnim = null;
    if (active) this.invalidate();
  }

  /** Space on the right covered by the drawer; the frame moves out from under it. */
  setInset(right: number): void {
    this.insetRight = right;
    this.layout();
  }

  present(header: FrameHeader, bitmap: ImageBitmap): void {
    if (this.frame.width !== header.width || this.frame.height !== header.height) {
      this.frame.width = header.width;
      this.frame.height = header.height;
      this.layout();
    }
    this.frameCtx.drawImage(bitmap, 0, 0, header.width, header.height);
    this.frameCam = this.camera.frameCamera();
    this.invalidate();
  }

  clear(): void {
    this.frameCam = null;
    this.reticle = null;
    this.zoomAnim = null;
    this.invalidate();
  }

  cameraChanged(): void {
    this.invalidate();
    this.handlers.onViewChange();
  }

  resetCamera(): void {
    this.zoomAnim = null;
    this.camera.center();
    this.cameraChanged();
  }

  markCell(x: number, y: number): void {
    this.reticle = { x, y, at: performance.now() };
    this.invalidate();
  }

  /** World units per CSS pixel at the local camera. */
  worldPerCssPx(): number {
    return this.camera.grid / (Math.min(this.rect.w, this.rect.h) * this.camera.current.zoom);
  }

  invalidate(): void {
    if (this.dirty || !this.active) return;
    this.dirty = true;
    requestAnimationFrame((now) => {
      this.dirty = false;
      this.stepZoom(now);
      this.draw(now);
    });
  }

  private layout(): void {
    const dpr = window.devicePixelRatio || 1;
    const vw = window.innerWidth;
    const vh = window.innerHeight;
    this.canvas.width = Math.round(vw * dpr);
    this.canvas.height = Math.round(vh * dpr);

    const usable = Math.max(120, vw - this.insetRight);
    const scale = Math.min(usable / this.frame.width, vh / this.frame.height);
    const w = this.frame.width * scale;
    const hgt = this.frame.height * scale;
    // Centred in the window when that clears the drawer, otherwise flush against it.
    const x = Math.max(0, Math.min((vw - w) / 2, usable - w));
    this.rect = { x, y: (vh - hgt) / 2, w, h: hgt };
    const root = document.documentElement.style;
    root.setProperty("--frame-x", `${this.rect.x}px`);
    root.setProperty("--frame-y", `${this.rect.y}px`);
    root.setProperty("--frame-w", `${this.rect.w}px`);
    root.setProperty("--frame-h", `${this.rect.h}px`);
    this.invalidate();
    this.handlers.onViewChange();
  }

  private draw(now: number): void {
    const { ctx, rect, frame } = this;
    const dpr = window.devicePixelRatio || 1;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, window.innerWidth, window.innerHeight);
    const from = this.frameCam;
    if (!from) return;

    ctx.save();
    ctx.beginPath();
    ctx.rect(rect.x, rect.y, rect.w, rect.h);
    ctx.clip();
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = "high";

    // Reproject the frame from the camera it was rendered with to the local camera.
    const cam = this.camera.current;
    const grid = this.camera.grid;
    const pxPerWorld = 1 / this.worldPerCssPx();
    const k = cam.zoom / from.zoom;
    const w = rect.w * k;
    const hgt = rect.h * k;
    const left = rect.x + (rect.w - w) / 2 + wrapDelta(from.cx - cam.cx, grid) * pxPerWorld;
    const top = rect.y + (rect.h - hgt) / 2 + wrapDelta(from.cy - cam.cy, grid) * pxPerWorld;

    // Along an axis where the frame shows at least one whole world period it tiles seamlessly, so
    // panning never uncovers an empty edge. Otherwise the edge stays dark until the next frame.
    const period = grid * pxPerWorld;
    const reach = (view: number, size: number) =>
      size >= period * 0.999 ? Math.min(4, Math.ceil((view + size) / (2 * period))) : 0;
    const reachX = reach(rect.w, w);
    const reachY = reach(rect.h, hgt);
    for (let j = -reachY; j <= reachY; j++) {
      for (let i = -reachX; i <= reachX; i++) {
        const x = left + i * period;
        const y = top + j * period;
        const visible =
          x < rect.x + rect.w && x + w > rect.x && y < rect.y + rect.h && y + hgt > rect.y;
        if (visible && (i !== 0 || j !== 0)) ctx.drawImage(frame, x, y, w, hgt);
      }
    }
    ctx.drawImage(frame, left, top, w, hgt);
    this.drawReticle(now, pxPerWorld);
    ctx.restore();
  }

  private drawReticle(now: number, pxPerWorld: number): void {
    if (!this.reticle) return;
    const age = (now - this.reticle.at) / RETICLE_MS;
    if (age >= 1) {
      this.reticle = null;
      return;
    }
    const { rect, ctx } = this;
    const cam = this.camera.current;
    const grid = this.camera.grid;
    const x = rect.x + rect.w / 2 + wrapDelta(this.reticle.x - cam.cx, grid) * pxPerWorld;
    const y = rect.y + rect.h / 2 + wrapDelta(this.reticle.y - cam.cy, grid) * pxPerWorld;
    const r = Math.max(9, pxPerWorld * 0.9);
    ctx.globalAlpha = 1 - clamp(age, 0, 1) ** 2;
    for (const [style, width] of [["rgba(7,9,13,.85)", 4], ["#f2d39b", 1.5]] as const) {
      ctx.strokeStyle = style;
      ctx.lineWidth = width;
      ctx.beginPath();
      ctx.arc(x, y, r, 0, Math.PI * 2);
      for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1]] as const) {
        ctx.moveTo(x + dx * (r + 3), y + dy * (r + 3));
        ctx.lineTo(x + dx * (r + 9), y + dy * (r + 9));
      }
      ctx.stroke();
    }
    ctx.globalAlpha = 1;
    this.invalidate();
  }

  // --- Input ----------------------------------------------------------------------------------

  private bindInput(): void {
    const { canvas } = this;
    canvas.addEventListener("pointerdown", (e) => {
      if (e.button !== 0 || this.drag) return;
      canvas.setPointerCapture(e.pointerId);
      this.zoomAnim = null;
      this.drag = { id: e.pointerId, x: e.clientX, y: e.clientY };
      canvas.classList.add("is-dragging");
    });
    canvas.addEventListener("pointermove", (e) => {
      if (this.drag?.id !== e.pointerId) return;
      const perPx = this.worldPerCssPx();
      const { cx, cy, zoom } = this.camera.current;
      const dx = e.clientX - this.drag.x;
      const dy = e.clientY - this.drag.y;
      if (dx === 0 && dy === 0) return;
      this.drag.x = e.clientX;
      this.drag.y = e.clientY;
      this.camera.move({ cx: cx - dx * perPx, cy: cy - dy * perPx, zoom });
      this.cameraChanged();
    });
    const endDrag = (e: PointerEvent) => {
      if (this.drag?.id !== e.pointerId) return;
      this.drag = null;
      canvas.classList.remove("is-dragging");
      this.camera.flush();
    };
    canvas.addEventListener("pointerup", endDrag);
    canvas.addEventListener("pointercancel", endDrag);

    canvas.addEventListener(
      "wheel",
      (e) => {
        e.preventDefault();
        const unit = e.deltaMode === 1 ? 30 : e.deltaMode === 2 ? 400 : 1;
        // Trackpad pinches arrive as ctrl+wheel with much smaller deltas.
        const rate = e.ctrlKey && Math.abs(e.deltaY) < 50 ? 0.01 : 0.0018;
        const factor = Math.exp(-clamp(e.deltaY * unit, -300, 300) * rate);
        const from = this.zoomAnim?.target ?? this.camera.current.zoom;
        this.zoomAnim = {
          target: clamp(from * factor, MIN_ZOOM, MAX_ZOOM),
          x: e.clientX,
          y: e.clientY,
          last: this.zoomAnim?.last ?? performance.now() - 16,
        };
        this.invalidate();
      },
      { passive: false },
    );
    canvas.addEventListener("dblclick", () => this.resetCamera());
    canvas.addEventListener("contextmenu", (e) => {
      e.preventDefault();
      const { rect } = this;
      const u = (e.clientX - rect.x) / rect.w;
      const v = (e.clientY - rect.y) / rect.h;
      if (!this.hasFrame || u < 0 || v < 0 || u >= 1 || v >= 1) return;
      this.zoomAnim = null;
      this.camera.flush();
      this.handlers.onInspect(
        Math.floor(u * this.frame.width),
        Math.floor(v * this.frame.height),
        e.clientX,
        e.clientY,
      );
    });
  }

  /** Eases towards the wheel target while keeping the world point under the cursor fixed. */
  private stepZoom(now: number): void {
    const anim = this.zoomAnim;
    if (!anim) return;
    const { cx, cy, zoom } = this.camera.current;
    const remaining = Math.log(anim.target / zoom);
    const done = Math.abs(remaining) < 0.002 || matchMedia("(prefers-reduced-motion: reduce)").matches;
    const ease = 1 - Math.exp(-Math.max(1, now - anim.last) / ZOOM_EASE_MS);
    const next = done ? anim.target : zoom * Math.exp(remaining * ease);
    anim.last = now;

    const dx = anim.x - (this.rect.x + this.rect.w / 2);
    const dy = anim.y - (this.rect.y + this.rect.h / 2);
    const before = this.worldPerCssPx();
    const after = (before * zoom) / next;
    if (done) this.zoomAnim = null;
    this.camera.move({
      cx: cx + dx * (before - after),
      cy: cy + dy * (before - after),
      zoom: next,
    });
    this.cameraChanged();
  }
}

function context2d(canvas: HTMLCanvasElement): CanvasRenderingContext2D {
  const ctx = canvas.getContext("2d");
  if (!ctx) throw new Error("This browser does not support 2D canvas");
  return ctx;
}
