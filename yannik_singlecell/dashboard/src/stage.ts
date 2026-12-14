import { MAX_ZOOM, MIN_ZOOM, wrapDelta, type CameraLink } from "./camera";
import type { Camera, FrameHeader, FrameLayout, World } from "./protocol";
import { Pointers } from "./gesture";
import { clamp } from "./util";

interface Rect {
  x: number;
  y: number;
  w: number;
  h: number;
}

/** Part of the picture that shows one world. A side-by-side frame has two, sharing one camera. */
export interface Pane extends Rect {
  world: World;
  /** Which half of the frame it shows (0 for a single-world frame). */
  half: number;
}

/** Text drawn over a pane, e.g. "Original · 61,234". */
export interface PaneLabel {
  text: string;
  detail: string;
  color: string;
}

export interface StageHandlers {
  /** Right-click, in stream pixels plus the pointer position for placing the card. */
  onInspect(px: number, py: number, clientX: number, clientY: number): void;
  onViewChange(): void;
  /** A left click without dragging, in world coordinates of the pane under it. */
  onClick?(x: number, y: number, world: World): void;
}

const ZOOM_EASE_MS = 65;
const RETICLE_MS = 1600;
const FLASH_MS = 4500;
/** Pointer travel (CSS px) up to which a press still counts as a click, not a pan. */
const CLICK_SLOP = 4;
export const ORIGINAL_COLOR = "#5fd4e6";
export const ALTERED_COLOR = "#f2a93b";

/** Full-viewport canvas: draws streamed frames and turns pointer input into camera moves. */
export class Stage {
  /** Where the stream is shown, in CSS pixels. */
  rect: Rect = { x: 0, y: 0, w: 1, h: 1 };
  private readonly ctx: CanvasRenderingContext2D;
  /** Holds the last frame so it can be redrawn while panning; bitmaps are closed at once. */
  private readonly frame = document.createElement("canvas");
  private readonly frameCtx: CanvasRenderingContext2D;
  private frameCam: Camera | null = null;
  private frameLayout: FrameLayout = 0;
  private insetRight = 0;
  private insetBottom = 0;
  private dirty = false;
  private active = true;
  private readonly pointers = new Pointers();
  /** Pointer travel (CSS px) since the first finger went down. */
  private travel = 0;
  private zoomAnim: { target: number; x: number; y: number; last: number } | null = null;
  private reticle: { x: number; y: number; at: number } | null = null;
  private selection: { x: number; y: number } | null = null;
  private ghost: { x: number; y: number } | null = null;
  private flash: { x: number; y: number; at: number } | null = null;
  private labels: Partial<Record<World, PaneLabel>> | null = null;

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

  /** What the last frame showed. */
  get layoutKind(): FrameLayout {
    return this.frameLayout;
  }

  /** While inactive nothing is drawn; activating repaints the latest state. */
  setActive(active: boolean): void {
    this.active = active;
    this.zoomAnim = null;
    if (active) this.invalidate();
  }

  /** Space covered by the drawer (right) and the population graph (bottom). */
  setInsets(right: number, bottom: number): void {
    if (right === this.insetRight && bottom === this.insetBottom) return;
    this.insetRight = right;
    this.insetBottom = bottom;
    this.layout();
  }

  /** Draws a frame from its strips, stacked top to bottom (one for a single JPEG). */
  present(header: FrameHeader, strips: ImageBitmap[]): void {
    if (this.frame.width !== header.width || this.frame.height !== header.height) {
      this.frame.width = header.width;
      this.frame.height = header.height;
      this.frameLayout = header.layout;
      this.layout();
    } else if (this.frameLayout !== header.layout) {
      this.frameLayout = header.layout;
      this.handlers.onViewChange();
    }
    let y = 0;
    for (const strip of strips) {
      this.frameCtx.drawImage(strip, 0, y);
      y += strip.height;
    }
    this.frameCam = this.camera.frameCamera();
    this.invalidate();
  }

  clear(): void {
    this.frameCam = null;
    this.reticle = null;
    this.flash = null;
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

  /** Ring around the chosen cell until cleared. */
  setSelection(pos: [number, number] | null): void {
    this.selection = pos && { x: pos[0], y: pos[1] };
    this.invalidate();
  }

  /** Dashed ring where a moved cell would go. */
  setGhost(pos: [number, number] | null): void {
    this.ghost = pos && { x: pos[0], y: pos[1] };
    this.invalidate();
  }

  /** Fading marker where an intervention happened, in every pane. */
  flashIntervention(pos: [number, number]): void {
    this.flash = { x: pos[0], y: pos[1], at: performance.now() };
    this.invalidate();
  }

  /** Labels drawn over the panes of each world, or none. */
  setLabels(labels: Partial<Record<World, PaneLabel>> | null): void {
    this.labels = labels;
    this.invalidate();
  }

  /** The world panes of the current frame, in CSS pixels. */
  panes(): Pane[] {
    const { rect } = this;
    if (this.frameLayout === 2) {
      const w = rect.w / 2;
      return [
        { x: rect.x, y: rect.y, w, h: rect.h, world: "main", half: 0 },
        { x: rect.x + w, y: rect.y, w, h: rect.h, world: "fork", half: 1 },
      ];
    }
    return [{ ...rect, world: this.frameLayout === 1 ? "fork" : "main", half: 0 }];
  }

  /** World units per CSS pixel at the local camera. */
  worldPerCssPx(): number {
    const pane = this.panes()[0] ?? this.rect;
    return this.camera.grid / (Math.min(pane.w, pane.h) * this.camera.current.zoom);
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
    const tall = Math.max(120, vh - this.insetBottom);
    const scale = Math.min(usable / this.frame.width, tall / this.frame.height);
    const w = this.frame.width * scale;
    const hgt = this.frame.height * scale;
    // Centred in the window when that clears the drawer, otherwise flush against it.
    const x = Math.max(0, Math.min((vw - w) / 2, usable - w));
    this.rect = { x, y: (tall - hgt) / 2, w, h: hgt };
    const root = document.documentElement.style;
    root.setProperty("--frame-x", `${this.rect.x}px`);
    root.setProperty("--frame-y", `${this.rect.y}px`);
    root.setProperty("--frame-w", `${this.rect.w}px`);
    root.setProperty("--frame-h", `${this.rect.h}px`);
    root.setProperty("--bottom-inset", `${this.insetBottom}px`);
    root.setProperty("--right-inset", `${this.insetRight}px`);
    this.invalidate();
    this.handlers.onViewChange();
  }

  private draw(now: number): void {
    const { ctx, frame } = this;
    const dpr = window.devicePixelRatio || 1;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, window.innerWidth, window.innerHeight);
    const from = this.frameCam;
    if (!from) return;

    const panes = this.panes();
    const halfWidth = frame.width / panes.length;
    let animating = false;
    for (const pane of panes) {
      ctx.save();
      ctx.beginPath();
      ctx.rect(pane.x, pane.y, pane.w, pane.h);
      ctx.clip();
      ctx.imageSmoothingEnabled = true;
      ctx.imageSmoothingQuality = "high";

      // Reproject the frame from the camera it was rendered with to the local camera.
      const cam = this.camera.current;
      const grid = this.camera.grid;
      const pxPerWorld = this.pxPerWorld(pane);
      const k = cam.zoom / from.zoom;
      const w = pane.w * k;
      const hgt = pane.h * k;
      const left = pane.x + (pane.w - w) / 2 + wrapDelta(from.cx - cam.cx, grid) * pxPerWorld;
      const top = pane.y + (pane.h - hgt) / 2 + wrapDelta(from.cy - cam.cy, grid) * pxPerWorld;
      const sx = pane.half * halfWidth;
      const blit = (x: number, y: number) => ctx.drawImage(frame, sx, 0, halfWidth, frame.height, x, y, w, hgt);

      // Along an axis where the frame shows at least one whole world period it tiles seamlessly, so
      // panning never uncovers an empty edge. Otherwise the edge stays dark until the next frame.
      const period = grid * pxPerWorld;
      const reach = (view: number, size: number) =>
        size >= period * 0.999 ? Math.min(4, Math.ceil((view + size) / (2 * period))) : 0;
      const reachX = reach(pane.w, w);
      const reachY = reach(pane.h, hgt);
      for (let j = -reachY; j <= reachY; j++) {
        for (let i = -reachX; i <= reachX; i++) {
          const x = left + i * period;
          const y = top + j * period;
          const visible =
            x < pane.x + pane.w && x + w > pane.x && y < pane.y + pane.h && y + hgt > pane.y;
          if (visible && (i !== 0 || j !== 0)) blit(x, y);
        }
      }
      blit(left, top);
      animating = this.drawMarkers(pane, now) || animating;
      this.drawLabel(pane);
      ctx.restore();
    }
    if (panes.length > 1) {
      const x = Math.round(this.rect.x + this.rect.w / 2) + 0.5;
      ctx.strokeStyle = "rgba(230,234,241,.35)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(x, this.rect.y);
      ctx.lineTo(x, this.rect.y + this.rect.h);
      ctx.stroke();
    }
    if (this.reticle && now - this.reticle.at >= RETICLE_MS) this.reticle = null;
    if (this.flash && now - this.flash.at >= FLASH_MS) this.flash = null;
    if (animating) this.invalidate();
  }

  private pxPerWorld(pane: Rect): number {
    return (Math.min(pane.w, pane.h) * this.camera.current.zoom) / this.camera.grid;
  }

  private toScreen(pane: Pane, x: number, y: number): [number, number] {
    const cam = this.camera.current;
    const grid = this.camera.grid;
    const k = this.pxPerWorld(pane);
    return [
      pane.x + pane.w / 2 + wrapDelta(x - cam.cx, grid) * k,
      pane.y + pane.h / 2 + wrapDelta(y - cam.cy, grid) * k,
    ];
  }

  /** Returns whether something is still fading. */
  private drawMarkers(pane: Pane, now: number): boolean {
    const { ctx } = this;
    const pxPerWorld = this.pxPerWorld(pane);
    const r = Math.max(9, pxPerWorld * 0.9);
    const ring = (x: number, y: number, radius: number, color: string, alpha: number, dash: number[] = []) => {
      ctx.globalAlpha = alpha;
      ctx.setLineDash(dash);
      for (const [style, width] of [["rgba(7,9,13,.85)", 4], [color, 1.5]] as const) {
        ctx.strokeStyle = style;
        ctx.lineWidth = width;
        ctx.beginPath();
        ctx.arc(x, y, radius, 0, Math.PI * 2);
        ctx.stroke();
      }
      ctx.setLineDash([]);
      ctx.globalAlpha = 1;
    };
    let animating = false;
    if (this.reticle) {
      const age = (now - this.reticle.at) / RETICLE_MS;
      if (age < 1) {
        animating = true;
        const [x, y] = this.toScreen(pane, this.reticle.x, this.reticle.y);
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
      }
    }
    if (this.selection) {
      const [x, y] = this.toScreen(pane, this.selection.x, this.selection.y);
      ring(x, y, r + 2, "#f2d39b", 1);
    }
    if (this.ghost) {
      const [x, y] = this.toScreen(pane, this.ghost.x, this.ghost.y);
      ring(x, y, r + 2, "#f2d39b", 0.9, [4, 4]);
      if (this.selection) {
        const [sx, sy] = this.toScreen(pane, this.selection.x, this.selection.y);
        ctx.globalAlpha = 0.6;
        ctx.strokeStyle = "#f2d39b";
        ctx.setLineDash([2, 4]);
        ctx.beginPath();
        ctx.moveTo(sx, sy);
        ctx.lineTo(x, y);
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.globalAlpha = 1;
      }
    }
    if (this.flash) {
      const age = (now - this.flash.at) / FLASH_MS;
      if (age < 1) {
        animating = true;
        const [x, y] = this.toScreen(pane, this.flash.x, this.flash.y);
        // Holds, then fades; a slow pulse draws the eye in the first seconds.
        const alpha = age < 0.55 ? 1 : 1 - (age - 0.55) / 0.45;
        const pulse = 1 + 0.25 * Math.sin(age * Math.PI * 6) * (1 - age);
        const color = pane.world === "fork" ? ALTERED_COLOR : ORIGINAL_COLOR;
        ring(x, y, Math.max(16, r * 2.2) * pulse, color, alpha);
      }
    }
    return animating;
  }

  private drawLabel(pane: Pane): void {
    const label = this.labels?.[pane.world];
    if (!label) return;
    const { ctx } = this;
    ctx.font = "600 13px system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif";
    const title = ctx.measureText(label.text).width;
    ctx.font = "12px ui-monospace, 'SF Mono', Menlo, Consolas, monospace";
    const detail = label.detail ? ctx.measureText(label.detail).width + 10 : 0;
    const w = 28 + title + detail + 12;
    const hgt = 28;
    const x = pane.x + (pane.w - w) / 2;
    const y = pane.y + pane.h - hgt - 12;
    ctx.fillStyle = "rgba(15,19,26,.82)";
    ctx.strokeStyle = "rgba(190,205,230,.18)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.roundRect(x, y, w, hgt, hgt / 2);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = label.color;
    ctx.beginPath();
    ctx.arc(x + 15, y + hgt / 2, 4, 0, Math.PI * 2);
    ctx.fill();
    ctx.textBaseline = "middle";
    ctx.font = "600 13px system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif";
    ctx.fillStyle = "#e6eaf1";
    ctx.fillText(label.text, x + 26, y + hgt / 2 + 0.5);
    if (label.detail) {
      ctx.font = "12px ui-monospace, 'SF Mono', Menlo, Consolas, monospace";
      ctx.fillStyle = "#a3adbd";
      ctx.fillText(label.detail, x + 26 + title + 10, y + hgt / 2 + 0.5);
    }
  }

  /** The pane under a point, or the nearest one. */
  private paneAt(clientX: number): Pane {
    const panes = this.panes();
    return panes.find((p) => clientX < p.x + p.w) ?? panes[panes.length - 1]!;
  }

  // --- Input ----------------------------------------------------------------------------------

  private bindInput(): void {
    const { canvas } = this;
    canvas.addEventListener("pointerdown", (e) => {
      if (e.button !== 0) return;
      canvas.setPointerCapture(e.pointerId);
      if (this.pointers.count === 0) this.travel = 0;
      this.pointers.down(e);
      this.zoomAnim = null;
      canvas.classList.add("is-dragging");
    });
    canvas.addEventListener("pointermove", (e) => {
      const step = this.pointers.move(e);
      if (!step || (step.dx === 0 && step.dy === 0 && step.scale === 1)) return;
      this.travel += Math.hypot(step.dx, step.dy);
      const perPx = this.worldPerCssPx();
      const { cx, cy, zoom } = this.camera.current;
      this.camera.move({ cx: cx - step.dx * perPx, cy: cy - step.dy * perPx, zoom });
      // Two fingers also pinch, about their centre.
      if (step.scale !== 1) this.zoomAbout(zoom * step.scale, step.x, step.y);
      this.cameraChanged();
    });
    const endDrag = (e: PointerEvent) => {
      const multi = this.pointers.multi;
      if (!this.pointers.up(e)) return;
      if (this.pointers.count > 0) return;
      const click = e.type === "pointerup" && !multi && this.travel <= CLICK_SLOP;
      canvas.classList.remove("is-dragging");
      this.camera.flush();
      if (click && this.hasFrame && this.handlers.onClick) {
        const pane = this.paneAt(e.clientX);
        const perPx = this.worldPerCssPx();
        const cam = this.camera.current;
        const grid = this.camera.grid;
        const wrap = (v: number) => ((v % grid) + grid) % grid;
        this.handlers.onClick(
          wrap(cam.cx + (e.clientX - (pane.x + pane.w / 2)) * perPx),
          wrap(cam.cy + (e.clientY - (pane.y + pane.h / 2)) * perPx),
          pane.world,
        );
      }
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
    const { zoom } = this.camera.current;
    const remaining = Math.log(anim.target / zoom);
    const done = Math.abs(remaining) < 0.002 || matchMedia("(prefers-reduced-motion: reduce)").matches;
    const ease = 1 - Math.exp(-Math.max(1, now - anim.last) / ZOOM_EASE_MS);
    const next = done ? anim.target : zoom * Math.exp(remaining * ease);
    anim.last = now;
    if (done) this.zoomAnim = null;
    this.zoomAbout(next, anim.x, anim.y);
    this.cameraChanged();
  }

  /** Sets the zoom while keeping the world point under (`x`, `y`) fixed. */
  private zoomAbout(target: number, x: number, y: number): void {
    const { cx, cy, zoom } = this.camera.current;
    const next = clamp(target, MIN_ZOOM, MAX_ZOOM);
    // Every pane shows the same camera, so anchor at the point in the pane under it.
    const pane = this.paneAt(x);
    const dx = x - (pane.x + pane.w / 2);
    const dy = y - (pane.y + pane.h / 2);
    const before = this.worldPerCssPx();
    const after = (before * zoom) / next;
    this.camera.move({
      cx: cx + dx * (before - after),
      cy: cy + dy * (before - after),
      zoom: next,
    });
  }
}

function context2d(canvas: HTMLCanvasElement): CanvasRenderingContext2D {
  const ctx = canvas.getContext("2d");
  if (!ctx) throw new Error("This browser does not support 2D canvas");
  return ctx;
}
