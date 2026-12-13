/** How the fingers on a surface moved since the last event: pan by (`dx`, `dy`), zoom by `scale` about (`x`, `y`). */
export interface GestureStep {
  dx: number;
  dy: number;
  scale: number;
  /** Centre of the fingers after the move, in client pixels. */
  x: number;
  y: number;
}

/**
 * Tracks every pointer pressed on a surface, so one finger (or a mouse) pans and two fingers pan and
 * pinch together. Pan follows the fingers' centre; zoom follows their spread.
 */
export class Pointers {
  private readonly at = new Map<number, { x: number; y: number }>();
  /** Set once a second pointer joins, until every pointer is lifted: such a touch is never a click. */
  multi = false;

  get count(): number {
    return this.at.size;
  }

  has(id: number): boolean {
    return this.at.has(id);
  }

  down(e: PointerEvent): void {
    this.at.set(e.pointerId, { x: e.clientX, y: e.clientY });
    if (this.at.size > 1) this.multi = true;
  }

  /** The change this move makes, or null for a pointer that is not pressed. */
  move(e: PointerEvent): GestureStep | null {
    const p = this.at.get(e.pointerId);
    if (!p) return null;
    const before = this.shape();
    p.x = e.clientX;
    p.y = e.clientY;
    const after = this.shape();
    return {
      dx: after.x - before.x,
      dy: after.y - before.y,
      scale: before.spread > 0 && after.spread > 0 ? after.spread / before.spread : 1,
      x: after.x,
      y: after.y,
    };
  }

  /** Forgets the pointer; true if it was pressed. */
  up(e: PointerEvent): boolean {
    const had = this.at.delete(e.pointerId);
    if (this.at.size === 0) this.multi = false;
    return had;
  }

  clear(): void {
    this.at.clear();
    this.multi = false;
  }

  /** Centre of the pointers and their mean distance from it. */
  private shape(): { x: number; y: number; spread: number } {
    let x = 0;
    let y = 0;
    for (const p of this.at.values()) {
      x += p.x;
      y += p.y;
    }
    const n = Math.max(1, this.at.size);
    x /= n;
    y /= n;
    let spread = 0;
    for (const p of this.at.values()) spread += Math.hypot(p.x - x, p.y - y);
    return { x, y, spread: spread / n };
  }
}
