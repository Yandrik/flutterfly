import { h } from "./util";

/** `hint` fades out by itself and is the only kind shown in cinema mode. */
export type ToastKind = "ok" | "error" | "info" | "hint";

const MAX_VISIBLE = 4;
const LIFETIME_MS: Record<ToastKind, number> = { ok: 2600, info: 3200, error: 6500, hint: 2800 };
const ICON: Record<ToastKind, string> = { ok: "✓", info: "i", error: "!", hint: "" };

export class Toasts {
  private readonly live = new Map<string, { el: HTMLElement; timer: number }>();

  constructor(private readonly root: HTMLElement) {}

  show(kind: ToastKind, message: string): void {
    const key = `${kind}:${message}`;
    // A repeated message refreshes its toast instead of stacking copies.
    const existing = this.live.get(key);
    if (existing) {
      window.clearTimeout(existing.timer);
      existing.timer = window.setTimeout(() => this.dismiss(key), LIFETIME_MS[kind]);
      return;
    }
    const el = h(
      "div",
      { class: `toast toast-${kind}`, role: kind === "error" ? "alert" : "status" },
      ICON[kind] && h("span", { class: "toast-icon", "aria-hidden": "true" }, ICON[kind]),
      h("span", {}, message),
    );
    el.addEventListener("click", () => this.dismiss(key));
    this.root.append(el);
    this.live.set(key, {
      el,
      timer: window.setTimeout(() => this.dismiss(key), LIFETIME_MS[kind]),
    });
    if (this.live.size > MAX_VISIBLE) {
      const oldest = this.live.keys().next().value;
      if (oldest !== undefined) this.dismiss(oldest);
    }
  }

  /** Removes a message that is no longer true, e.g. "reconnecting" once connected. */
  retract(kind: ToastKind, message: string): void {
    this.dismiss(`${kind}:${message}`);
  }

  private dismiss(key: string): void {
    const toast = this.live.get(key);
    if (!toast) return;
    window.clearTimeout(toast.timer);
    this.live.delete(key);
    toast.el.remove();
  }
}
