export const clamp = (v: number, lo: number, hi: number): number => Math.min(hi, Math.max(lo, v));

type Child = Node | string | null | undefined | false;

/** Tiny DOM builder: `class` and `data-*`/`aria-*` go to attributes, the rest to properties. */
export function h<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  props: Record<string, unknown> = {},
  ...children: Child[]
): HTMLElementTagNameMap[K] {
  const el = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (value === undefined) continue;
    if (key === "class") el.className = String(value);
    else if (key.includes("-") || key === "for" || key === "role") el.setAttribute(key, String(value));
    else (el as unknown as Record<string, unknown>)[key] = value;
  }
  for (const child of children) if (child || child === "") el.append(child);
  return el;
}

/** Writes text only when it changed, so 10 Hz telemetry does not thrash layout. */
export function setText(el: HTMLElement, text: string): void {
  if (el.textContent !== text) el.textContent = text;
}

export interface Throttled<A extends unknown[]> {
  (...args: A): void;
  /** Runs a pending trailing call now. */
  flush(): void;
  cancel(): void;
}

/** Leading + trailing throttle; the last call always lands. */
export function throttle<A extends unknown[]>(fn: (...args: A) => void, ms: number): Throttled<A> {
  let last = -Infinity;
  let timer: number | undefined;
  let pending: A | null = null;
  const run = () => {
    window.clearTimeout(timer);
    timer = undefined;
    if (!pending) return;
    const args = pending;
    pending = null;
    last = performance.now();
    fn(...args);
  };
  const throttled = (...args: A) => {
    pending = args;
    const wait = ms - (performance.now() - last);
    if (wait <= 0) run();
    else timer ??= window.setTimeout(run, wait);
  };
  return Object.assign(throttled, {
    flush: run,
    cancel: () => {
      window.clearTimeout(timer);
      timer = undefined;
      pending = null;
    },
  });
}

const grouped = new Intl.NumberFormat("en-US");
export const fmtInt = (n: number): string => (Number.isFinite(n) ? grouped.format(Math.round(n)) : "–");
export const fmtFixed = (n: number, digits: number): string =>
  Number.isFinite(n) ? n.toFixed(digits) : "–";

/** Explicit sign, for z-scores and trends where zero is the reference. */
export const fmtSigned = (n: number, digits: number): string =>
  Number.isFinite(n) ? `${n < 0 ? "−" : "+"}${Math.abs(n).toFixed(digits)}` : "–";

export function fmtCompact(n: number): string {
  if (!Number.isFinite(n)) return "–";
  if (n >= 1e6) return `${(n / 1e6).toFixed(2)}M`;
  if (n >= 1e4) return `${(n / 1e3).toFixed(0)}k`;
  return fmtInt(n);
}

/** `kbps` here is kilobytes per second. */
export const fmtRate = (kBps: number): string =>
  kBps >= 1000 ? `${(kBps / 1000).toFixed(1)} MB/s` : `${kBps.toFixed(0)} KB/s`;

/** Per-viewer preferences; storage may be blocked, so failures fall back silently. */
export function loadPref<T>(key: string, fallback: T): T {
  try {
    const raw = localStorage.getItem(`flutterfly.${key}`);
    return raw === null ? fallback : (JSON.parse(raw) as T);
  } catch {
    return fallback;
  }
}

export function savePref(key: string, value: unknown): void {
  try {
    localStorage.setItem(`flutterfly.${key}`, JSON.stringify(value));
  } catch {
    /* storage unavailable */
  }
}
