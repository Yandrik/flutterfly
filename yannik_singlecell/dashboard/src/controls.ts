import { clamp, h } from "./util";

/** How long telemetry is ignored after a local edit, so echoes of older values don't fight it. */
const HOLD_MS = 900;

/** A form control mirrored from telemetry and edited locally. */
abstract class Control<T> {
  abstract readonly el: HTMLElement;
  private heldUntil = 0;

  constructor(
    protected value: T,
    private readonly onCommit: (value: T) => void,
  ) {}

  get current(): T {
    return this.value;
  }

  /** Applies a server value unless the user is in the middle of changing this control. */
  sync(value: T): void {
    if (value === this.value || value === null || value === undefined) return;
    if (performance.now() < this.heldUntil) return;
    this.value = value;
    this.paint();
  }

  /** Lets the next server value win even right after a local edit. */
  release(): void {
    this.heldUntil = 0;
  }

  /** Applies a user edit (pointer, keyboard shortcut) and reports it. */
  commit(value: T): void {
    this.heldUntil = performance.now() + HOLD_MS;
    this.value = value;
    this.paint();
    this.onCommit(value);
  }

  protected abstract paint(): void;
}

let nextId = 0;

interface SliderOptions {
  label: string;
  min: number;
  max: number;
  step: number;
  value: number;
  format?: (v: number) => string;
  /** Maps between slider position and value, e.g. for powers of two. */
  toPosition?: (v: number) => number;
  fromPosition?: (p: number) => number;
  onInput: (v: number) => void;
}

export class Slider extends Control<number> {
  readonly el: HTMLElement;
  private readonly input: HTMLInputElement;
  private readonly output: HTMLOutputElement;

  constructor(private readonly opts: SliderOptions) {
    super(opts.value, opts.onInput);
    const id = `slider-${nextId++}`;
    this.input = h("input", { id, type: "range", min: opts.min, max: opts.max, step: opts.step });
    this.output = h("output", { for: id });
    this.el = h(
      "div",
      { class: "slider" },
      h("label", { for: id }, opts.label),
      this.output,
      this.input,
    );
    this.input.addEventListener("input", () => {
      const position = this.input.valueAsNumber;
      this.commit(opts.fromPosition?.(position) ?? position);
    });
    this.paint();
  }

  set disabled(off: boolean) {
    this.input.disabled = off;
  }

  protected paint(): void {
    const { min, max, toPosition, format } = this.opts;
    const position = clamp(toPosition?.(this.value) ?? this.value, min, max);
    this.input.valueAsNumber = position;
    this.input.style.setProperty("--fill", `${((position - min) / (max - min)) * 100}%`);
    const text = format?.(this.value) ?? this.value.toFixed(2);
    this.output.value = text;
    this.input.setAttribute("aria-valuetext", text);
  }
}

export class Toggle extends Control<boolean> {
  readonly el: HTMLElement;
  private readonly input = h("input", { type: "checkbox", role: "switch" });

  constructor(label: string, value: boolean, onChange: (v: boolean) => void) {
    super(value, onChange);
    this.el = h("label", { class: "toggle" }, h("span", {}, label), this.input);
    this.input.addEventListener("change", () => this.commit(this.input.checked));
    this.paint();
  }

  protected paint(): void {
    this.input.checked = this.value;
  }
}

export class Segmented<T extends string | number> extends Control<T> {
  readonly el: HTMLElement;
  private readonly buttons: Map<T, HTMLButtonElement>;

  constructor(
    label: string,
    private readonly options: readonly (readonly [value: T, label: string])[],
    value: T,
    onChange: (v: T) => void,
  ) {
    super(value, onChange);
    this.buttons = new Map(
      options.map(([v, text]) => {
        const button = h("button", { type: "button" }, text);
        button.addEventListener("click", () => this.commit(v));
        return [v, button];
      }),
    );
    this.el = h(
      "div",
      { class: "field" },
      h("span", { class: "field-label" }, label),
      h("div", { class: "segmented", role: "group", "aria-label": label }, ...this.buttons.values()),
    );
    this.paint();
  }

  /** Advances to the next option, wrapping around. */
  cycle(): void {
    const i = this.options.findIndex(([v]) => v === this.value);
    const next = this.options[(i + 1) % this.options.length];
    if (next) this.commit(next[0]);
  }

  protected paint(): void {
    for (const [v, button] of this.buttons) {
      button.setAttribute("aria-pressed", String(v === this.value));
    }
  }
}

/** Dropdown for choices that are too many for `Segmented`. */
export class Select<T extends string> extends Control<T> {
  readonly el: HTMLElement;
  private readonly select: HTMLSelectElement;

  constructor(
    label: string,
    options: readonly (readonly [value: T, label: string])[],
    value: T,
    onChange: (v: T) => void,
  ) {
    super(value, onChange);
    const id = `select-${nextId++}`;
    this.select = h("select", { id }, ...options.map(([v, text]) => h("option", { value: v }, text)));
    this.select.addEventListener("change", () => this.commit(this.select.value as T));
    this.el = h("div", { class: "field" }, h("label", { for: id }, label), this.select);
    this.paint();
  }

  /** Hides the options `show` rejects; a hidden current value stays selected. */
  showOptions(show: (v: T) => boolean): void {
    for (const option of this.select.options) option.hidden = !show(option.value as T);
  }

  protected paint(): void {
    this.select.value = this.value;
  }
}

/** Replaces a select's options, keeping the selection when it still exists. */
export function fillSelect(
  select: HTMLSelectElement,
  options: { value: string; label: string }[],
  emptyLabel: string,
): void {
  const previous = select.value;
  select.replaceChildren(
    ...(options.length
      ? options.map((o) => h("option", { value: o.value }, o.label))
      : [h("option", { value: "" }, emptyLabel)]),
  );
  if (options.some((o) => o.value === previous)) select.value = previous;
}

const RANGE_POSITIONS = 1000;

export interface RangeSliderOptions {
  label: string;
  value: readonly [number, number];
  /** Value at a slider position in 0..1, and back. */
  fromPosition: (p: number) => number;
  toPosition: (v: number) => number;
  /** Smallest and largest value, for typing. */
  min: number;
  max: number;
  /** Decimals of a value. */
  digits: number;
  /** Rounds a value further, e.g. to a few significant digits. */
  snap?: (v: number) => number;
  onInput: (v: [number, number]) => void;
}

/** Two-thumb slider for a low-to-high range, with the ends also typeable. */
export class RangeSlider {
  readonly el: HTMLElement;
  private readonly track = h("div", { class: "range2-track" });
  private readonly lowThumb: HTMLInputElement;
  private readonly highThumb: HTMLInputElement;
  private readonly lowText: HTMLInputElement;
  private readonly highText: HTMLInputElement;
  private value: [number, number];

  constructor(private readonly opts: RangeSliderOptions) {
    this.value = [opts.value[0], opts.value[1]];
    const id = `range-${nextId++}`;
    const thumb = (end: string) =>
      h("input", { type: "range", min: 0, max: RANGE_POSITIONS, step: 1, "aria-label": `${opts.label}, ${end}` });
    const text = (end: string) =>
      h("input", {
        type: "number",
        min: opts.min,
        max: opts.max,
        step: opts.digits > 0 ? 10 ** -opts.digits : 1,
        "aria-label": `${opts.label}, ${end}`,
      });
    this.lowThumb = thumb("low");
    this.highThumb = thumb("high");
    this.lowText = text("low");
    this.highText = text("high");
    this.lowThumb.id = id;
    this.track.append(this.lowThumb, this.highThumb);
    this.el = h(
      "div",
      { class: "range2" },
      h("label", { for: id }, opts.label),
      h("span", { class: "range2-ends" }, this.lowText, h("span", { "aria-hidden": "true" }, "–"), this.highText),
      this.track,
    );
    const fromThumb = (input: HTMLInputElement) => this.round(opts.fromPosition(input.valueAsNumber / RANGE_POSITIONS));
    // The moved thumb keeps its own position: snapping it to the rounded value would undo small steps.
    this.lowThumb.addEventListener("input", () => {
      if (this.lowThumb.valueAsNumber > this.highThumb.valueAsNumber) this.lowThumb.valueAsNumber = this.highThumb.valueAsNumber;
      this.set([Math.min(fromThumb(this.lowThumb), this.value[1]), this.value[1]], this.lowThumb);
    });
    this.highThumb.addEventListener("input", () => {
      if (this.highThumb.valueAsNumber < this.lowThumb.valueAsNumber) this.highThumb.valueAsNumber = this.lowThumb.valueAsNumber;
      this.set([this.value[0], Math.max(fromThumb(this.highThumb), this.value[0])], this.highThumb);
    });
    this.lowText.addEventListener("change", () => {
      const v = this.typed(this.lowText);
      this.set(v === null ? this.value : [v, Math.max(v, this.value[1])]);
    });
    this.highText.addEventListener("change", () => {
      const v = this.typed(this.highText);
      this.set(v === null ? this.value : [Math.min(v, this.value[0]), v]);
    });
    this.paint();
  }

  get current(): [number, number] {
    return [this.value[0], this.value[1]];
  }

  set disabled(off: boolean) {
    for (const input of [this.lowThumb, this.highThumb, this.lowText, this.highText]) input.disabled = off;
  }

  /** Shows a value without reporting it. */
  show(value: readonly [number, number]): void {
    if (value[0] === this.value[0] && value[1] === this.value[1]) return;
    this.value = [value[0], value[1]];
    this.paint();
  }

  private set(value: [number, number], moved?: HTMLInputElement): void {
    const changed = value[0] !== this.value[0] || value[1] !== this.value[1];
    this.value = value;
    this.paint(moved);
    if (changed) this.opts.onInput(this.current);
  }

  private typed(input: HTMLInputElement): number | null {
    const v = input.valueAsNumber;
    return Number.isFinite(v) ? this.round(clamp(v, this.opts.min, this.opts.max)) : null;
  }

  private round(v: number): number {
    const f = 10 ** this.opts.digits;
    const snapped = this.opts.snap?.(v) ?? v;
    return clamp(Math.round(snapped * f) / f, this.opts.min, this.opts.max);
  }

  private paint(moved?: HTMLInputElement): void {
    const [lo, hi] = this.value;
    const pos = (v: number) => clamp(this.opts.toPosition(v), 0, 1);
    if (moved !== this.lowThumb) this.lowThumb.valueAsNumber = Math.round(pos(lo) * RANGE_POSITIONS);
    if (moved !== this.highThumb) this.highThumb.valueAsNumber = Math.round(pos(hi) * RANGE_POSITIONS);
    // Both thumbs at the right end: only the low one can still move, so it goes on top.
    this.lowThumb.classList.toggle("top", pos(lo) > 0.5);
    this.track.style.setProperty("--lo", String(pos(lo)));
    this.track.style.setProperty("--hi", String(pos(hi)));
    const text = (v: number) => v.toFixed(this.opts.digits);
    if (document.activeElement !== this.lowText) this.lowText.value = text(lo);
    if (document.activeElement !== this.highText) this.highText.value = text(hi);
    this.lowThumb.setAttribute("aria-valuetext", text(lo));
    this.highThumb.setAttribute("aria-valuetext", text(hi));
  }
}
