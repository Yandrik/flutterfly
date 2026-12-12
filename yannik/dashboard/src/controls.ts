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
