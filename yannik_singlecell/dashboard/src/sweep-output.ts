import { Segmented, Slider } from "./controls";
import type { SweepRequest } from "./protocol";
import { fmtCompact, fmtInt, h, loadPref, savePref, setText } from "./util";

/** Largest `rnn_hidden` (`MAX_RNN_HIDDEN` in crates/sim-core/src/rnn.rs). */
const MAX_NEURONS = 256;
const MAX_CHECKPOINTS = 10_000;
/** Size of one full checkpoint of the default small worlds; bigger worlds take more. */
const CHECKPOINT_MB = 45;
/** Ticks per trial the server allows; 800 is what `--fast` runs. */
const MIN_TICKS = 800;
const MAX_TICKS = 40_000;
const DEFAULT_TICKS = 4000;
const ticksScale = Math.log(MAX_TICKS / MIN_TICKS);
/** Two significant digits, so the slider lands on round numbers. */
const snapTicks = (v: number): number => {
  const unit = 10 ** Math.max(2, Math.floor(Math.log10(v)) - 1);
  return Math.min(MAX_TICKS, Math.max(MIN_TICKS, Math.round(v / unit) * unit));
};

/** What a settings file and the saved preferences hold. */
export interface OutputSettings {
  /** Ticks every trial runs. */
  ticks: number;
  /** Hidden neurons per cell; null uses the server's live network. */
  neurons: number | null;
  max_checkpoints: number;
  /** Share of the run after which a second checkpoint is kept; 0 for none. */
  mid_checkpoint: number;
  /** Edge of the final high-resolution image; 0 for none. */
  final_image_size: number;
}

/** Defaults of `flutterfly-eval sweep`. */
const DEFAULTS: OutputSettings = { ticks: DEFAULT_TICKS, neurons: null, max_checkpoints: 100, mid_checkpoint: 0.5, final_image_size: 4096 };

/** Length and network size of a new sweep's trials, and what it keeps of each: checkpoints and a
 * large image. */
export class OutputControls {
  readonly el: HTMLElement;
  private state: OutputSettings;
  private serverNeurons = 8;

  private readonly ticks: Slider;
  private readonly neurons: Slider;
  private readonly checkpoints = h("input", { type: "number", min: 1, max: MAX_CHECKPOINTS, step: 1 });
  private readonly mid: Slider;
  private readonly image: Segmented<number>;
  private readonly note = h("p", { class: "panel-note" });

  /** `legacyFast`: an older dashboard's "Fast trials" toggle was on. */
  constructor(legacyFast = false) {
    const saved = loadPref<Partial<OutputSettings> | null>("sweep.output", null);
    const ticks = legacyFast && saved?.ticks === undefined ? { ticks: MIN_TICKS } : {};
    this.state = { ...DEFAULTS, ...(valid(saved) ? saved : {}), ...ticks };

    this.ticks = new Slider({
      label: "Ticks per trial",
      min: 0,
      max: 1,
      step: 0.005,
      value: this.state.ticks,
      format: (v) => `${fmtCompact(v)}${v === DEFAULT_TICKS ? " · default" : v === MIN_TICKS ? " · fast" : ""}`,
      toPosition: (v) => Math.log(v / MIN_TICKS) / ticksScale,
      fromPosition: (p) => snapTicks(MIN_TICKS * Math.exp(p * ticksScale)),
      onInput: (ticks) => this.edit({ ticks }),
    });

    this.neurons = new Slider({
      label: "Neurons per cell",
      min: 8,
      max: MAX_NEURONS,
      step: 8,
      value: this.state.neurons ?? this.serverNeurons,
      format: (v) => (v === this.serverNeurons ? `${v} · live worlds` : String(v)),
      onInput: (v) => this.edit({ neurons: v === this.serverNeurons ? null : v }),
    });
    this.checkpoints.valueAsNumber = this.state.max_checkpoints;
    this.checkpoints.addEventListener("change", () => {
      const n = Math.round(this.checkpoints.valueAsNumber);
      if (n >= 1 && n <= MAX_CHECKPOINTS) this.edit({ max_checkpoints: n });
      else this.checkpoints.valueAsNumber = this.state.max_checkpoints;
    });
    this.mid = new Slider({
      label: "Mid-run checkpoint",
      min: 0,
      max: 0.9,
      step: 0.05,
      value: this.state.mid_checkpoint,
      format: (v) => (v === 0 ? "off" : `at ${Math.round(v * 100)}% of the run`),
      onInput: (mid_checkpoint) => this.edit({ mid_checkpoint }),
    });
    this.image = new Segmented<number>(
      "Final world image",
      [
        [0, "Off"],
        [2048, "2K"],
        [4096, "4K"],
        [8192, "8K"],
      ],
      this.state.final_image_size,
      (final_image_size) => this.edit({ final_image_size }),
    );

    this.el = h(
      "div",
      { class: "sweep-output" },
      this.ticks.el,
      this.neurons.el,
      h("label", { class: "field" }, h("span", { class: "field-label" }, "Checkpoints to keep"), this.checkpoints),
      this.mid.el,
      this.image.el,
      this.note,
    );
    this.paint();
  }

  /** The network of the server's live worlds, from the sweep status. */
  setServerNeurons(n: number | undefined): void {
    if (!n || n === this.serverNeurons) return;
    this.serverNeurons = n;
    if (this.state.neurons === n) this.state = { ...this.state, neurons: null };
    this.paint();
  }

  settings(): OutputSettings {
    return { ...this.state };
  }

  /** Takes over imported settings; false if they are not output settings. */
  apply(settings: unknown): boolean {
    if (!valid(settings)) return false;
    this.state = { ...DEFAULTS, ...(settings as Partial<OutputSettings>) };
    this.save();
    return true;
  }

  request(): Pick<SweepRequest, "ticks" | "neurons" | "max_checkpoints" | "final_image_size" | "mid_checkpoint"> {
    const { ticks, neurons, max_checkpoints, final_image_size, mid_checkpoint } = this.state;
    return { ticks, ...(neurons === null ? {} : { neurons }), max_checkpoints, final_image_size, mid_checkpoint };
  }

  private edit(change: Partial<OutputSettings>): void {
    this.state = { ...this.state, ...change };
    this.save();
  }

  private save(): void {
    savePref("sweep.output", this.state);
    this.paint();
  }

  private paint(): void {
    const s = this.state;
    for (const control of [this.ticks, this.neurons, this.mid, this.image]) control.release();
    this.ticks.sync(s.ticks);
    this.neurons.sync(s.neurons ?? this.serverNeurons);
    this.mid.sync(s.mid_checkpoint);
    this.image.sync(s.final_image_size);
    if (document.activeElement !== this.checkpoints) this.checkpoints.valueAsNumber = s.max_checkpoints;
    const perEntry = s.mid_checkpoint > 0 ? 2 : 1;
    const gb = (s.max_checkpoints * perEntry * CHECKPOINT_MB) / 1000;
    const parts = [
      `About five overview images per trial${s.ticks < 2000 ? ", eval maps every 100 ticks" : ""}.`,
      `Up to ${fmtInt(s.max_checkpoints * perEntry)} checkpoint files, about ${gb < 10 ? gb.toFixed(1) : Math.round(gb)} GB at the default world size (bigger worlds take more).`,
      "Active worlds keep theirs before retired ones; kept worlds are never cleared.",
    ];
    if (s.neurons !== null) {
      parts.push("Archive worlds of another network size pass on their physics but no DNA, until there are a few of this size to breed from.");
    }
    setText(this.note, parts.join(" "));
  }
}

function valid(value: unknown): boolean {
  if (!value || typeof value !== "object") return false;
  const s = value as Partial<OutputSettings>;
  const int = (v: unknown): v is number => typeof v === "number" && Number.isInteger(v);
  return (
    (s.ticks === undefined || (int(s.ticks) && s.ticks >= MIN_TICKS && s.ticks <= MAX_TICKS)) &&
    (s.neurons === undefined || s.neurons === null || (int(s.neurons) && s.neurons >= 8 && s.neurons <= MAX_NEURONS && s.neurons % 8 === 0)) &&
    (s.max_checkpoints === undefined || (int(s.max_checkpoints) && s.max_checkpoints >= 1 && s.max_checkpoints <= MAX_CHECKPOINTS)) &&
    (s.mid_checkpoint === undefined || (typeof s.mid_checkpoint === "number" && s.mid_checkpoint >= 0 && s.mid_checkpoint <= 0.95)) &&
    (s.final_image_size === undefined || (int(s.final_image_size) && [0, 2048, 4096, 8192].includes(s.final_image_size)))
  );
}
