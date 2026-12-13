import { Segmented } from "./controls";
import type {
  CellInspect,
  ClientMessage,
  ExperimentTelemetry,
  ForkPreviewReply,
  ForkView,
  Intervention,
  InterventionRecord,
  Keep,
  StatusMessage,
  Target,
  Telemetry,
} from "./protocol";
import type { Stage } from "./stage";
import { fmtFixed, fmtInt, h, setText, throttle } from "./util";

type Kind = Intervention["kind"];
type Awaiting = "create" | "replay" | "retry" | "end" | "save" | "load" | null;

const KINDS = [
  ["nudge", "Nudge"],
  ["move", "Move"],
  ["rotate", "Rotate"],
  ["mutate_weight", "Weight"],
  ["mutate_adhesion", "Adhesion"],
  ["kill", "Kill"],
  ["clone", "Clone"],
] as const satisfies readonly (readonly [Kind, string])[];
const NUDGES = [
  [1, "1%"],
  [10, "10%"],
  [100, "100%"],
] as const;
const WEIGHT_CHOICES = [
  ["thrust", "Thrust"],
  ["random", "Random"],
  ["index", "Index"],
] as const;
const CHANNELS = [
  [0, "X"],
  [1, "Y"],
  [2, "Z"],
  [3, "Polarity"],
] as const;
const CHANNEL_NAMES = ["Adhesion X", "Adhesion Y", "Adhesion Z", "Polarity bias"] as const;
const VIEWS = [
  ["both", "Both"],
  ["original", "Original"],
  ["altered", "Altered"],
] as const satisfies readonly (readonly [ForkView, string])[];
const PREVIEW_MS = 120;

/** What the form holds for every kind, so switching kinds keeps the numbers. */
interface Form {
  kind: Kind;
  nudgePercent: number;
  nudgeAngle: number;
  move: [number, number] | null;
  degrees: number;
  weightChoice: "thrust" | "random" | "index";
  weightIndex: number;
  weightSeed: number;
  weightDelta: number;
  channel: 0 | 1 | 2 | 3;
  adhesionDelta: number;
  cloneDx: number;
  cloneDy: number;
}

const DEFAULT_FORM: Form = {
  kind: "rotate",
  nudgePercent: 1,
  nudgeAngle: 0,
  move: null,
  degrees: 1,
  weightChoice: "thrust",
  weightIndex: 0,
  weightSeed: 1,
  weightDelta: 1,
  channel: 0,
  adhesionDelta: 1,
  cloneDx: 1,
  cloneDy: 0,
};

export interface ForkActions {
  send(msg: ClientMessage): boolean;
  /** Pauses the live world. */
  pause(): void;
  /** Asks again for the cell under the last right-clicked pixel. */
  reinspect(): void;
  openVideo(): void;
  info(message: string): void;
  error(message: string): void;
  /** The saved experiments may have changed. */
  savedChanged(): void;
}

/**
 * Choosing a cell and an intervention, and the bar that steers a running experiment. Nothing is
 * changed in the world until "Fork & Play"; previews are resolved by the server on the paused world.
 */
export class ForkController {
  readonly panel = h("aside", { id: "fork-panel", "aria-label": "Change one cell", hidden: true });
  readonly bar = h("section", { id: "experiment", "aria-label": "Experiment", hidden: true });
  private readonly form: Form = { ...DEFAULT_FORM };
  private target: Target | null = null;
  private cell: CellInspect | null = null;
  /** Waiting for the pause before asking for the chosen cell again. */
  private repick = false;
  /** The cell "Fork from this cell" named, which the second reading must find again. */
  private wanted: number | null = null;
  private awaiting: Awaiting = null;
  private retryWith: { target: Target; action: Intervention; pos: [number, number] } | null = null;
  private telemetry: Telemetry | null = null;
  private experiment: ExperimentTelemetry | null = null;
  private lastId: number | null = null;
  private flashNext = false;
  private previewOk = false;

  // Panel parts
  private readonly title = h("h2", {}, "Change one cell");
  private readonly cellLine = h("p", { class: "note" });
  private readonly body = h("div", { class: "fork-body" });
  private readonly params = h("div", { class: "fork-params" });
  private readonly previewTitle = h("p", { class: "fork-preview" });
  private readonly previewDetail = h("p", { class: "note fork-detail" });
  private readonly goButton = h("button", { type: "button", class: "primary" }, "Fork & Play");
  private readonly randomButton = h(
    "button",
    { type: "button", title: "Pick a random kind and size of change for this cell, as random-tries does" },
    "Random change",
  );
  private readonly kind: Segmented<Kind>;
  private readonly kindButtons: Map<Kind, HTMLButtonElement> = new Map();

  // Bar parts
  private readonly barText = h("span", { class: "experiment-text" });
  private readonly barTicks = h("span", { class: "value experiment-ticks" });
  private readonly capacity = h("span", { class: "chip chip-warn", hidden: true }, "World full");
  private readonly view: Segmented<ForkView>;
  private readonly endMenu = h("div", { class: "menu", hidden: true, role: "menu" });

  private readonly preview = throttle(() => this.requestPreview(), PREVIEW_MS);

  constructor(
    private readonly stage: Stage,
    private readonly actions: ForkActions,
  ) {
    this.kind = new Segmented("Change", KINDS, this.form.kind, (kind) => {
      this.form.kind = kind;
      this.paintParams();
      this.changed();
    });
    for (const button of this.kind.el.querySelectorAll("button")) {
      const entry = KINDS.find(([, label]) => label === button.textContent);
      if (entry) this.kindButtons.set(entry[0], button);
    }
    const close = h("button", { type: "button", class: "icon-button", "aria-label": "Cancel" }, "×");
    close.addEventListener("click", () => this.cancel());
    const cancel = h("button", { type: "button" }, "Cancel");
    cancel.addEventListener("click", () => this.cancel());
    this.goButton.addEventListener("click", () => this.create());
    this.randomButton.addEventListener("click", () => this.randomize());
    this.body.append(
      this.cellLine,
      this.kind.el,
      this.params,
      h("div", { class: "row" }, this.randomButton),
      h("div", { class: "fork-preview-box" }, this.previewTitle, this.previewDetail),
      h("div", { class: "row" }, cancel, this.goButton),
    );
    this.panel.append(h("header", {}, this.title, close), this.body);

    this.view = new Segmented("View", VIEWS, "both", (view) => this.actions.send({ type: "fork_view", view }));
    this.view.el.classList.add("experiment-view");
    const button = (label: string, title: string, onClick: () => void) => {
      const b = h("button", { type: "button", title }, label);
      b.addEventListener("click", onClick);
      return b;
    };
    const end = button("End…", "Choose which world carries on", () => {
      this.endMenu.hidden = !this.endMenu.hidden;
    });
    const keep = (label: string, value: Keep, note: string) => {
      const b = h("button", { type: "button", role: "menuitem" }, h("strong", {}, label), h("span", {}, note));
      b.addEventListener("click", () => {
        this.endMenu.hidden = true;
        this.end(value);
      });
      return b;
    };
    this.endMenu.append(
      keep("Continue original", "original", "Drop the altered world"),
      keep("Continue altered", "altered", "The altered world becomes the world"),
      keep("Return to fork point", "fork_point", "Back to before the change"),
    );
    document.addEventListener("pointerdown", (e) => {
      if (!this.endMenu.hidden && !this.endMenu.parentElement?.contains(e.target as Node)) this.endMenu.hidden = true;
    });
    this.bar.append(
      h("span", { class: "experiment-dots", "aria-hidden": "true" }, h("span", {}), h("span", {})),
      h("span", { class: "experiment-what" }, this.barText, this.barTicks),
      this.capacity,
      this.view.el,
      button("Replay", "Both worlds again from the fork, with the same change", () => this.replay()),
      button("Try another", "Back to the fork point to choose another change", () => this.retry()),
      button("Save", "Save the fork point and the change", () => this.save()),
      button("Video", "Export a video of the experiment", () => this.actions.openVideo()),
      h("span", { class: "menu-anchor" }, end, this.endMenu),
    );
    this.paintParams();
  }

  get open(): boolean {
    return !this.panel.hidden;
  }

  get running(): boolean {
    return this.experiment !== null;
  }

  // --- Choosing a cell ------------------------------------------------------------------------

  /** "Fork world": pause and wait for a right-click on a cell. */
  beginPick(): void {
    if (this.experiment) return;
    this.actions.pause();
    this.repick = false;
    this.target = null;
    this.cell = null;
    this.stage.setSelection(null);
    this.stage.setGhost(null);
    this.showPanel();
  }

  /** "Fork from this cell" on the inspector card. */
  forkFrom(cell: CellInspect): void {
    if (this.experiment || cell.world !== "main" || !cell.alive) return;
    const t = this.telemetry;
    if (t?.paused && t.tick === cell.tick) {
      this.choose(cell);
      return;
    }
    // The world was running: the cell has moved on by the time it is paused. Pause, then read the
    // cell under the same pixel again.
    this.actions.pause();
    this.repick = true;
    this.wanted = cell.cell_id;
    this.target = null;
    this.cell = null;
    this.showPanel();
  }

  /** Every inspector reply; returns true when the panel took it. A right-click there picks. */
  onInspect(cell: CellInspect): boolean {
    if (!this.open || this.experiment) return false;
    const wanted = this.wanted;
    this.wanted = null;
    if (!cell.alive || cell.world !== "main") {
      setText(this.previewTitle, "No living cell there");
      setText(this.previewDetail, "Zoom in and right-click a cell body.");
      return true;
    }
    if (wanted !== null && cell.cell_id !== wanted) {
      setText(this.previewTitle, `Cell #${wanted} moved before the world paused`);
      setText(this.previewDetail, "Right-click it again where it is now.");
      return true;
    }
    this.choose(cell);
    return true;
  }

  onStageClick(x: number, y: number): void {
    if (!this.open || !this.target || this.form.kind !== "move") return;
    this.form.move = [x, y];
    this.stage.setGhost(this.form.move);
    this.paintParams();
    this.changed();
  }

  cancel(): void {
    this.repick = false;
    this.wanted = null;
    this.target = null;
    this.cell = null;
    this.panel.hidden = true;
    this.stage.setSelection(null);
    this.stage.setGhost(null);
  }

  /** New connection or GPU: everything that was pending is lost. */
  reset(): void {
    this.cancel();
    this.awaiting = null;
    this.retryWith = null;
    this.lastId = null;
    this.experiment = null;
    this.telemetry = null;
    this.bar.hidden = true;
  }

  private choose(cell: CellInspect): void {
    this.repick = false;
    this.cell = cell;
    this.target = { tick: cell.tick, slot: cell.slot_id, cell_id: cell.cell_id };
    this.stage.setSelection(cell.pos);
    if (this.form.kind === "move" && !this.form.move) this.form.move = [cell.pos[0], cell.pos[1]];
    this.showPanel();
    this.changed();
  }

  private showPanel(): void {
    this.panel.hidden = false;
    this.randomButton.disabled = !this.target;
    this.endMenu.hidden = true;
    this.paintHeader();
    this.paintParams();
    if (!this.target) {
      this.previewOk = false;
      setText(this.previewTitle, this.repick ? "Pausing to read the cell again…" : "Right-click a cell to choose it.");
      setText(this.previewDetail, "The world is paused. Nothing changes until you fork.");
      this.goButton.disabled = true;
    }
  }

  private paintHeader(): void {
    const c = this.cell;
    setText(this.title, c ? `Cell #${c.cell_id}` : "Fork world");
    setText(
      this.cellLine,
      c ? `Slot ${c.slot_id} · tick ${fmtInt(c.tick)} · at ${fmtFixed(c.pos[0], 1)}, ${fmtFixed(c.pos[1], 1)}` : "",
    );
    this.kind.el.hidden = !c;
    this.params.hidden = !c;
  }

  // --- Telemetry and replies -------------------------------------------------------------------

  setTelemetry(t: Telemetry): void {
    const previous = this.telemetry;
    this.telemetry = t;
    const exp = t.experiment ?? null;
    this.experiment = exp;
    const adhesion = t.physics.adhesion;
    const adhesionButton = this.kindButtons.get("mutate_adhesion");
    if (adhesionButton) {
      adhesionButton.disabled = !adhesion;
      adhesionButton.title = adhesion ? "" : "Contact adhesion is off in this world";
    }
    if (!adhesion && this.form.kind === "mutate_adhesion") this.kind.commit("rotate");

    if (this.repick && t.paused && previous?.paused) {
      this.repick = false;
      this.actions.reinspect();
    }
    // The world moved on under the panel: the selection no longer names a cell of this tick.
    // (Telemetry sent just before the cell was read may still be a tick behind.)
    const target = this.target;
    if (target && !exp && this.awaiting === null && (t.tick > target.tick || (t.paused && t.tick !== target.tick))) {
      this.target = null;
      this.cell = null;
      this.stage.setSelection(null);
      this.stage.setGhost(null);
      this.showPanel();
      setText(this.previewTitle, "The world moved on. Right-click the cell again.");
      setText(this.previewDetail, t.paused ? "The world is paused." : "Pause first (Space), then choose the cell.");
    }

    if (exp) {
      if (this.open && this.awaiting !== "create") this.cancel();
      this.bar.hidden = false;
      setText(this.barText, exp.description);
      setText(this.barTicks, `+${fmtInt(exp.elapsed)} ticks`);
      this.view.sync(exp.view);
      this.capacity.hidden = !exp.capacity_warning;
      this.capacity.title = `A world reached its ${fmtInt(exp.max_cells)} cell slots: births now compete for free slots everywhere.`;
      if (exp.id !== this.lastId) {
        if (this.flashNext || exp.elapsed < 30) this.stage.flashIntervention(focusOf(exp.record));
        this.flashNext = false;
        this.lastId = exp.id;
      }
    } else {
      this.bar.hidden = true;
      this.endMenu.hidden = true;
      this.lastId = null;
    }
  }

  onPreview(reply: ForkPreviewReply): void {
    if (!this.target) return;
    this.previewOk = reply.ok && reply.record !== null;
    this.goButton.disabled = !this.previewOk || this.awaiting !== null;
    if (reply.ok && reply.record) {
      setText(this.previewTitle, reply.description);
      setText(this.previewDetail, detail(reply.record));
    } else {
      setText(this.previewTitle, "Not possible");
      setText(this.previewDetail, reply.description);
    }
  }

  /** Status replies to fork commands. Returns true when the reply was one. */
  onStatus(msg: StatusMessage): boolean {
    const awaiting = this.awaiting;
    if (!awaiting) return false;
    this.awaiting = null;
    switch (awaiting) {
      case "create":
        this.goButton.disabled = !this.previewOk;
        if (msg.ok) {
          this.flashNext = true;
          this.cancel();
        } else {
          setText(this.previewTitle, "The fork failed");
          setText(this.previewDetail, msg.message);
        }
        break;
      case "replay":
        if (msg.ok) this.flashNext = true;
        break;
      case "retry": {
        const retry = this.retryWith;
        this.retryWith = null;
        if (msg.ok && retry) {
          this.experiment = null;
          this.bar.hidden = true;
          this.applyAction(retry.action);
          this.cell = null;
          this.target = retry.target;
          this.stage.setSelection(retry.pos);
          this.panel.hidden = false;
          this.paintHeader();
          setText(this.title, `Cell #${retry.target.cell_id}`);
          setText(this.cellLine, `Slot ${retry.target.slot} · tick ${fmtInt(retry.target.tick)} · back at the fork point`);
          this.kind.el.hidden = false;
          this.params.hidden = false;
          this.paintParams();
          this.changed();
        }
        break;
      }
      case "save":
      case "load":
        if (msg.ok) this.actions.savedChanged();
        break;
      case "end":
        break;
    }
    return true;
  }

  // --- Commands -------------------------------------------------------------------------------

  load(id: string): void {
    if (this.actions.send({ type: "fork_load", id })) this.awaiting = "load";
  }

  /** Opens a finished random try at its fork point. */
  openTry(run: string, index: number): void {
    if (this.actions.send({ type: "fork_open_try", run, index })) this.awaiting = "load";
  }

  private create(): void {
    const intervention = this.intervention();
    if (!this.target || !intervention || !this.previewOk) return;
    if (!this.actions.send({ type: "fork_create", target: this.target, intervention })) return;
    this.awaiting = "create";
    this.goButton.disabled = true;
    setText(this.previewDetail, "Splitting the world…");
  }

  private replay(): void {
    if (this.actions.send({ type: "fork_replay" })) this.awaiting = "replay";
  }

  private retry(): void {
    const exp = this.experiment;
    if (!exp) return;
    const r = exp.record;
    this.retryWith = {
      target: { tick: r.tick, slot: r.slot, cell_id: r.cell_id },
      action: r.action,
      pos: r.position,
    };
    if (this.actions.send({ type: "fork_end", keep: "fork_point" })) this.awaiting = "retry";
  }

  private end(keep: Keep): void {
    if (this.actions.send({ type: "fork_end", keep })) this.awaiting = "end";
  }

  private save(): void {
    const name = window.prompt("Name of the saved experiment (optional)", "");
    if (name === null) return;
    const trimmed = name.trim();
    if (this.actions.send(trimmed ? { type: "fork_save", name: trimmed } : { type: "fork_save" })) {
      this.awaiting = "save";
    }
  }

  private changed(): void {
    this.randomButton.disabled = !this.target;
    this.previewOk = false;
    this.goButton.disabled = true;
    if (!this.target) return;
    setText(this.previewDetail, "Working out the change…");
    this.preview();
  }

  /**
   * Fills the form with a random change for the chosen cell, with the sizes `random-tries` uses
   * (log-uniform, from imperceptible to large). Moves are left out: a nudge covers up to a diameter.
   */
  private randomize(): void {
    if (!this.target) return;
    const f = this.form;
    const kinds: Kind[] = ["nudge", "rotate", "mutate_weight", "kill", "clone"];
    if (this.telemetry?.physics.adhesion) kinds.push("mutate_adhesion");
    const kind = pick(kinds);
    const direction = Math.floor(Math.random() * 360);
    switch (kind) {
      case "nudge":
        f.nudgePercent = significant(logUniform(0.1, 100));
        f.nudgeAngle = direction;
        break;
      case "rotate":
        f.degrees = Math.round(logUniform(0.1, 30) * 100) / 100 * sign();
        break;
      case "mutate_weight":
        f.weightChoice = "random";
        f.weightSeed = Math.floor(Math.random() * 2 ** 32);
        f.weightDelta = smallDelta();
        break;
      case "mutate_adhesion":
        f.channel = pick([0, 1, 2, 3] as const);
        f.adhesionDelta = smallDelta();
        break;
      case "clone": {
        const a = (direction * Math.PI) / 180;
        f.cloneDx = Math.round(Math.cos(a) * 1000) / 1000;
        f.cloneDy = Math.round(Math.sin(a) * 1000) / 1000;
        break;
      }
      default:
        break;
    }
    f.kind = kind;
    // Repaints the parameters and previews the change.
    this.kind.commit(kind);
  }

  private requestPreview(): void {
    const intervention = this.intervention();
    if (!this.target) return;
    if (!intervention) {
      setText(this.previewTitle, "Choose a destination");
      setText(this.previewDetail, "Click the picture where the cell should go.");
      return;
    }
    this.actions.send({ type: "fork_preview", target: this.target, intervention });
  }

  private intervention(): Intervention | null {
    const f = this.form;
    switch (f.kind) {
      case "nudge": {
        const a = (f.nudgeAngle * Math.PI) / 180;
        const d = f.nudgePercent / 100;
        return { kind: "nudge", dx: round(d * Math.cos(a)), dy: round(d * Math.sin(a)) };
      }
      case "move":
        return f.move ? { kind: "move", to: f.move } : null;
      case "rotate":
        return { kind: "rotate", degrees: f.degrees };
      case "mutate_weight":
        return {
          kind: "mutate_weight",
          choice:
            f.weightChoice === "thrust"
              ? { kind: "thrust" }
              : f.weightChoice === "random"
                ? { kind: "random", seed: f.weightSeed }
                : { kind: "index", index: f.weightIndex },
          delta: f.weightDelta,
        };
      case "mutate_adhesion":
        return { kind: "mutate_adhesion", channel: f.channel, delta: f.adhesionDelta };
      case "kill":
        return { kind: "kill" };
      case "clone":
        return { kind: "clone", dx: f.cloneDx, dy: f.cloneDy };
    }
  }

  /** Prefills the form, e.g. to try a variation of the last change. */
  private applyAction(a: Intervention): void {
    const f = this.form;
    f.kind = a.kind;
    switch (a.kind) {
      case "nudge": {
        f.nudgePercent = round(Math.hypot(a.dx, a.dy) * 100);
        f.nudgeAngle = Math.round(((Math.atan2(a.dy, a.dx) * 180) / Math.PI + 360) % 360);
        break;
      }
      case "move":
        f.move = a.to;
        break;
      case "rotate":
        f.degrees = a.degrees;
        break;
      case "mutate_weight":
        f.weightDelta = a.delta;
        f.weightChoice = a.choice.kind;
        if (a.choice.kind === "random") f.weightSeed = a.choice.seed;
        if (a.choice.kind === "index") f.weightIndex = a.choice.index;
        break;
      case "mutate_adhesion":
        f.channel = a.channel;
        f.adhesionDelta = a.delta;
        break;
      case "clone":
        f.cloneDx = a.dx;
        f.cloneDy = a.dy;
        break;
      case "kill":
        break;
    }
    this.kind.commit(f.kind);
    if (f.kind === "move") this.stage.setGhost(f.move);
  }

  // --- Parameters -----------------------------------------------------------------------------

  private paintParams(): void {
    const f = this.form;
    if (f.kind !== "move") this.stage.setGhost(null);
    else this.stage.setGhost(this.target ? f.move : null);
    const set = (patch: Partial<Form>) => {
      Object.assign(f, patch);
      this.changed();
    };
    const parts: HTMLElement[] = [];
    switch (f.kind) {
      case "nudge":
        parts.push(
          new Segmented("Distance (of a diameter)", NUDGES, nearestPreset(f.nudgePercent), (v) => {
            set({ nudgePercent: v });
            this.paintParams();
          }).el,
          h("div", { class: "row" },
            numberField("Distance %", f.nudgePercent, 0.001, 1000, 0.1, (v) => set({ nudgePercent: v })),
            numberField("Direction °", f.nudgeAngle, -360, 360, 1, (v) => set({ nudgeAngle: v })),
          ),
          note("Moves the cell and nothing else: velocity, polarity, genome and state stay. 0° is to the right, 90° down."),
        );
        break;
      case "move":
        parts.push(
          note("Click the picture where the cell should go."),
          h("div", { class: "row" },
            numberField("X", f.move?.[0] ?? NaN, -1e6, 1e6, 0.1, (v) => {
              f.move = [v, f.move?.[1] ?? this.cell?.pos[1] ?? 0];
              this.stage.setGhost(f.move);
              this.changed();
            }),
            numberField("Y", f.move?.[1] ?? NaN, -1e6, 1e6, 0.1, (v) => {
              f.move = [f.move?.[0] ?? this.cell?.pos[0] ?? 0, v];
              this.stage.setGhost(f.move);
              this.changed();
            }),
          ),
        );
        break;
      case "rotate":
        parts.push(
          new Segmented("Angle", [[1, "1°"], [5, "5°"], [30, "30°"], [90, "90°"]] as const, nearestOf([1, 5, 30, 90], f.degrees), (v) => {
            set({ degrees: v });
            this.paintParams();
          }).el,
          numberField("Degrees (counter-clockwise)", f.degrees, -360, 360, 0.1, (v) => set({ degrees: v })),
          note("Turns the cell's polarity, keeping its length. Velocity is untouched."),
        );
        break;
      case "mutate_weight":
        parts.push(
          new Segmented("Weight", WEIGHT_CHOICES, f.weightChoice, (v) => {
            set({ weightChoice: v });
            this.paintParams();
          }).el,
          h("div", { class: "row" },
            f.weightChoice === "index"
              ? numberField("Index", f.weightIndex, 0, 1e9, 1, (v) => set({ weightIndex: Math.max(0, Math.round(v)) }))
              : f.weightChoice === "random"
                ? numberField("Seed", f.weightSeed, 0, 2 ** 53, 1, (v) => set({ weightSeed: Math.max(0, Math.round(v)) }))
                : h("span", {}),
            numberField("Change", f.weightDelta, -127, 127, 1, (v) => set({ weightDelta: clampI8(v) })),
          ),
          note(f.weightChoice === "thrust"
            ? "The thrust output's connection from the most active neuron, as in Phase 0."
            : f.weightChoice === "random"
              ? "A weight of the core network, picked from the seed."
              : "Byte of the genome, counted from its start."),
        );
        break;
      case "mutate_adhesion":
        parts.push(
          new Segmented("Output bias", CHANNELS, f.channel, (v) => set({ channel: v })).el,
          numberField("Change", f.adhesionDelta, -127, 127, 1, (v) => set({ adhesionDelta: clampI8(v) })),
          note("A genetic change: what the cell shows follows over the next ticks, and daughters inherit it."),
        );
        break;
      case "kill":
        parts.push(note("Removes the cell at once, without a corpse or released energy."));
        break;
      case "clone":
        parts.push(
          h("div", { class: "row" },
            numberField("Offset X (diameters)", f.cloneDx, -100, 100, 0.1, (v) => set({ cloneDx: v })),
            numberField("Offset Y (diameters)", f.cloneDy, -100, 100, 0.1, (v) => set({ cloneDy: v })),
          ),
          note("Copies genome, state and adhesion into a free slot with a new id. Never replaces a living cell."),
        );
        break;
    }
    this.params.replaceChildren(...parts);
  }
}

function focusOf(r: InterventionRecord): [number, number] {
  switch (r.change.kind) {
    case "moved":
      return r.change.to;
    case "added":
      return r.change.pos;
    default:
      return r.position;
  }
}

/** The exact before and after of a resolved change. */
function detail(r: InterventionRecord): string {
  const c = r.change;
  const at = (p: [number, number]) => `(${fmtFixed(p[0], 2)}, ${fmtFixed(p[1], 2)})`;
  const heading = (p: [number, number]) => `${fmtFixed((Math.atan2(p[1], p[0]) * 180) / Math.PI, 2)}°`;
  switch (c.kind) {
    case "moved":
      return `Position ${at(c.from)} → ${at(c.to)}`;
    case "rotated":
      return `Polarity heading ${heading(c.from)} → ${heading(c.to)}`;
    case "weight": {
      const name = r.action.kind === "mutate_adhesion" ? `${CHANNEL_NAMES[r.action.channel]} bias (weight ${c.index})` : `Neural weight ${c.index}`;
      return `${name}: ${c.before} → ${c.after}`;
    }
    case "removed":
      return `Slot ${r.slot} is freed`;
    case "added":
      return `New cell #${c.id} in slot ${c.slot} at ${at(c.pos)}`;
  }
}

function numberField(
  label: string,
  value: number,
  min: number,
  max: number,
  step: number,
  onChange: (v: number) => void,
): HTMLElement {
  const input = h("input", {
    type: "number",
    min,
    max,
    step,
    value: Number.isFinite(value) ? String(value) : "",
    "aria-label": label,
  });
  input.addEventListener("input", () => {
    const v = input.valueAsNumber;
    if (Number.isFinite(v)) onChange(v);
  });
  return h("label", { class: "field" }, h("span", { class: "field-label" }, label), input);
}

function note(text: string): HTMLElement {
  return h("p", { class: "note" }, text);
}

function pick<T>(options: readonly T[]): T {
  return options[Math.floor(Math.random() * options.length)]!;
}

function logUniform(lo: number, hi: number): number {
  return lo * (hi / lo) ** Math.random();
}

function sign(): number {
  return Math.random() < 0.5 ? 1 : -1;
}

/** ±1 to ±8, as random-tries changes weights. */
function smallDelta(): number {
  return (1 + Math.floor(Math.random() * 8)) * sign();
}

/** Three significant digits. */
function significant(v: number): number {
  return Number(v.toPrecision(3));
}

function round(v: number): number {
  return Math.round(v * 1e6) / 1e6;
}

function clampI8(v: number): number {
  return Math.max(-127, Math.min(127, Math.round(v))) || 1;
}

function nearestPreset(percent: number): 1 | 10 | 100 {
  return nearestOf([1, 10, 100] as const, percent);
}

/** The preset equal to `v`, or the first one; the segmented control needs some value. */
function nearestOf<T extends number>(options: readonly T[], v: number): T {
  return options.find((o) => o === v) ?? options[0]!;
}
