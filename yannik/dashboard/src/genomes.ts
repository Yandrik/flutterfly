import type { ClientMessage, GenomeFile, GenomeSummary } from "./protocol";
import { fmtInt, h, setText } from "./util";

export interface GenomeActions {
  send(msg: ClientMessage): void;
  error(message: string): void;
}

/** Colour of genome `slot` under Cell colour → Genome (see `cell_sense_rnn.wgsl`). */
export function genomeColor(slot: number): string {
  const hue = (0.07 + 0.61803399 * slot) % 1;
  const [saturation, value] = [0.85, 0.9];
  const channel = (shift: number) => {
    const k = ((hue + shift) % 1) * 6 - 3;
    const pure = Math.min(1, Math.max(0, Math.abs(k) - 1));
    return Math.round(255 * value * (1 - saturation + saturation * pure));
  };
  return `rgb(${channel(0)}, ${channel(2 / 3)}, ${channel(1 / 3)})`;
}

interface Row {
  button: HTMLButtonElement;
  cells: HTMLElement;
  share: HTMLElement;
}

/** The genomes of the running world: how many cells each has, and what to do with one. */
export class GenomePanel {
  readonly el: HTMLElement;
  private readonly list = h("ol", { class: "genomes" });
  private readonly detail = h("p", { class: "note" });
  private readonly file = h("input", { type: "file", accept: ".json,application/json", hidden: true });
  private rows: Row[] = [];
  private genomes: GenomeSummary[] = [];
  private selected = 0;

  constructor(private readonly actions: GenomeActions) {
    const button = (label: string, title: string, onClick: () => void) => {
      const el = h("button", { type: "button", title }, label);
      el.addEventListener("click", onClick);
      return el;
    };
    const slot = () => this.selected;
    this.file.addEventListener("change", () => void this.importFile());
    this.el = h(
      "div",
      { class: "genome-panel" },
      this.list,
      this.detail,
      h(
        "div",
        { class: "row" },
        button("Export", "Download this genome as a JSON file", () =>
          actions.send({ type: "export_genome", slot: slot() }),
        ),
        button("Import", "Replace this genome with one from a JSON file", () => this.file.click()),
      ),
      h(
        "div",
        { class: "row" },
        button("Reroll", "Replace this genome with a new random one", () =>
          actions.send({ type: "reroll_genome", slot: slot() }),
        ),
        button("Mutate", "Change a quarter of this genome's weights a little", () =>
          actions.send({ type: "mutate_genome", sigma: 0.16, frac: 0.25, slot: slot() }),
        ),
        button("Plant", "Plant a colony: hand a patch of living cells to this genome", () =>
          actions.send({ type: "inject_genome", slot: slot() }),
        ),
      ),
      this.file,
    );
  }

  /** Hash of the genome in `slot`, for naming an exported file. */
  hashOf(slot: number): string {
    return this.genomes[slot]?.hash ?? "";
  }

  setGenomes(genomes: GenomeSummary[]): void {
    this.genomes = genomes;
    if (genomes.length !== this.rows.length) this.build(genomes.length);
    const total = genomes.reduce((sum, g) => sum + g.cells, 0);
    genomes.forEach((genome, i) => {
      const row = this.rows[i];
      if (!row) return;
      const share = total > 0 ? genome.cells / total : 0;
      setText(row.cells, fmtInt(genome.cells));
      setText(row.share, `${(share * 100).toFixed(share < 0.1 && share > 0 ? 1 : 0)}%`);
      row.button.style.setProperty("--share", `${share * 100}%`);
      row.button.classList.toggle("extinct", genome.cells === 0);
    });
    const current = genomes[this.selected];
    setText(
      this.detail,
      current
        ? `Genome ${this.selected + 1} · DNA ${current.hash.slice(0, 8)}${current.cells === 0 ? " · no cells left; plant a colony to bring it back" : ""}`
        : "",
    );
  }

  private build(count: number): void {
    this.selected = Math.min(this.selected, Math.max(0, count - 1));
    this.rows = Array.from({ length: count }, (_, i) => {
      const swatch = h("span", { class: "swatch", "aria-hidden": "true" });
      swatch.style.background = genomeColor(i);
      const cells = h("span", { class: "cells" });
      const share = h("span", { class: "share" });
      const button = h(
        "button",
        { type: "button", "aria-pressed": String(i === this.selected) },
        swatch,
        h("span", { class: "name" }, `Genome ${i + 1}`),
        cells,
        share,
      );
      button.addEventListener("click", () => this.select(i));
      return { button, cells, share };
    });
    this.list.replaceChildren(...this.rows.map((row) => h("li", {}, row.button)));
  }

  private select(slot: number): void {
    this.selected = slot;
    this.rows.forEach((row, i) => row.button.setAttribute("aria-pressed", String(i === slot)));
    this.setGenomes(this.genomes);
  }

  private async importFile(): Promise<void> {
    const file = this.file.files?.[0];
    // Cleared so that picking the same file again fires `change` again.
    this.file.value = "";
    if (!file) return;
    let genome: GenomeFile;
    try {
      genome = JSON.parse(await file.text()) as GenomeFile;
    } catch {
      this.actions.error(`${file.name} is not a JSON file.`);
      return;
    }
    if (!Array.isArray(genome?.weights) || typeof genome.rnn_hidden !== "number") {
      this.actions.error(`${file.name} is not a genome file (no network size or weights).`);
      return;
    }
    this.actions.send({ type: "import_genome", slot: this.selected, genome });
  }
}
