import { h, setText } from "./util";

/** Same limit as the server and the evaluator's `--tags`. */
export const MAX_TAG_CHARS = 40;

/** A tag as the server stores it: inner whitespace collapsed, no commas; empty if nothing is left. */
export function cleanTag(text: string): string {
  return text.replace(/,/g, " ").split(/\s+/).filter(Boolean).join(" ").slice(0, MAX_TAG_CHARS).trim();
}

/** Every tag in `lists`, most used first, then by name. */
export function tagCounts(lists: Iterable<readonly string[]>): [tag: string, count: number][] {
  const counts = new Map<string, number>();
  for (const tags of lists) for (const tag of tags) counts.set(tag, (counts.get(tag) ?? 0) + 1);
  return [...counts].sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]));
}

let lists = 0;

/** A text field that suggests the tags in use; Enter, a comma or "Add" takes what was typed. */
export class TagInput {
  readonly el: HTMLElement;
  readonly input: HTMLInputElement;
  private readonly list = h("datalist", { id: `tag-list-${++lists}` });

  constructor(
    placeholder: string,
    private readonly known: () => readonly string[],
    private readonly onTag: (tag: string) => void,
    addLabel = "Add",
  ) {
    this.input = h("input", {
      type: "text",
      placeholder,
      autocomplete: "off",
      spellcheck: false,
      maxLength: MAX_TAG_CHARS,
      enterKeyHint: "done",
      "aria-label": placeholder,
    });
    this.input.setAttribute("list", this.list.id);
    const add = h("button", { type: "button" }, addLabel);
    add.addEventListener("click", () => this.take());
    this.input.addEventListener("focus", () => this.suggest());
    this.input.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === ",") {
        e.preventDefault();
        this.take();
      }
    });
    this.el = h("div", { class: "tag-input" }, this.input, add, this.list);
  }

  /** Refreshes the suggestions, e.g. after tags changed elsewhere. */
  suggest(): void {
    const options = this.known();
    const key = options.join("\n");
    if (this.list.dataset.key === key) return;
    this.list.dataset.key = key;
    this.list.replaceChildren(...options.map((tag) => h("option", { value: tag })));
  }

  private take(): void {
    const tag = cleanTag(this.input.value);
    this.input.value = "";
    if (tag) this.onTag(tag);
  }
}

/** Removable chips for a set of tags, plus a field to add more. */
export class TagEditor {
  readonly el: HTMLElement;
  private readonly chips = h("div", { class: "tag-chips" });
  private readonly empty = h("span", { class: "tag-none" }, "No tags");
  private readonly field: TagInput;
  private tags: string[] = [];

  constructor(
    label: string,
    known: () => readonly string[],
    private readonly onChange: (tags: string[]) => void,
  ) {
    this.field = new TagInput(
      "Add a tag…",
      () => known().filter((t) => !this.tags.includes(t)),
      (tag) => {
        if (this.tags.includes(tag)) return;
        this.commit([...this.tags, tag]);
      },
    );
    this.field.input.addEventListener("keydown", (e) => {
      if (e.key === "Backspace" && this.field.input.value === "" && this.tags.length) {
        this.commit(this.tags.slice(0, -1));
      }
    });
    this.el = h(
      "div",
      { class: "tag-editor", role: "group", "aria-label": label },
      h("span", { class: "field-label" }, label),
      this.chips,
      this.field.el,
    );
    this.paint();
  }

  get current(): readonly string[] {
    return this.tags;
  }

  set(tags: readonly string[]): void {
    if (tags.length === this.tags.length && tags.every((t, i) => t === this.tags[i])) return;
    this.tags = [...tags];
    this.paint();
  }

  /** The suggestions may have changed. */
  refresh(): void {
    if (document.activeElement === this.field.input) this.field.suggest();
  }

  private commit(tags: string[]): void {
    this.tags = tags;
    this.paint();
    this.onChange([...tags]);
  }

  private paint(): void {
    this.chips.replaceChildren(
      ...(this.tags.length
        ? this.tags.map((tag) => {
            const remove = h("button", { type: "button", class: "tag-remove", "aria-label": `Remove tag ${tag}` }, "×");
            remove.addEventListener("click", () => this.commit(this.tags.filter((t) => t !== tag)));
            return h("span", { class: "tag-chip" }, h("span", {}, tag), remove);
          })
        : [this.empty]),
    );
    setText(this.empty, "No tags");
  }
}

/** Small read-only chips, e.g. in a leaderboard row. */
export const tagPills = (tags: readonly string[]): HTMLElement[] =>
  tags.map((tag) => h("span", { class: "tag-pill" }, tag));
