import { fetchMarks, putMark, type Mark } from "./api";

export type { Mark };

const NONE: Mark = { star: false, note: "" };

export const hasNote = (mark: Mark): boolean => mark.note.trim() !== "";

/**
 * Favourites and notes on archive entries, kept by the server so every device sees them. Edits show at
 * once and are sent in the background; a refresh never overwrites an edit that is still on its way.
 */
export class Marks {
  private map = new Map<string, Mark>();
  private pending = 0;

  constructor(
    private readonly onChange: () => void,
    private readonly onError: (message: string) => void,
  ) {}

  get(id: string): Mark {
    return this.map.get(id) ?? NONE;
  }

  /** True if the entry is starred or has a note. */
  marked(id: string): boolean {
    const mark = this.get(id);
    return mark.star || hasNote(mark);
  }

  async load(): Promise<void> {
    const all = await fetchMarks();
    if (this.pending > 0) return;
    this.replace(all);
  }

  toggleStar(id: string): void {
    const mark = this.get(id);
    this.set(id, { ...mark, star: !mark.star });
  }

  setNote(id: string, note: string): void {
    const mark = this.get(id);
    if (mark.note === note) return;
    this.set(id, { ...mark, note });
  }

  private set(id: string, mark: Mark): void {
    this.map.set(id, mark);
    this.onChange();
    this.pending++;
    putMark(id, mark)
      .then((all) => {
        this.pending--;
        if (this.pending === 0) this.replace(all);
      })
      .catch((err: unknown) => {
        this.pending--;
        this.onError(`Could not save the mark on ${id}: ${err instanceof Error ? err.message : String(err)}`);
        if (this.pending === 0) void this.load().catch(() => undefined);
      });
  }

  private replace(all: Record<string, Mark>): void {
    const next = new Map<string, Mark>();
    for (const [id, mark] of Object.entries(all)) {
      next.set(id, { star: Boolean(mark?.star), note: typeof mark?.note === "string" ? mark.note : "" });
    }
    const same =
      next.size === this.map.size &&
      [...next].every(([id, m]) => {
        const old = this.map.get(id);
        return old?.star === m.star && old.note === m.note;
      });
    this.map = next;
    if (!same) this.onChange();
  }
}
