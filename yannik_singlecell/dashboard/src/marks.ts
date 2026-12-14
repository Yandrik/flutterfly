import { fetchMarks, postMarks, putMark, type Mark } from "./api";
import type { ArchiveEntry } from "./protocol";

export type { Mark };

const NONE: Mark = { star: false, note: "", tags: null };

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

  /** The entry's tags: edited here, or else those of the sweep that made it. */
  tags(entry: ArchiveEntry): readonly string[] {
    return this.get(entry.exp_id).tags ?? entry.run_tags ?? [];
  }

  setTags(entry: ArchiveEntry, tags: readonly string[]): void {
    const mark = this.get(entry.exp_id);
    if (sameTags(this.tags(entry), tags)) return;
    this.set(entry.exp_id, { ...mark, tags: [...tags] });
  }

  /** Adds or removes `tag` on every entry that does not already have it that way. */
  tagAll(entries: readonly ArchiveEntry[], tag: string, on: boolean): number {
    const changes: Record<string, Mark> = {};
    for (const entry of entries) {
      const tags = this.tags(entry);
      if (tags.includes(tag) === on) continue;
      changes[entry.exp_id] = {
        ...this.get(entry.exp_id),
        tags: on ? [...tags, tag] : tags.filter((t) => t !== tag),
      };
    }
    const count = Object.keys(changes).length;
    if (count) this.send(changes, postMarks(changes));
    return count;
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
    this.send({ [id]: mark }, putMark(id, mark));
  }

  private send(changes: Record<string, Mark>, request: Promise<Record<string, Mark>>): void {
    for (const [id, mark] of Object.entries(changes)) this.map.set(id, mark);
    this.onChange();
    this.pending++;
    const ids = Object.keys(changes);
    const what = ids.length === 1 ? ids[0] : `${ids.length} worlds`;
    request
      .then((all) => {
        this.pending--;
        if (this.pending === 0) this.replace(all);
      })
      .catch((err: unknown) => {
        this.pending--;
        this.onError(`Could not save the marks on ${what}: ${err instanceof Error ? err.message : String(err)}`);
        if (this.pending === 0) void this.load().catch(() => undefined);
      });
  }

  private replace(all: Record<string, Mark>): void {
    const next = new Map<string, Mark>();
    for (const [id, mark] of Object.entries(all)) {
      next.set(id, {
        star: Boolean(mark?.star),
        note: typeof mark?.note === "string" ? mark.note : "",
        tags: Array.isArray(mark?.tags) ? mark.tags.filter((t): t is string => typeof t === "string") : null,
      });
    }
    const same =
      next.size === this.map.size &&
      [...next].every(([id, m]) => {
        const old = this.map.get(id);
        return old?.star === m.star && old.note === m.note && sameTags(old.tags ?? null, m.tags ?? null);
      });
    this.map = next;
    if (!same) this.onChange();
  }
}

function sameTags(a: readonly string[] | null, b: readonly string[] | null): boolean {
  if (a === null || b === null) return a === b;
  return a.length === b.length && a.every((t, i) => t === b[i]);
}
