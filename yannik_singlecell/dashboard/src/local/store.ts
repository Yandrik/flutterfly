/**
 * The browser's own archive: every world tried here, kept in IndexedDB on this device. Entries
 * have the shape of the server archive's, so the atlas plots both the same way; what only the
 * evaluator measures stays empty (NaN).
 */
import type { ArchiveEntry } from "../protocol";

const DB = "flutterfly";
const VERSION = 1;
const WORLDS = "worlds";
const PICTURES = "pictures";

/** What a trial measured, over the second half of its run. */
export interface TrialResult {
  live_count: number;
  mean_speed: number;
  turnover: number;
  mean_energy: number;
  /** Tick it ended at: the full run, or earlier when every cell died. */
  tick: number;
  extinct: boolean;
  elapsed_ms: number;
  /** Mean share of weights that differ between two cells at the end (missing in older entries). */
  genome_diversity?: number;
  /** Effective number of strains at the end, at most the cells sampled. */
  strains?: number;
}

/** A world in the browser's archive. */
export interface LocalEntry extends ArchiveEntry {
  /** The world exactly as it ran: replaying it gives the same world on the same GPU. */
  config: Record<string, unknown>;
  result: TrialResult;
  star?: boolean;
  note?: string;
}

let opened: Promise<IDBDatabase> | null = null;

function db(): Promise<IDBDatabase> {
  opened ??= new Promise((resolve, reject) => {
    const request = indexedDB.open(DB, VERSION);
    request.onupgradeneeded = () => {
      const d = request.result;
      if (!d.objectStoreNames.contains(WORLDS)) d.createObjectStore(WORLDS, { keyPath: "exp_id" });
      if (!d.objectStoreNames.contains(PICTURES)) d.createObjectStore(PICTURES);
    };
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error ?? new Error("IndexedDB is not available"));
  });
  return opened;
}

function done<T>(request: IDBRequest<T>): Promise<T> {
  return new Promise((resolve, reject) => {
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error ?? new Error("IndexedDB request failed"));
  });
}

function committed(tx: IDBTransaction): Promise<void> {
  return new Promise((resolve, reject) => {
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error ?? new Error("IndexedDB transaction failed"));
    tx.onabort = () => reject(tx.error ?? new Error("IndexedDB transaction aborted"));
  });
}

/** Object URLs of the pictures handed out so far, so they are made once per entry. */
const urls = new Map<string, string>();

/** Every stored world, oldest first, with `thumb_url` pointing at its picture. */
export async function loadEntries(): Promise<LocalEntry[]> {
  const d = await db();
  const tx = d.transaction([WORLDS, PICTURES], "readonly");
  const entries = await done(tx.objectStore(WORLDS).getAll() as IDBRequest<LocalEntry[]>);
  const pictures = tx.objectStore(PICTURES);
  await Promise.all(
    entries.map(async (entry) => {
      let url = urls.get(entry.exp_id);
      if (!url) {
        const blob = (await done(pictures.get(entry.exp_id))) as Blob | undefined;
        if (blob) urls.set(entry.exp_id, (url = URL.createObjectURL(blob)));
      }
      entry.thumb_url = url ?? null;
    }),
  );
  return entries.sort((a, b) => a.created_unix_ms - b.created_unix_ms);
}

export async function saveEntry(entry: LocalEntry, picture: Blob | null): Promise<LocalEntry> {
  const d = await db();
  const tx = d.transaction([WORLDS, PICTURES], "readwrite");
  tx.objectStore(WORLDS).put({ ...entry, thumb_url: null });
  if (picture) tx.objectStore(PICTURES).put(picture, entry.exp_id);
  await committed(tx);
  if (picture) {
    const old = urls.get(entry.exp_id);
    if (old) URL.revokeObjectURL(old);
    urls.set(entry.exp_id, URL.createObjectURL(picture));
  }
  return { ...entry, thumb_url: urls.get(entry.exp_id) ?? null };
}

/** Changes the favourite and note of one world. */
export async function markEntry(entry: LocalEntry, star: boolean, note: string): Promise<void> {
  const d = await db();
  const tx = d.transaction(WORLDS, "readwrite");
  tx.objectStore(WORLDS).put({ ...entry, star, note, thumb_url: null });
  await committed(tx);
}

export async function deleteEntries(ids: readonly string[]): Promise<void> {
  const d = await db();
  const tx = d.transaction([WORLDS, PICTURES], "readwrite");
  for (const id of ids) {
    tx.objectStore(WORLDS).delete(id);
    tx.objectStore(PICTURES).delete(id);
    const url = urls.get(id);
    if (url) URL.revokeObjectURL(url);
    urls.delete(id);
  }
  await committed(tx);
}

/** A new entry for a world that ran: its id counts up from the largest one stored. */
export function newEntry(
  index: number,
  config: Record<string, unknown>,
  result: TrialResult,
  generation: number,
  parent: string | null,
  adapter: string,
): LocalEntry {
  return {
    exp_id: `web-${String(index).padStart(5, "0")}`,
    generation,
    parent_exp_id: parent,
    status: "active",
    preset_name: String(config.preset_name ?? ""),
    seed: Number(config.seed ?? 0),
    tick: result.tick,
    grid_size: Number(config.grid_size ?? 0),
    adapter_name: adapter,
    shader_hash: "",
    pc1: NaN,
    pc2: NaN,
    butterfly_score: NaN,
    target_sim: NaN,
    target_z: NaN,
    symmetry_score: NaN,
    oe_score: NaN,
    oe_trend: NaN,
    oe_lag: NaN,
    oe_pop: NaN,
    oe_self: NaN,
    live_count: result.live_count,
    target_pop: Number(config.target_pop ?? 0),
    field_gini: NaN,
    mean_speed: result.mean_speed,
    turnover: result.turnover,
    genome_diversity: result.genome_diversity ?? NaN,
    strains: result.strains ?? NaN,
    roi_count: 0,
    best_roi: null,
    thumb_url: null,
    best_crop_url: null,
    motion_strip_url: null,
    checkpoint_id: null,
    config,
    vlm_caption: null,
    created_unix_ms: Date.now(),
    result,
  };
}

/** Number of the next entry: one past the largest `web-NNNNN` so far. */
export function nextIndex(entries: readonly ArchiveEntry[]): number {
  let max = 0;
  for (const e of entries) {
    const n = Number(/^web-(\d+)$/.exec(e.exp_id)?.[1]);
    if (n > max) max = n;
  }
  return max + 1;
}

/** Everything as one JSON file, pictures left out: a backup, or to move worlds to another browser. */
export function exportJson(entries: readonly LocalEntry[]): Blob {
  const plain = entries.map((e) => ({ ...e, thumb_url: null }));
  return new Blob([JSON.stringify({ flutterfly_browser_archive: 1, entries: plain }, null, 1)], { type: "application/json" });
}

/** Worlds from an exported file, without their pictures; ids already stored are skipped. */
export async function importJson(text: string, have: ReadonlySet<string>): Promise<number> {
  const data = JSON.parse(text) as { entries?: LocalEntry[] };
  const entries = (data.entries ?? []).filter((e) => e && typeof e.exp_id === "string" && !have.has(e.exp_id));
  const d = await db();
  const tx = d.transaction(WORLDS, "readwrite");
  for (const entry of entries) tx.objectStore(WORLDS).put({ ...entry, thumb_url: null });
  await committed(tx);
  return entries.length;
}
