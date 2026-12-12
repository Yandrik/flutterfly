import type { ArchiveResponse, CheckpointInfo, GpuInfo, PresetInfo } from "./protocol";

async function getJson(path: string, timeoutMs = 8000): Promise<unknown> {
  const res = await fetch(path, { cache: "no-store", signal: AbortSignal.timeout(timeoutMs) });
  if (!res.ok) throw new Error(`${path} returned HTTP ${res.status}`);
  return res.json();
}

async function getList<T>(path: string): Promise<T[]> {
  const body = await getJson(path);
  if (!Array.isArray(body)) throw new Error(`${path} did not return a list`);
  return body as T[];
}

export const fetchGpus = () => getList<GpuInfo>("/api/gpus");
export const fetchPresets = () => getList<PresetInfo>("/api/presets");
export const fetchCheckpoints = () => getList<CheckpointInfo>("/api/checkpoints");

export async function fetchArchive(): Promise<ArchiveResponse> {
  const body = (await getJson("/api/archive", 20_000)) as Partial<ArchiveResponse> | null;
  if (!Array.isArray(body?.entries)) throw new Error("/api/archive did not return entries");
  return {
    ...body,
    updated_unix_ms: body.updated_unix_ms ?? 0,
    target_name: body.target_name ?? "",
    total_evaluated: body.total_evaluated ?? body.entries.length,
    entries: body.entries
      .filter((e) => typeof e?.exp_id === "string")
      .map((e) => ({ ...e, config: e.config ?? {} })),
  };
}

/** Archive image paths may be absolute or relative to the archive directory. */
export const mediaUrl = (url: string): string =>
  /^(\/|https?:|data:|blob:)/.test(url) ? url : `/api/archive/media/${url}`;
