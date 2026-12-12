import type { CheckpointInfo, GpuInfo, PresetInfo } from "./protocol";

async function getList<T>(path: string): Promise<T[]> {
  const res = await fetch(path, { cache: "no-store", signal: AbortSignal.timeout(8000) });
  if (!res.ok) throw new Error(`${path} returned HTTP ${res.status}`);
  const body: unknown = await res.json();
  if (!Array.isArray(body)) throw new Error(`${path} did not return a list`);
  return body as T[];
}

export const fetchGpus = () => getList<GpuInfo>("/api/gpus");
export const fetchPresets = () => getList<PresetInfo>("/api/presets");
export const fetchCheckpoints = () => getList<CheckpointInfo>("/api/checkpoints");
