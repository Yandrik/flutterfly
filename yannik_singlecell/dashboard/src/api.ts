import type {
  ArchiveResponse,
  CheckpointInfo,
  GpuInfo,
  PresetInfo,
  Steer,
  SweepRequest,
  SweepStatus,
} from "./protocol";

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

// --- Sweeps -------------------------------------------------------------------------------------

async function sweepRequest(method: string, path: string, body?: unknown): Promise<SweepStatus> {
  const res = await fetch(path, {
    method,
    cache: "no-store",
    signal: AbortSignal.timeout(15_000),
    headers: body === undefined ? {} : { "content-type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  const data = (await res.json().catch(() => null)) as (SweepStatus & { error?: string }) | null;
  if (!res.ok || !data) throw new Error(data?.error ?? `${path} returned HTTP ${res.status}`);
  return data;
}

export const fetchSweep = () => sweepRequest("GET", "/api/sweep");
export const startSweep = (request: SweepRequest) => sweepRequest("POST", "/api/sweep/start", request);
export const stopSweep = (force: boolean) => sweepRequest("POST", "/api/sweep/stop", { force });
export const putSteer = (steer: Steer) => sweepRequest("PUT", "/api/sweep/steer", steer);
