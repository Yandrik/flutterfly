import type {
  ArchiveResponse,
  CheckpointInfo,
  ExperimentListEntry,
  GpuInfo,
  PresetInfo,
  RangeSpec,
  Steer,
  SweepRequest,
  SweepStatus,
  TriesContinue,
  TriesDetail,
  TriesList,
  TriesRequest,
  VideoRequest,
  VideoStatus,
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
export const fetchExperiments = () => getList<ExperimentListEntry>("/api/experiments");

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

// --- Sweeps and videos --------------------------------------------------------------------------

async function request<T>(method: string, path: string, body?: unknown, timeoutMs = 15_000): Promise<T> {
  const res = await fetch(path, {
    method,
    cache: "no-store",
    signal: AbortSignal.timeout(timeoutMs),
    headers: body === undefined ? {} : { "content-type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  const data = (await res.json().catch(() => null)) as (T & { error?: string }) | null;
  if (!res.ok || !data) throw new Error(data?.error ?? `${path} returned HTTP ${res.status}`);
  return data;
}

export const fetchSweepSpace = () =>
  request<{ params: RangeSpec[] }>("GET", "/api/sweep/space").then((s) => s.params);
export const fetchSweep = () => request<SweepStatus>("GET", "/api/sweep");
export const startSweep = (sweep: SweepRequest) => request<SweepStatus>("POST", "/api/sweep/start", sweep);
export const stopSweep = (force: boolean) => request<SweepStatus>("POST", "/api/sweep/stop", { force });
export const putSteer = (steer: Steer) => request<SweepStatus>("PUT", "/api/sweep/steer", steer);

export const fetchVideos = () => request<VideoStatus>("GET", "/api/videos");
/** Takes a while for big worlds: the server saves a snapshot before it answers. */
export const startVideo = (video: VideoRequest) =>
  request<VideoStatus>("POST", "/api/videos", video, 180_000);
export const cancelVideo = (id: number) => request<VideoStatus>("DELETE", `/api/videos/jobs/${id}`);
export const deleteVideo = (name: string) =>
  request<VideoStatus>("DELETE", `/api/videos/${encodeURIComponent(name)}`);
export const videoUrl = (name: string): string => `/api/videos/file/${encodeURIComponent(name)}`;

// --- Random tries -------------------------------------------------------------------------------

export const fetchTries = () => request<TriesList>("GET", "/api/tries");
export const fetchTriesDetail = (id: string) =>
  request<TriesDetail>("GET", `/api/tries/${encodeURIComponent(id)}`, undefined, 30_000);
/** Takes a while for big worlds: the server saves a snapshot before it answers. */
export const startTries = (tries: TriesRequest) => request<TriesList>("POST", "/api/tries", tries, 180_000);
export const continueTries = (id: string, tries: TriesContinue) =>
  request<TriesList>("POST", `/api/tries/${encodeURIComponent(id)}/continue`, tries);
export const stopTries = (id: string) => request<TriesList>("POST", `/api/tries/${encodeURIComponent(id)}/stop`);
export const deleteTries = (id: string) => request<TriesList>("DELETE", `/api/tries/${encodeURIComponent(id)}`);

// --- Favourites and notes on archive entries -----------------------------------------------------

export interface Mark {
  star: boolean;
  note: string;
  /** Null until edited here: until then the entry shows the tags of the sweep that made it. */
  tags?: string[] | null;
}

export const fetchMarks = () => request<Record<string, Mark>>("GET", "/api/archive/marks");
export const putMark = (id: string, mark: Mark) =>
  request<Record<string, Mark>>("PUT", `/api/archive/marks/${encodeURIComponent(id)}`, mark);
/** Sets several entries' marks at once. */
export const postMarks = (marks: Record<string, Mark>) =>
  request<Record<string, Mark>>("POST", "/api/archive/marks", { marks })
