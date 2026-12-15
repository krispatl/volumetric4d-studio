import type { SpacetimeManifest } from "../viewer/spacetimeData";

export const API_BASE = import.meta.env.VITE_API_BASE ?? "http://127.0.0.1:8000";
export const WS_BASE = import.meta.env.VITE_WS_BASE ?? "ws://127.0.0.1:8000";

export type SessionStatus = "created" | "uploading" | "queued" | "processing" | "complete" | "error" | "cancelled" | "interrupted";
export type ReconstructionMode = "native4d" | "native4d_ultra" | "native4d_adaptive" | "native4d_fidelity" | "quality" | "fast";

export interface StudioSession {
  id: string;
  name: string;
  created_at: string;
  source: string;
  status: SessionStatus;
  current_stage: string | null;
  progress_pct: number;
  video_path: string | null;
  export_path: string | null;
  error_message: string | null;
  progress_message?: string | null;
  meta_json?: string;
}

export interface ProgressEvent {
  type: "progress";
  stage: string;
  pct: number;
  message: string;
}

export interface StatusEvent {
  type: "status";
  status: SessionStatus;
  export_path?: string;
  message?: string;
}

export type SessionEvent = ProgressEvent | StatusEvent;

async function requireSharpBackend(signal?: AbortSignal) {
  const health=await fetch(`${API_BASE}/health`,{signal}).then(r=>json<{initialization_providers?:string[]}>(r));
  if(!health.initialization_providers?.includes('sharp'))
    throw new Error('Restart the Studio backend to enable SHARP research mode. No ordinary Fidelity job was submitted.');
}

async function json<T>(res: Response): Promise<T> {
  if (!res.ok) {
    const detail = await res.json().catch(() => null);
    throw new Error(typeof detail?.detail === "string" ? detail.detail : `${res.status} ${res.statusText}`);
  }
  return res.json() as Promise<T>;
}

export const api = {
  unityExportUrl: (id: string, profile = "pico-quality") => `${API_BASE}/sessions/${id}/export/unity.zip?profile=${encodeURIComponent(profile)}`,
  health: () => fetch(`${API_BASE}/health`).then(r=>json<{storage_free_bytes?:number;storage_reserve_bytes?:number}>(r)),
  listSessions: (trash=false) => fetch(`${API_BASE}/sessions?trash=${trash}`).then((r) => json<StudioSession[]>(r)),

  getSession: (id: string, signal?: AbortSignal) => fetch(`${API_BASE}/sessions/${id}`, {signal}).then((r) => json<StudioSession>(r)),

  createSession: (name: string, source: string, signal?: AbortSignal) =>
    fetch(`${API_BASE}/sessions`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name, source }),
      signal,
    }).then((r) => json<StudioSession>(r)),

  deleteSession: (id: string) => fetch(`${API_BASE}/sessions/${id}`, { method: "DELETE" }).then((r) => json(r)),
  restoreSession: (id: string) => fetch(`${API_BASE}/sessions/${id}/restore`, { method: "POST" }).then((r) => json(r)),
  cancelJob: (id: string) => fetch(`${API_BASE}/sessions/${id}/cancel`, { method: "POST" }).then((r) => json(r)),
  retryJob: (id: string) => fetch(`${API_BASE}/sessions/${id}/retry`, { method: "POST" }).then((r) => json(r)),
  refineFidelity: (id: string, signal?: AbortSignal) => fetch(`${API_BASE}/sessions/${id}/refine`, {method:"POST",signal}).then(r=>json<StudioSession>(r)),
  rebuildFidelity: async (id: string, pointBudget: number, geometryProvider: string, signal?: AbortSignal, initializationProvider: 'body'|'sharp' = 'body') => {
    if(initializationProvider==='sharp') await requireSharpBackend(signal);
    return fetch(`${API_BASE}/sessions/${encodeURIComponent(id)}/rebuild-fidelity`, {
      method:"POST", headers:{"Content-Type":"application/json"}, signal,
      body:JSON.stringify({point_budget:pointBudget,geometry_provider:geometryProvider,initialization_provider:initializationProvider}),
    }).then(r=>json<StudioSession>(r));
  },

  uploadVideo: async (id: string, blob: Blob, filename: string, reconstructionMode: ReconstructionMode = "native4d",
    options: {start?: number; duration?: number; subject?: {x:number;y:number}|null; initializationProvider?:'body'|'sharp'; signal?: AbortSignal; onProgress?: (pct: number) => void} = {}) => {
    if(options.initializationProvider==='sharp') await requireSharpBackend(options.signal);
    const form = new FormData();
    form.append("file", blob, filename);
    form.append("reconstruction_mode", reconstructionMode);
    form.append('initialization_provider',options.initializationProvider ?? 'body');
    form.append("start_seconds", String(options.start ?? 0));
    form.append("duration_seconds", String(options.duration ?? 20));
    if(options.subject) form.append("subject_point",JSON.stringify(options.subject));
    return new Promise<void>((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      const abort = () => xhr.abort();
      const finish = (error?: Error) => {
        options.signal?.removeEventListener("abort", abort);
        if (error) reject(error); else resolve();
      };
      xhr.open("POST", `${API_BASE}/sessions/${id}/upload`);
      xhr.timeout = 10 * 60 * 1000;
      xhr.upload.onprogress = event => { if(event.lengthComputable) options.onProgress?.(event.loaded/event.total); };
      xhr.onload = () => {
        if (xhr.status >= 200 && xhr.status < 300) { finish(); return; }
        let message = `Upload failed (${xhr.status})`;
        try { const data=JSON.parse(xhr.responseText); if(typeof data.detail === "string") message=data.detail; } catch { /* HTTP fallback */ }
        finish(new Error(message));
      };
      xhr.onerror = () => finish(new Error("Connection lost. Your video is still here; retry checks whether it already reached the queue."));
      xhr.ontimeout = () => finish(new Error("Upload timed out. Retry to check its status."));
      xhr.onabort = () => finish(new DOMException("Upload cancelled. Retry checks whether it already reached the queue.", "AbortError"));
      if (options.signal?.aborted) { finish(new DOMException("Upload cancelled", "AbortError")); return; }
      options.signal?.addEventListener("abort", abort, {once:true});
      xhr.send(form);
    });
  },

  exportUrl: (id: string) => `${API_BASE}/sessions/${id}/export/frames.json`,

  // v3-bin export: a small JSON manifest plus a separate raw binary blob
  // (see FramesManifestV3 / fetchFramesBinary below) -- served under the
  // same session export path as the legacy frames.json.
  exportManifestUrl: (id: string) => `${API_BASE}/sessions/${id}/export/manifest.json`,
  exportBinUrl: (id: string) => `${API_BASE}/sessions/${id}/export/frames.bin`,
  exportNativeUrl: (id: string) => `${API_BASE}/sessions/${id}/export/scene.4dgs`,
  trainingReportUrl: (id: string) => `${API_BASE}/sessions/${id}/export/training_report.json`,

  connectSessionSocket: (id: string, onEvent: (e: SessionEvent) => void): (() => void) => {
    const ws = new WebSocket(`${WS_BASE}/ws/sessions/${id}`);
    ws.onmessage = (msg) => {
      try {
        onEvent(JSON.parse(msg.data));
      } catch {
        /* ignore malformed frame */
      }
    };
    // Keep the socket alive; the server doesn't care what we send.
    const ping = setInterval(() => {
      if (ws.readyState === WebSocket.OPEN) ws.send("ping");
    }, 15000);
    return () => {
      clearInterval(ping);
      ws.close();
    };
  },
};

// "volumetric4d.frames.v1" — legacy export shape: isotropic scalar radius
// per point, no orientation. Sessions captured before the real-splatting
// upgrade produce this and can't be rendered as real 3D Gaussians (no
// covariance data exists to render) — the viewer detects this via
// isV2Frames() and shows a re-capture prompt instead of crashing on the
// missing fields.
export interface FramesExportV1 {
  format: string;
  frame_count: number;
  fps: number;
  frames: {
    positions: number[];
    colors: number[];
    scales: number[];
    opacities: number[];
  }[];
}

// "volumetric4d.frames.v2" — real 3D Gaussian Splatting export shape.
// Each point additionally carries a unit quaternion (`rotations`, xyzw)
// and a 3-axis standard deviation (`scales`, replacing v1's single scalar)
// so it can be rendered as a real oriented ellipsoid ("surfel") instead of
// an isotropic sphere. `point_count` is the constant N per frame.
export interface FramesExportV2 {
  format: "volumetric4d.frames.v2";
  frame_count: number;
  fps: number;
  point_count: number;
  frames: {
    positions: number[]; // 3*N, world-space center
    colors: number[]; // 3*N, 0..1
    opacities: number[]; // N, 0..1
    rotations: number[]; // 4*N, unit quaternion xyzw per point
    scales: number[]; // 3*N, std-dev along the point's own rotated axes 0/1/2
  }[];
}

export type FramesExport = FramesExportV1 | FramesExportV2;

/** Narrows a loaded export to the real-splatting v2 shape. Any other
 * (or missing/legacy) `format` value means the capture predates the v2
 * upgrade and simply lacks rotations/scales — callers must check this
 * before touching those fields. */
export function isV2Frames(data: FramesExport): data is FramesExportV2 {
  return data.format === "volumetric4d.frames.v2";
}

export async function fetchExport(id: string): Promise<FramesExport> {
  const res = await fetch(api.exportUrl(id));
  if (!res.ok) throw new Error(`export not ready (${res.status})`);
  return res.json();
}

// "volumetric4d.frames.v3-bin" — replaces the single frames.json export
// with a small JSON *manifest* plus a separate raw binary blob
// (frames.bin), so the server never has to text-format millions of floats
// and the browser never has to JSON.parse() them: it fetches frames.bin as
// an ArrayBuffer and builds Float32Array VIEWS directly into it. The
// manifest's header_bytes/frame_stride_bytes/field_order/field_components
// make each frame's *field* layout self-describing, so a future
// field/stride change on the backend doesn't require a frontend code
// change beyond this type. The 24-byte frames.bin HEADER's own internal
// layout (magic@0, frame_count@8, fps@12, point_count@16, reserved@20) is
// NOT described by the manifest at all -- it's a fixed, hardcoded contract
// shared between this file/gaussianPlayer.ts and the backend's
// stage_export.py, versioned by the "V4DSPLT1" magic string (see
// gaussianPlayer.ts's parseBinaryFrames doc comment).
export type FramesBinaryField = "positions" | "colors" | "rotations" | "scales" | "opacities";

export interface FramesManifestV3 {
  format: "volumetric4d.frames.v3-bin";
  frame_count: number;
  fps: number;
  point_count: number;
  header_bytes: number;
  frame_stride_bytes: number;
  field_order: FramesBinaryField[];
  field_components: number[];
}

/** Narrows a probed export/manifest to the new binary-blob shape. Any
 * other `format` (this includes every existing v1/v2 JSON-only session
 * already in the Library, and a missing manifest.json altogether) is
 * stale for the new player — same "predates this upgrade, re-run to see
 * it" pattern as the earlier v1->v2 transition, just gated on this format
 * string instead. */
export function isV3Manifest(data: { format: string }): data is FramesManifestV3 {
  return data.format === "volumetric4d.frames.v3-bin";
}

// Real sane bounds for a fetched v3-bin manifest, checked before anything
// downstream (fetching the — potentially huge — frames.bin, then slicing
// byte offsets out of it in gaussianPlayer.ts's parseBinaryFrames) trusts a
// single number in it. A manifest is small, server-controlled JSON, but
// it's still an external input crossing an HTTP boundary; a corrupted file,
// a hand-edited/replayed one, or a future backend bug could otherwise drive
// out-of-bounds/absurdly large TypedArray slices with no error until some
// much more confusing failure deep in the renderer.
//
// Caps are picked generously relative to every real export this pipeline
// has actually produced so far (see REAL_INTEGRATION_LOG.md): the largest
// real point_count logged by the Dense Per-Pixel Splatting phase was
// 99,904 (a full-frame dense splat), and frame_count is bounded on the
// backend by `stage_preprocess.MAX_FRAMES = 240` (20s @ `EXTRACT_FPS = 12`).
// 500,000 points is ~5x the largest real export seen; 5,000 frames is
// ~20x the current 240-frame backend cap — comfortable headroom for
// future higher-density/longer-clip work without being so loose that a
// genuinely corrupt manifest (e.g. a garbage/negative/absurd value from a
// bit-flipped file) would slip through.
const MAX_SANE_POINT_COUNT = 500_000;
const MAX_SANE_FRAME_COUNT = 5_000;
const BYTES_PER_FLOAT32 = 4;

/** Validates a fetched `FramesManifestV3` before it's used for any
 * byte-offset arithmetic (fetching frames.bin, or slicing it in
 * `gaussianPlayer.ts`'s `parseBinaryFrames`). Throws a specific error
 * naming exactly which check failed; callers should let this throw
 * propagate rather than attempt to "fix up" a manifest that fails it. */
export function validateManifestV3(manifest: FramesManifestV3): void {
  const tag = "manifest.json";

  if (!Number.isInteger(manifest.header_bytes) || manifest.header_bytes <= 0) {
    throw new Error(`${tag}: header_bytes must be a positive integer, got ${manifest.header_bytes}`);
  }

  if (
    !Number.isInteger(manifest.frame_count) ||
    manifest.frame_count <= 0 ||
    manifest.frame_count > MAX_SANE_FRAME_COUNT
  ) {
    throw new Error(
      `${tag}: frame_count (${manifest.frame_count}) is out of the sane range 1..${MAX_SANE_FRAME_COUNT}`,
    );
  }

  if (
    !Number.isInteger(manifest.point_count) ||
    manifest.point_count <= 0 ||
    manifest.point_count > MAX_SANE_POINT_COUNT
  ) {
    throw new Error(
      `${tag}: point_count (${manifest.point_count}) is out of the sane range 1..${MAX_SANE_POINT_COUNT}`,
    );
  }

  if (
    !Array.isArray(manifest.field_order) ||
    !Array.isArray(manifest.field_components) ||
    manifest.field_order.length === 0 ||
    manifest.field_order.length !== manifest.field_components.length
  ) {
    throw new Error(
      `${tag}: field_order/field_components must be non-empty, equal-length arrays ` +
        `(got field_order.length=${manifest.field_order?.length}, field_components.length=${manifest.field_components?.length})`,
    );
  }

  for (let i = 0; i < manifest.field_components.length; i++) {
    const c = manifest.field_components[i];
    if (!Number.isInteger(c) || c <= 0) {
      throw new Error(
        `${tag}: field_components[${i}] (field "${manifest.field_order[i]}") must be a positive integer, got ${c}`,
      );
    }
  }

  const componentsPerPoint = manifest.field_components.reduce((a, b) => a + b, 0);
  const minStrideBytes = componentsPerPoint * BYTES_PER_FLOAT32;

  if (!Number.isInteger(manifest.frame_stride_bytes) || manifest.frame_stride_bytes <= 0) {
    throw new Error(
      `${tag}: frame_stride_bytes must be a positive integer, got ${manifest.frame_stride_bytes}`,
    );
  }

  if (manifest.frame_stride_bytes < minStrideBytes) {
    throw new Error(
      `${tag}: frame_stride_bytes (${manifest.frame_stride_bytes}) is smaller than sum(field_components)*4 ` +
        `(${minStrideBytes}) -- a single point's fields alone don't fit, let alone point_count of them`,
    );
  }

  // The fields must tile to EXACTLY one frame_stride_bytes across all
  // point_count points -- not more (unaccounted trailing padding a reader
  // would silently skip past, desyncing the next frame's offset) and not
  // less (fields would overrun into the next frame's data).
  const impliedStrideBytes = manifest.point_count * minStrideBytes;
  if (manifest.frame_stride_bytes !== impliedStrideBytes) {
    throw new Error(
      `${tag}: frame_stride_bytes (${manifest.frame_stride_bytes}) does not equal ` +
        `point_count * sum(field_components) * 4 (${impliedStrideBytes}) -- ` +
        `field_order/field_components don't tile to exactly one frame_stride_bytes`,
    );
  }
}

/** Probes a session's export: tries the new v3-bin manifest first (tiny
 * JSON), and only if that's absent (a pre-upgrade capture never produced
 * one) falls back to the legacy single-file frames.json so the caller can
 * still tell "export not ready at all" apart from "wrong/stale format".
 * A manifest that parses as v3-bin is validated (see validateManifestV3)
 * before being returned, so callers never see a manifest that would break
 * byte-offset math downstream -- this throws instead. */
export async function fetchExportProbe(id: string): Promise<FramesExport | FramesManifestV3 | SpacetimeManifest> {
  const manifestRes = await fetch(api.exportManifestUrl(id));
  if (manifestRes.ok) {
    const manifest = (await manifestRes.json()) as FramesManifestV3;
    if (isV3Manifest(manifest)) {
      validateManifestV3(manifest);
    }
    return manifest;
  }
  return fetchExport(id);
}

/** Fetches the raw frame data blob as an ArrayBuffer — no JSON parsing, no
 * gzip; the caller builds zero-copy Float32Array views into this same
 * buffer per the manifest's layout (see gaussianPlayer.ts's
 * parseBinaryFrames). */
export async function fetchFramesBinary(id: string, native = false): Promise<ArrayBuffer> {
  const res = await fetch(native ? api.exportNativeUrl(id) : api.exportBinUrl(id));
  if (!res.ok) throw new Error(`binary export not ready (${res.status})`);
  return res.arrayBuffer();
}
