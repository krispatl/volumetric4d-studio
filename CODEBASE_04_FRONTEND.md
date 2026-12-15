# Volumetric4D Studio — Codebase Export (5/5: Frontend)

Part of a 5-file export. See CODEBASE_00_CONCEPT.md for the project concept/architecture. Covers all React/TypeScript/CSS source.

### Frontend (`frontend/`)

#### `frontend/package.json`
```json
{
  "name": "volumetric4d-studio-frontend",
  "private": true,
  "version": "0.0.0",
  "type": "module",
  "scripts": {
    "dev": "vite",
    "build": "tsc -b && vite build",
    "lint": "oxlint",
    "preview": "vite preview"
  },
  "dependencies": {
    "react": "^19.2.8",
    "react-dom": "^19.2.8",
    "react-router-dom": "^7.18.2",
    "three": "^0.185.1"
  },
  "devDependencies": {
    "@types/node": "^24.13.3",
    "@types/react": "^19.2.17",
    "@types/react-dom": "^19.2.3",
    "@types/three": "^0.185.4",
    "@vitejs/plugin-react": "^6.0.4",
    "oxlint": "^1.75.0",
    "typescript": "~6.0.2",
    "vite": "^8.2.0"
  }
}
```

#### `frontend/index.html`
```html
<!doctype html>
<html lang="en">
  <head>
    <meta charset="UTF-8" />
    <link rel="icon" type="image/svg+xml" href="/favicon.svg" />
    <meta name="viewport" content="width=device-width, initial-scale=1.0" />
    <title>Volumetric4D Studio</title>
  </head>
  <body>
    <div id="root"></div>
    <script type="module" src="/src/main.tsx"></script>
  </body>
</html>
```

#### `frontend/vite.config.ts`
```typescript
import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// https://vite.dev/config/
export default defineConfig({
  plugins: [react()],
})
```

#### `frontend/src/main.tsx`
```tsx
import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { BrowserRouter } from "react-router-dom";
import "./styles/global.css";
import App from "./App.tsx";

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <BrowserRouter>
      <App />
    </BrowserRouter>
  </StrictMode>,
);
```

#### `frontend/src/App.tsx`
```tsx
import { Route, Routes } from "react-router-dom";
import { Sidebar } from "./components/Sidebar";
import { Library } from "./pages/Library";
import { Capture } from "./pages/Capture";
import { JobView } from "./pages/JobView";
import { Viewer } from "./pages/Viewer";

export default function App() {
  return (
    <div className="app-shell">
      <Sidebar />
      <main>
        <Routes>
          <Route path="/" element={<Library />} />
          <Route path="/capture" element={<Capture />} />
          <Route path="/sessions/:id" element={<JobView />} />
          <Route path="/sessions/:id/view" element={<Viewer />} />
        </Routes>
      </main>
    </div>
  );
}
```

#### `frontend/src/api/client.ts`
```typescript
export const API_BASE = "http://127.0.0.1:8000";
export const WS_BASE = "ws://127.0.0.1:8000";

export type SessionStatus = "created" | "queued" | "processing" | "complete" | "error";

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

async function json<T>(res: Response): Promise<T> {
  if (!res.ok) {
    throw new Error(`${res.status} ${res.statusText}`);
  }
  return res.json() as Promise<T>;
}

export const api = {
  listSessions: () => fetch(`${API_BASE}/sessions`).then((r) => json<StudioSession[]>(r)),

  getSession: (id: string) => fetch(`${API_BASE}/sessions/${id}`).then((r) => json<StudioSession>(r)),

  createSession: (name: string, source: string) =>
    fetch(`${API_BASE}/sessions`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name, source }),
    }).then((r) => json<StudioSession>(r)),

  deleteSession: (id: string) => fetch(`${API_BASE}/sessions/${id}`, { method: "DELETE" }).then((r) => json(r)),

  uploadVideo: (id: string, blob: Blob, filename: string) => {
    const form = new FormData();
    form.append("file", blob, filename);
    return fetch(`${API_BASE}/sessions/${id}/upload`, { method: "POST", body: form }).then((r) => json(r));
  },

  exportUrl: (id: string) => `${API_BASE}/sessions/${id}/export/frames.json`,

  // v3-bin export: a small JSON manifest plus a separate raw binary blob
  // (see FramesManifestV3 / fetchFramesBinary below) -- served under the
  // same session export path as the legacy frames.json.
  exportManifestUrl: (id: string) => `${API_BASE}/sessions/${id}/export/manifest.json`,
  exportBinUrl: (id: string) => `${API_BASE}/sessions/${id}/export/frames.bin`,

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
// make the binary layout self-describing — neither side hardcodes byte
// math beyond what this manifest states, so a future field/stride change
// on the backend doesn't require a frontend code change.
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

/** Probes a session's export: tries the new v3-bin manifest first (tiny
 * JSON), and only if that's absent (a pre-upgrade capture never produced
 * one) falls back to the legacy single-file frames.json so the caller can
 * still tell "export not ready at all" apart from "wrong/stale format". */
export async function fetchExportProbe(id: string): Promise<FramesExport | FramesManifestV3> {
  const manifestRes = await fetch(api.exportManifestUrl(id));
  if (manifestRes.ok) {
    return manifestRes.json() as Promise<FramesManifestV3>;
  }
  return fetchExport(id);
}

/** Fetches the raw frame data blob as an ArrayBuffer — no JSON parsing, no
 * gzip; the caller builds zero-copy Float32Array views into this same
 * buffer per the manifest's layout (see gaussianPlayer.ts's
 * parseBinaryFrames). */
export async function fetchFramesBinary(id: string): Promise<ArrayBuffer> {
  const res = await fetch(api.exportBinUrl(id));
  if (!res.ok) throw new Error(`binary export not ready (${res.status})`);
  return res.arrayBuffer();
}
```

#### `frontend/src/viewer/gaussianPlayer.ts`
```typescript
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import type { FramesExportV2, FramesManifestV3 } from "../api/client";

// Per-frame typed-array views feeding the geometry attributes below. The
// v2 JSON loader (load()) builds these by copying number[] -> Float32Array
// (unavoidable — JSON has no binary numbers); the v3-bin loader
// (loadBinary()) builds these as zero-copy VIEWS directly into the fetched
// ArrayBuffer (new Float32Array(buffer, byteOffset, length)) — either way,
// once built, both paths feed the exact same geometry/shader pipeline
// below unchanged.
interface FrameFieldViews {
  positions: Float32Array;
  colors: Float32Array;
  opacities: Float32Array;
  rotations: Float32Array;
  scales: Float32Array;
}

const BINARY_MAGIC = "V4DSPLT1";

/**
 * Parses the "V4DSPLT1" binary frame blob (see LOCKED INTERFACE CONTRACT /
 * REAL_INTEGRATION_LOG.md) into one FrameFieldViews per frame. Every field
 * array is a real zero-copy VIEW into `buffer` (`new Float32Array(buffer,
 * byteOffset, length)`), never a `.slice()`-then-copy. All offsets are
 * derived from the manifest's header_bytes / frame_stride_bytes /
 * field_order / field_components — no byte math is hardcoded here beyond
 * what the manifest itself states, so a future field/stride change on the
 * backend doesn't require a frontend code change.
 */
export function parseBinaryFrames(manifest: FramesManifestV3, buffer: ArrayBuffer): FrameFieldViews[] {
  const dv = new DataView(buffer);

  let magic = "";
  for (let i = 0; i < BINARY_MAGIC.length; i++) magic += String.fromCharCode(dv.getUint8(i));
  if (magic !== BINARY_MAGIC) {
    throw new Error(`frames.bin: bad magic "${magic}", expected "${BINARY_MAGIC}"`);
  }

  const frameCount = dv.getUint32(8, true);
  const pointCount = dv.getUint32(16, true);
  if (frameCount !== manifest.frame_count) {
    throw new Error(`frames.bin frame_count (${frameCount}) does not match manifest (${manifest.frame_count})`);
  }
  if (pointCount !== manifest.point_count) {
    throw new Error(`frames.bin point_count (${pointCount}) does not match manifest (${manifest.point_count})`);
  }

  const frames: FrameFieldViews[] = [];
  for (let f = 0; f < frameCount; f++) {
    let offset = manifest.header_bytes + f * manifest.frame_stride_bytes;
    const fields: Partial<FrameFieldViews> = {};
    for (let i = 0; i < manifest.field_order.length; i++) {
      const name = manifest.field_order[i];
      const components = manifest.field_components[i];
      const length = pointCount * components;
      if (offset % Float32Array.BYTES_PER_ELEMENT !== 0) {
        throw new Error(`frames.bin: field "${name}" of frame ${f} is misaligned (byte offset ${offset})`);
      }
      fields[name] = new Float32Array(buffer, offset, length);
      offset += length * Float32Array.BYTES_PER_ELEMENT;
    }
    frames.push(fields as FrameFieldViews);
  }
  return frames;
}

// Real 3D Gaussian Splatting rendering, following the rasterizer math from
// Kerbl et al. 2023 ("3D Gaussian Splatting for Real-Time Radiance Field
// Rendering"): each point carries a real oriented 3D covariance
// (Sigma = R S S^T R^T, from a per-point quaternion + 3-axis scale), which
// the vertex shader projects to a 2D screen-space covariance via the
// standard EWA-splatting local-affine (projection-Jacobian) approximation,
// and the fragment shader evaluates as a real anisotropic Gaussian falloff
// using the projected covariance's inverse ("conic"). Alpha-composited
// back-to-front (real depth sort each frame) with normal "over" blending,
// not additive — see updateDepthSort() below.
const VERTEX_SHADER = `
  attribute vec4 rotation; // unit quaternion, xyzw
  attribute vec3 scale;    // per-axis std-dev (world units) along the point's own rotated axes
  attribute float opacity;

  uniform vec2 uResolution; // drawing-buffer pixels

  varying vec3 vColor;
  varying float vOpacity;
  varying vec3 vConic;      // inverse 2D covariance [[a,b],[b,c]] as (a,b,c)
  varying float vPointSize; // gl_PointSize isn't readable in the fragment shader; pass it through

  mat3 quatToMat3(vec4 q) {
    float x = q.x, y = q.y, z = q.z, w = q.w;
    float x2 = x + x, y2 = y + y, z2 = z + z;
    float xx = x * x2, xy = x * y2, xz = x * z2;
    float yy = y * y2, yz = y * z2, zz = z * z2;
    float wx = w * x2, wy = w * y2, wz = w * z2;
    return mat3(
      1.0 - (yy + zz), xy + wz, xz - wy,
      xy - wz, 1.0 - (xx + zz), yz + wx,
      xz + wy, yz - wx, 1.0 - (xx + yy)
    );
  }

  void main() {
    vColor = color;
    vOpacity = opacity;

    vec4 mvPosition = modelViewMatrix * vec4(position, 1.0);
    float viewZ = -mvPosition.z; // positive distance in front of the camera

    // Cull points at/behind the camera (undefined projection there): zero
    // the point size and push the vertex outside the clip volume.
    if (viewZ < 1e-3) {
      vPointSize = 0.0;
      gl_PointSize = 0.0;
      vConic = vec3(0.0);
      gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
      return;
    }

    // World-space covariance, factored (never formed explicitly) as
    // Sigma = M * M^T, M = R * diag(scale) -> M's columns are the
    // rotated, scaled semi-axis vectors.
    mat3 R = quatToMat3(normalize(rotation));
    mat3 M = mat3(R[0] * scale.x, R[1] * scale.y, R[2] * scale.z);

    // Linear (rotation-only) part of the model-view transform — a
    // covariance only transforms by the linear part of a change of basis,
    // translation doesn't apply. The Points object itself carries no
    // extra model scale/rotation (positions arrive already in world
    // units), so mat3(modelViewMatrix) is exactly the view rotation.
    mat3 W = mat3(modelViewMatrix);
    mat3 WM = W * M; // columns = view-space semi-axis vectors

    // Focal length in drawing-buffer pixels, derived from the symmetric-
    // frustum perspective projection matrix (P[0][0]/P[1][1] encode
    // 1/tan(fov/2), scaled by aspect for x) and the real resolution.
    float fx = projectionMatrix[0][0] * uResolution.x * 0.5;
    float fy = projectionMatrix[1][1] * uResolution.y * 0.5;

    // EWA splatting: local-affine (Jacobian of the perspective projection,
    // evaluated at this point's own view-space position) approximation,
    // Sigma' = J * Sigma_view * J^T = (J*WM) * (J*WM)^T:
    //   J = [ fx/w,   0,    fx*t.x/w^2 ]
    //       [ 0,      fy/w, fy*t.y/w^2 ]     (w = viewZ)
    float invW = 1.0 / viewZ;
    float invW2 = invW * invW;

    vec2 c0 = vec2(
      fx * WM[0].x * invW + fx * mvPosition.x * WM[0].z * invW2,
      fy * WM[0].y * invW + fy * mvPosition.y * WM[0].z * invW2
    );
    vec2 c1 = vec2(
      fx * WM[1].x * invW + fx * mvPosition.x * WM[1].z * invW2,
      fy * WM[1].y * invW + fy * mvPosition.y * WM[1].z * invW2
    );
    vec2 c2 = vec2(
      fx * WM[2].x * invW + fx * mvPosition.x * WM[2].z * invW2,
      fy * WM[2].y * invW + fy * mvPosition.y * WM[2].z * invW2
    );

    // Sigma' = sum of outer products of the three projected columns, plus
    // the standard +0.3px^2 low-pass dilation (Kerbl et al.) so a splat
    // viewed edge-on never collapses to a singular/degenerate ellipse.
    float covXX = c0.x * c0.x + c1.x * c1.x + c2.x * c2.x + 0.3;
    float covXY = c0.x * c0.y + c1.x * c1.y + c2.x * c2.y;
    float covYY = c0.y * c0.y + c1.y * c1.y + c2.y * c2.y + 0.3;

    float det = covXX * covYY - covXY * covXY;
    if (det <= 0.0) {
      vPointSize = 0.0;
      gl_PointSize = 0.0;
      vConic = vec3(0.0);
      gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
      return;
    }
    float invDet = 1.0 / det;

    // Conic = inverse of Sigma' = [[a,b],[b,c]], used by the fragment
    // shader as exp(-0.5*(a*dx^2 + 2*b*dx*dy + c*dy^2)).
    vConic = vec3(covYY * invDet, -covXY * invDet, covXX * invDet);

    // Size the point sprite from Sigma''s larger eigenvalue so the square
    // sprite fully covers ~3 standard deviations along the ellipse's
    // major axis, whatever its orientation.
    float mid = 0.5 * (covXX + covYY);
    float disc = sqrt(max(0.0, mid * mid - det));
    float lambdaMax = mid + disc;
    float pxSize = clamp(2.0 * 3.0 * sqrt(max(lambdaMax, 0.0)), 1.0, 1024.0);

    vPointSize = pxSize;
    gl_PointSize = pxSize;
    gl_Position = projectionMatrix * mvPosition;
  }
`;

const FRAGMENT_SHADER = `
  varying vec3 vColor;
  varying float vOpacity;
  varying vec3 vConic;
  varying float vPointSize;

  void main() {
    if (vPointSize <= 0.0) discard;

    // gl_PointCoord's origin is top-left with t increasing downward
    // (WebGL/GLSL ES spec) — the opposite of the y-up, NDC-aligned pixel
    // basis the vertex shader's covariance projection was built in. Flip
    // y so the conic's cross term (the ellipse's real orientation) comes
    // out correct rather than mirrored.
    vec2 delta = (gl_PointCoord - vec2(0.5)) * vPointSize;
    delta.y = -delta.y;

    float power = -0.5 * (vConic.x * delta.x * delta.x +
                           2.0 * vConic.y * delta.x * delta.y +
                           vConic.z * delta.y * delta.y);
    if (power > 0.0) discard; // numerical safety, shouldn't happen
    float alpha = exp(power) * vOpacity;
    if (alpha < 0.0039) discard; // < 1/255, not worth compositing
    gl_FragColor = vec4(vColor, alpha);
  }
`;

export class GaussianPlayer {
  private renderer: THREE.WebGLRenderer;
  private scene: THREE.Scene;
  private camera: THREE.PerspectiveCamera;
  private controls: OrbitControls;
  private points: THREE.Points | null = null;
  private geometry: THREE.BufferGeometry | null = null;
  private material: THREE.ShaderMaterial | null = null;
  private frames: FrameFieldViews[] = [];
  private frameCount = 0;
  private fps = 30;
  private container: HTMLElement;
  private rafId = 0;
  private playing = false;
  private frameIndex = 0;
  private lastAdvance = 0;
  private onFrameChange?: (i: number) => void;

  // Real per-frame back-to-front depth sort of the index buffer (see
  // updateDepthSort()). depthScratch is reused every frame to avoid
  // reallocating; sortIntervalFrames adapts to the measured real cost of
  // sorting this point count, per the module doc below.
  private pointCount = 0;
  private depthScratch = new Float32Array(0);
  private sortFrameCounter = 0;
  private sortIntervalFrames = 1;
  private forceFullSort = false;

  constructor(container: HTMLElement, onFrameChange?: (i: number) => void) {
    this.container = container;
    this.onFrameChange = onFrameChange;

    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(45, 1, 0.05, 50);
    this.camera.position.set(0, 0.5, 2.2);

    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    // Real screens go well past 2x today; cap at 3x rather than 2x so the
    // splats' fine anisotropic edges aren't needlessly blurred on high-DPI
    // displays. (No cap at all risks pathological drawing-buffer sizes on
    // exotic displays, so 3 stays a real, deliberate ceiling.)
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 3));
    container.appendChild(this.renderer.domElement);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.target.set(0, 0.35, 0);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.minDistance = 0.6;
    this.controls.maxDistance = 8;

    const grid = new THREE.GridHelper(4, 20, 0x2a2f3a, 0x1a1d24);
    (grid.material as THREE.Material).transparent = true;
    (grid.material as THREE.Material).opacity = 0.5;
    grid.position.y = -0.02;
    this.scene.add(grid);

    this.resize();
    window.addEventListener("resize", this.resize);
    this.animate();
  }

  resize = () => {
    const { clientWidth, clientHeight } = this.container;
    this.camera.aspect = clientWidth / Math.max(clientHeight, 1);
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(clientWidth, clientHeight);
    if (this.material) {
      const size = this.renderer.getDrawingBufferSize(new THREE.Vector2());
      (this.material.uniforms.uResolution.value as THREE.Vector2).set(size.x, size.y);
    }
  };

  load(data: FramesExportV2) {
    // v2 JSON frames arrive as plain number[] — wrapping each in a
    // Float32Array here is a real copy (unavoidable, JSON has no binary
    // numbers), done once at load rather than per-frame in setFrame() as
    // before. This path is only reachable for a "volumetric4d.frames.v2"
    // export; see loadBinary() for the zero-copy v3-bin path.
    const frames: FrameFieldViews[] = data.frames.map((f) => ({
      positions: new Float32Array(f.positions),
      colors: new Float32Array(f.colors),
      opacities: new Float32Array(f.opacities),
      rotations: new Float32Array(f.rotations),
      scales: new Float32Array(f.scales),
    }));
    this.initFrames(frames, data.frame_count, data.fps, data.point_count);
  }

  /**
   * Loads a "volumetric4d.frames.v3-bin" export: `manifest` is the small
   * JSON manifest, `buffer` is the raw frames.bin fetched via
   * response.arrayBuffer(). Every per-frame field array built here is a
   * zero-copy VIEW into `buffer` (see parseBinaryFrames) — no JSON.parse()
   * of the frame data, no per-field copy. From here on it feeds the exact
   * same geometry/shader pipeline as the v2 JSON path.
   */
  loadBinary(manifest: FramesManifestV3, buffer: ArrayBuffer) {
    const frames = parseBinaryFrames(manifest, buffer);
    this.initFrames(frames, manifest.frame_count, manifest.fps, manifest.point_count);
  }

  private initFrames(frames: FrameFieldViews[], frameCount: number, fps: number, pointCount: number) {
    this.frames = frames;
    this.frameCount = frameCount;
    this.fps = fps;
    this.frameIndex = 0;

    if (this.points) {
      this.scene.remove(this.points);
      this.geometry?.dispose();
      (this.points.material as THREE.Material).dispose();
    }

    const first = frames[0];
    const n = pointCount;
    this.pointCount = n;

    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.Float32BufferAttribute(first.positions, 3));
    geometry.setAttribute("color", new THREE.Float32BufferAttribute(first.colors, 3));
    geometry.setAttribute("opacity", new THREE.Float32BufferAttribute(first.opacities, 1));
    geometry.setAttribute("rotation", new THREE.Float32BufferAttribute(first.rotations, 4));
    geometry.setAttribute("scale", new THREE.Float32BufferAttribute(first.scales, 3));

    // Index buffer used purely for draw ORDER (back-to-front), never for
    // vertex dedup — every per-point attribute array stays laid out in
    // original point order; only this index list gets re-sorted.
    const indices = new Uint32Array(n);
    for (let i = 0; i < n; i++) indices[i] = i;
    geometry.setIndex(new THREE.Uint32BufferAttribute(indices, 1));

    const size = this.renderer.getDrawingBufferSize(new THREE.Vector2());
    const material = new THREE.ShaderMaterial({
      vertexShader: VERTEX_SHADER,
      fragmentShader: FRAGMENT_SHADER,
      vertexColors: true,
      transparent: true,
      depthWrite: false,
      // Real "over" alpha compositing (not additive) — correct as long
      // as splats are actually drawn back-to-front, which updateDepthSort()
      // maintains every render.
      blending: THREE.NormalBlending,
      uniforms: {
        uResolution: { value: new THREE.Vector2(size.x, size.y) },
      },
    });

    this.geometry = geometry;
    this.material = material;
    this.points = new THREE.Points(geometry, material);
    this.scene.add(this.points);

    this.depthScratch = new Float32Array(n);
    this.sortFrameCounter = 0;
    this.sortIntervalFrames = 1;
  }

  setFrame(index: number) {
    if (this.frames.length === 0 || !this.geometry) return;
    const clamped = Math.max(0, Math.min(this.frameCount - 1, index));
    this.frameIndex = clamped;
    const frame = this.frames[clamped];
    (this.geometry.getAttribute("position") as THREE.BufferAttribute).set(frame.positions);
    (this.geometry.getAttribute("color") as THREE.BufferAttribute).set(frame.colors);
    (this.geometry.getAttribute("opacity") as THREE.BufferAttribute).set(frame.opacities);
    (this.geometry.getAttribute("rotation") as THREE.BufferAttribute).set(frame.rotations);
    (this.geometry.getAttribute("scale") as THREE.BufferAttribute).set(frame.scales);
    this.geometry.getAttribute("position").needsUpdate = true;
    this.geometry.getAttribute("color").needsUpdate = true;
    this.geometry.getAttribute("opacity").needsUpdate = true;
    this.geometry.getAttribute("rotation").needsUpdate = true;
    this.geometry.getAttribute("scale").needsUpdate = true;
    this.onFrameChange?.(clamped);
  }

  play() {
    this.playing = true;
    this.lastAdvance = performance.now();
  }

  pause() {
    this.playing = false;
  }

  get isPlaying() {
    return this.playing;
  }

  get currentFrame() {
    return this.frameIndex;
  }

  get totalFrames() {
    return this.frameCount;
  }

  /** Diagnostic-only, used by the perf harness: current adaptive resort
   * interval (1 = every frame) and point count, so real measured fps can
   * be reported alongside the actual sort throttling in effect. */
  get sortDebugInfo() {
    return { sortIntervalFrames: this.sortIntervalFrames, pointCount: this.pointCount };
  }

  /** Diagnostic-only (used by the perf harness to measure the
   * un-mitigated cost): when true, disables the adaptive throttle and
   * forces a full resort every render, regardless of measured cost. */
  setDebugForceFullSort(force: boolean) {
    this.forceFullSort = force;
    this.sortFrameCounter = 0;
    this.sortIntervalFrames = 1;
  }

  /** Diagnostic-only (perf harness): the raw WebGL context, so a
   * benchmark can call gl.finish() to force real GPU completion into its
   * timing instead of only measuring JS-side command submission. */
  get glContextForTest(): WebGLRenderingContext | WebGL2RenderingContext {
    return this.renderer.getContext();
  }

  /** Diagnostic-only (perf harness): runs exactly one iteration of the
   * same per-render work the internal rAF loop does (controls update,
   * depth sort, render), callable synchronously in a tight loop. This
   * exists because a headless/backgrounded page's requestAnimationFrame
   * can be fully throttled by the browser (no compositor surface), which
   * would make rAF-based fps measurement measure the throttle, not the
   * real per-frame cost — calling this directly sidesteps that. */
  debugRenderFrame() {
    this.controls.update();
    this.camera.updateMatrixWorld();
    this.updateDepthSort();
    this.renderer.render(this.scene, this.camera);
  }

  /**
   * Real per-frame back-to-front depth sort of the index buffer, so
   * NormalBlending composites overlapping splats correctly (painter's
   * algorithm: farthest drawn first, nearest drawn last, on top).
   *
   * Depth key = the point's view-space z (camera.matrixWorldInverse's 3rd
   * row dotted with the point's world position) — cheaper than a full
   * matrix-vector multiply since only one component is needed, and
   * monotonic with true distance for sorting purposes. Sorting is done by
   * mutating the index attribute's own backing Uint32Array in place: it
   * starts as [0..N-1] and stays close to sorted frame-to-frame, so V8's
   * TimSort does much less work on average than a fresh random ordering
   * would cost.
   *
   * Real cost scales with N, so this is throttled adaptively rather than
   * unconditionally forced every render: if a sort's measured wall time
   * exceeds a small budget, the interval between resorts grows (skipping
   * more animation frames between resorts); if sorting is cheap, the
   * interval shrinks back toward 1 (every frame). Positions/colors/etc.
   * are still updated every frame regardless — only the *draw order* can
   * lag by up to a few frames under this throttle, which is visually
   * inconsequential for typical camera/playback motion. See
   * REAL_INTEGRATION_LOG.md for measured fps at N=4000/10000 with and
   * without this throttle.
   */
  private updateDepthSort() {
    if (!this.geometry || this.pointCount === 0) return;
    if (!this.forceFullSort) {
      this.sortFrameCounter++;
      if (this.sortFrameCounter % this.sortIntervalFrames !== 0) return;
    }

    const t0 = performance.now();

    const posAttr = this.geometry.getAttribute("position") as THREE.BufferAttribute;
    const pos = posAttr.array as Float32Array;
    const m = this.camera.matrixWorldInverse.elements; // column-major mat4
    const m2 = m[2],
      m6 = m[6],
      m10 = m[10],
      m14 = m[14];
    const depths = this.depthScratch;
    const n = this.pointCount;
    for (let i = 0; i < n; i++) {
      const b = i * 3;
      depths[i] = m2 * pos[b] + m6 * pos[b + 1] + m10 * pos[b + 2] + m14;
    }

    const indexAttr = this.geometry.getIndex();
    if (indexAttr) {
      const idx = indexAttr.array as Uint32Array;
      idx.sort((a, b) => depths[a] - depths[b]); // ascending viewZ: farthest (most negative) first
      indexAttr.needsUpdate = true;
    }

    if (this.forceFullSort) return;
    const sortMs = performance.now() - t0;
    const budgetMs = 4; // keep the JS-side sort well inside a 60fps (16.7ms) frame
    if (sortMs > budgetMs && this.sortIntervalFrames < 6) {
      this.sortIntervalFrames++;
    } else if (sortMs < budgetMs * 0.4 && this.sortIntervalFrames > 1) {
      this.sortIntervalFrames--;
    }
  }

  private animate = (t = 0) => {
    this.rafId = requestAnimationFrame(this.animate);

    if (this.playing && this.frames.length > 0) {
      const frameMs = 1000 / Math.max(this.fps, 1);
      if (t - this.lastAdvance >= frameMs) {
        this.lastAdvance = t;
        const next = (this.frameIndex + 1) % this.frameCount;
        this.setFrame(next);
      }
    }

    this.controls.update();
    this.camera.updateMatrixWorld();
    this.updateDepthSort();
    this.renderer.render(this.scene, this.camera);
  };

  dispose() {
    cancelAnimationFrame(this.rafId);
    window.removeEventListener("resize", this.resize);
    this.controls.dispose();
    this.geometry?.dispose();
    if (this.points) (this.points.material as THREE.Material).dispose();
    this.renderer.dispose();
    this.container.removeChild(this.renderer.domElement);
  }
}
```

#### `frontend/src/pages/Library.tsx`
```tsx
import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { api, type StudioSession } from "../api/client";
import { StatusBadge } from "../components/StatusBadge";

function formatDate(iso: string) {
  const d = new Date(iso);
  return d.toLocaleString(undefined, { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" });
}

export function Library() {
  const [sessions, setSessions] = useState<StudioSession[] | null>(null);

  const refresh = () => api.listSessions().then(setSessions).catch(() => setSessions([]));

  useEffect(() => {
    refresh();
    const id = setInterval(refresh, 4000);
    return () => clearInterval(id);
  }, []);

  const handleDelete = async (e: React.MouseEvent, id: string) => {
    e.preventDefault();
    e.stopPropagation();
    await api.deleteSession(id);
    refresh();
  };

  return (
    <div style={{ padding: "40px 48px", maxWidth: 1200 }}>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "baseline", marginBottom: 32 }}>
        <div>
          <h1 style={{ fontSize: 28, fontWeight: 700, margin: 0, letterSpacing: "-0.02em" }}>Capture Library</h1>
          <p className="text-secondary" style={{ marginTop: 6 }}>
            Every monocular capture and its reconstructed 4D avatar, in one place.
          </p>
        </div>
        <Link to="/capture" className="btn btn-primary">
          + New Capture
        </Link>
      </div>

      {sessions === null && <div className="text-secondary">Loading…</div>}

      {sessions && sessions.length === 0 && (
        <div className="panel fade-in" style={{ padding: 48, textAlign: "center" }}>
          <div style={{ fontSize: 15, fontWeight: 600, marginBottom: 8 }}>No captures yet</div>
          <p className="text-secondary" style={{ marginBottom: 20 }}>
            Record from your webcam to create your first 4D human avatar.
          </p>
          <Link to="/capture" className="btn btn-primary">
            Start capturing
          </Link>
        </div>
      )}

      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(260px, 1fr))", gap: 18 }}>
        {sessions?.map((s) => (
          <Link
            to={`/sessions/${s.id}`}
            key={s.id}
            className="panel fade-in"
            style={{ padding: 20, display: "block", position: "relative", overflow: "hidden" }}
          >
            <div
              style={{
                height: 120,
                borderRadius: "var(--radius-md)",
                background:
                  s.status === "complete"
                    ? "linear-gradient(135deg, rgba(47,230,196,0.18), rgba(139,123,255,0.18))"
                    : "var(--bg-2)",
                marginBottom: 16,
                display: "flex",
                alignItems: "center",
                justifyContent: "center",
              }}
            >
              <span style={{ fontSize: 12, color: "var(--text-tertiary)" }}>
                {s.status === "complete" ? "4D preview" : s.source}
              </span>
            </div>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start" }}>
              <div>
                <div style={{ fontWeight: 600, fontSize: 15 }}>{s.name}</div>
                <div className="text-tertiary" style={{ fontSize: 12, marginTop: 4 }}>
                  {formatDate(s.created_at)}
                </div>
              </div>
              <StatusBadge status={s.status} />
            </div>
            <button
              className="btn btn-danger"
              style={{ marginTop: 16, padding: "6px 12px", fontSize: 12 }}
              onClick={(e) => handleDelete(e, s.id)}
            >
              Delete
            </button>
          </Link>
        ))}
      </div>
    </div>
  );
}
```

#### `frontend/src/pages/Capture.tsx`
```tsx
import { useEffect, useRef, useState } from "react";
import { useNavigate } from "react-router-dom";
import { api } from "../api/client";

type CamState = "idle" | "requesting" | "live" | "denied" | "recording" | "uploading";

export function Capture() {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const recorderRef = useRef<MediaRecorder | null>(null);
  const chunksRef = useRef<Blob[]>([]);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [state, setState] = useState<CamState>("idle");
  const [seconds, setSeconds] = useState(0);
  const [name, setName] = useState("");
  const timerRef = useRef<number | null>(null);
  const navigate = useNavigate();

  useEffect(() => {
    return () => {
      streamRef.current?.getTracks().forEach((t) => t.stop());
      if (timerRef.current) window.clearInterval(timerRef.current);
    };
  }, []);

  const startCamera = async () => {
    setState("requesting");
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 1920 }, height: { ideal: 1080 } },
        audio: false,
      });
      streamRef.current = stream;
      if (videoRef.current) videoRef.current.srcObject = stream;
      setState("live");
    } catch {
      setState("denied");
    }
  };

  const startRecording = () => {
    if (!streamRef.current) return;
    chunksRef.current = [];
    const mimeType = MediaRecorder.isTypeSupported("video/webm;codecs=vp9") ? "video/webm;codecs=vp9" : "video/webm";
    const recorder = new MediaRecorder(streamRef.current, { mimeType });
    recorder.ondataavailable = (e) => {
      if (e.data.size > 0) chunksRef.current.push(e.data);
    };
    recorder.onstop = () => void handleUpload();
    recorder.start();
    recorderRef.current = recorder;
    setState("recording");
    setSeconds(0);
    timerRef.current = window.setInterval(() => setSeconds((s) => s + 1), 1000);
  };

  const stopRecording = () => {
    recorderRef.current?.stop();
    if (timerRef.current) window.clearInterval(timerRef.current);
  };

  const handleUpload = async () => {
    setState("uploading");
    const blob = new Blob(chunksRef.current, { type: "video/webm" });
    const session = await api.createSession(name.trim() || `Capture ${new Date().toLocaleTimeString()}`, "webcam");
    await api.uploadVideo(session.id, blob, "capture.webm");
    navigate(`/sessions/${session.id}`);
  };

  const handleFilePicked = async (file: File) => {
    setState("uploading");
    const session = await api.createSession(name.trim() || file.name, "upload");
    await api.uploadVideo(session.id, file, file.name);
    navigate(`/sessions/${session.id}`);
  };

  return (
    <div style={{ padding: "40px 48px", maxWidth: 900 }}>
      <h1 style={{ fontSize: 28, fontWeight: 700, margin: 0, letterSpacing: "-0.02em" }}>New Capture</h1>
      <p className="text-secondary" style={{ marginTop: 6, marginBottom: 28 }}>
        Record a short monocular clip — walk in place, turn slowly, a simple gesture. A few seconds is enough for a
        preview-quality 4D avatar.
      </p>

      <div style={{ marginBottom: 20 }}>
        <input
          value={name}
          onChange={(e) => setName(e.target.value)}
          placeholder="Capture name (optional)"
          style={{
            width: "100%",
            padding: "10px 14px",
            borderRadius: "var(--radius-sm)",
            border: "1px solid var(--border-subtle)",
            background: "var(--bg-1)",
            color: "var(--text-primary)",
            fontSize: 14,
          }}
        />
      </div>

      <div
        className="panel"
        style={{
          aspectRatio: "16/9",
          position: "relative",
          overflow: "hidden",
          display: "flex",
          alignItems: "center",
          justifyContent: "center",
          background: "var(--bg-1)",
        }}
      >
        <video
          ref={videoRef}
          autoPlay
          muted
          playsInline
          style={{
            width: "100%",
            height: "100%",
            objectFit: "cover",
            display: state === "live" || state === "recording" ? "block" : "none",
            transform: "scaleX(-1)",
          }}
        />

        {state === "idle" && (
          <button className="btn btn-primary" onClick={startCamera}>
            Enable Webcam
          </button>
        )}
        {state === "requesting" && <div className="text-secondary pulse">Requesting camera access…</div>}
        {state === "denied" && (
          <div style={{ textAlign: "center" }}>
            <div style={{ color: "var(--danger)", marginBottom: 10 }}>Camera access denied</div>
            <button className="btn" onClick={startCamera}>
              Try again
            </button>
          </div>
        )}
        {state === "uploading" && <div className="text-secondary pulse">Uploading capture…</div>}

        {state === "recording" && (
          <div
            className="mono"
            style={{
              position: "absolute",
              top: 16,
              left: 16,
              display: "flex",
              alignItems: "center",
              gap: 8,
              padding: "6px 12px",
              borderRadius: 999,
              background: "rgba(0,0,0,0.6)",
              fontSize: 13,
            }}
          >
            <span style={{ width: 8, height: 8, borderRadius: "50%", background: "var(--danger)" }} className="pulse" />
            REC {seconds}s
          </div>
        )}
      </div>

      <div style={{ display: "flex", gap: 12, marginTop: 20 }}>
        {state === "live" && (
          <button className="btn btn-primary" onClick={startRecording}>
            ● Start Recording
          </button>
        )}
        {state === "recording" && (
          <button className="btn btn-danger" onClick={stopRecording}>
            ■ Stop &amp; Reconstruct
          </button>
        )}
        <button className="btn" onClick={() => fileInputRef.current?.click()} disabled={state === "uploading"}>
          Upload a video instead
        </button>
        <input
          ref={fileInputRef}
          type="file"
          accept="video/*"
          style={{ display: "none" }}
          onChange={(e) => {
            const file = e.target.files?.[0];
            if (file) void handleFilePicked(file);
          }}
        />
      </div>

      <div className="text-tertiary" style={{ marginTop: 24, fontSize: 12 }}>
        Phone streaming capture is planned but not wired up yet — webcam and file upload work today.
      </div>
    </div>
  );
}
```

#### `frontend/src/pages/JobView.tsx`
```tsx
import { useEffect, useState } from "react";
import { useNavigate, useParams } from "react-router-dom";
import { api, type StudioSession } from "../api/client";
import { PipelineTracker } from "../components/PipelineTracker";
import { StatusBadge } from "../components/StatusBadge";

export function JobView() {
  const { id } = useParams<{ id: string }>();
  const navigate = useNavigate();
  const [session, setSession] = useState<StudioSession | null>(null);
  const [message, setMessage] = useState("Starting…");
  const [pct, setPct] = useState(0);

  useEffect(() => {
    if (!id) return;
    let cancelled = false;

    api.getSession(id).then((s) => {
      if (cancelled) return;
      setSession(s);
      setPct(s.progress_pct);
      if (s.status === "complete") navigate(`/sessions/${id}/view`, { replace: true });
    });

    const disconnect = api.connectSessionSocket(id, (event) => {
      if (event.type === "progress") {
        setPct(event.pct);
        setMessage(event.message);
        setSession((prev) => (prev ? { ...prev, current_stage: event.stage, progress_pct: event.pct } : prev));
      } else if (event.type === "status") {
        setSession((prev) => (prev ? { ...prev, status: event.status } : prev));
        if (event.status === "complete") navigate(`/sessions/${id}/view`, { replace: true });
        if (event.status === "error") setMessage(event.message ?? "Pipeline failed");
      }
    });

    return () => {
      cancelled = true;
      disconnect();
    };
  }, [id, navigate]);

  if (!session) return <div style={{ padding: 48 }} className="text-secondary">Loading session…</div>;

  return (
    <div style={{ padding: "40px 48px", maxWidth: 700 }}>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "baseline", marginBottom: 8 }}>
        <h1 style={{ fontSize: 26, fontWeight: 700, margin: 0, letterSpacing: "-0.02em" }}>{session.name}</h1>
        <StatusBadge status={session.status} />
      </div>
      <p className="text-secondary" style={{ marginBottom: 28 }}>
        Reconstructing a 4D avatar from your monocular capture. This stays on your machine — no cloud calls in this
        stage.
      </p>

      <PipelineTracker currentStage={session.current_stage} status={session.status} pct={pct} message={message} />

      {session.status === "error" && (
        <div
          className="panel"
          style={{ marginTop: 20, padding: 20, borderColor: "var(--danger)", color: "var(--danger)" }}
        >
          {session.error_message ?? "Something went wrong."}
        </div>
      )}
    </div>
  );
}
```

#### `frontend/src/pages/Viewer.tsx`
```tsx
import { useEffect, useRef, useState } from "react";
import { Link, useParams } from "react-router-dom";
import {
  api,
  fetchExportProbe,
  fetchFramesBinary,
  isV3Manifest,
  type FramesExport,
  type FramesManifestV3,
} from "../api/client";
import { GaussianPlayer } from "../viewer/gaussianPlayer";

export function Viewer() {
  const { id } = useParams<{ id: string }>();
  const containerRef = useRef<HTMLDivElement | null>(null);
  const playerRef = useRef<GaussianPlayer | null>(null);
  const [probe, setProbe] = useState<FramesExport | FramesManifestV3 | null>(null);
  const [binary, setBinary] = useState<ArrayBuffer | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [frame, setFrame] = useState(0);
  const [playing, setPlaying] = useState(true);

  useEffect(() => {
    if (!id) return;
    fetchExportProbe(id)
      .then(setProbe)
      .catch((e) => setError(String(e.message ?? e)));
  }, [id]);

  // Only a "volumetric4d.frames.v3-bin" manifest points at a frames.bin
  // the current player understands (self-describing binary blob carrying
  // real oriented-covariance splats). Any other/missing format --
  // including every v1/v2 JSON-only capture already in the Library, which
  // predates this binary-export upgrade and has no frames.bin at all --
  // is stale; detect that here rather than letting GaussianPlayer crash on
  // missing data.
  const isStale = probe !== null && !isV3Manifest(probe);
  const manifest = probe && isV3Manifest(probe) ? probe : null;

  // Manifest is tiny JSON and arrives first; the raw frame data (frames.bin)
  // is fetched separately as an ArrayBuffer only once we know the manifest
  // is actually the v3-bin format -- no point fetching a multi-hundred-MB
  // blob for a session we're about to show the stale message for.
  useEffect(() => {
    if (!id || !manifest) return;
    let cancelled = false;
    fetchFramesBinary(id)
      .then((buf) => {
        if (!cancelled) setBinary(buf);
      })
      .catch((e) => {
        if (!cancelled) setError(String(e.message ?? e));
      });
    return () => {
      cancelled = true;
    };
  }, [id, manifest]);

  useEffect(() => {
    if (!containerRef.current || !manifest || !binary) return;
    const player = new GaussianPlayer(containerRef.current, setFrame);
    player.loadBinary(manifest, binary);
    player.play();
    playerRef.current = player;
    return () => player.dispose();
  }, [manifest, binary]);

  const ready = manifest !== null && binary !== null;

  const togglePlay = () => {
    const player = playerRef.current;
    if (!player) return;
    if (player.isPlaying) {
      player.pause();
      setPlaying(false);
    } else {
      player.play();
      setPlaying(true);
    }
  };

  const scrub = (value: number) => {
    playerRef.current?.pause();
    setPlaying(false);
    playerRef.current?.setFrame(value);
    setFrame(value);
  };

  return (
    <div style={{ padding: "40px 48px", display: "flex", flexDirection: "column", height: "100vh" }}>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "baseline", marginBottom: 20 }}>
        <div>
          <h1 style={{ fontSize: 26, fontWeight: 700, margin: 0, letterSpacing: "-0.02em" }}>4D Viewer</h1>
          <p className="text-secondary" style={{ marginTop: 6 }}>Drag to orbit · scroll to zoom · scrub to step through time</p>
        </div>
        <div style={{ display: "flex", gap: 10 }}>
          <Link to="/" className="btn">
            Back to Library
          </Link>
          {id && manifest && (
            <a className="btn btn-primary" href={api.exportBinUrl(id)} download="capture-4d.bin">
              Export .bin
            </a>
          )}
          {id && isStale && (
            <a className="btn btn-primary" href={api.exportUrl(id)} download="capture-4d.json">
              Export .json
            </a>
          )}
        </div>
      </div>

      {error && (
        <div className="panel" style={{ padding: 24, color: "var(--danger)" }}>
          Export not ready: {error}
        </div>
      )}

      {!error && isStale && (
        <div className="panel" style={{ padding: 24, color: "var(--danger)" }}>
          This capture predates the binary-export upgrade (real oriented Gaussians,
          streamed as frames.bin) and can't be rendered — re-run this capture to see it.
        </div>
      )}

      {!error && !isStale && (
        <div
          className="panel"
          style={{ flex: 1, position: "relative", overflow: "hidden", minHeight: 320 }}
        >
          <div ref={containerRef} style={{ position: "absolute", inset: 0 }} />
          {!ready && (
            <div style={{ position: "absolute", inset: 0, display: "flex", alignItems: "center", justifyContent: "center" }}>
              <span className="text-secondary pulse">Loading volumetric data…</span>
            </div>
          )}
        </div>
      )}

      {manifest && binary && (
        <div style={{ display: "flex", alignItems: "center", gap: 16, marginTop: 20 }}>
          <button className="btn btn-primary" onClick={togglePlay} style={{ width: 96, justifyContent: "center" }}>
            {playing ? "❙❙ Pause" : "▶ Play"}
          </button>
          <input
            type="range"
            min={0}
            max={manifest.frame_count - 1}
            value={frame}
            onChange={(e) => scrub(Number(e.target.value))}
            style={{ flex: 1, accentColor: "var(--accent-teal)" }}
          />
          <span className="mono text-secondary" style={{ width: 90, textAlign: "right" }}>
            {frame + 1} / {manifest.frame_count}
          </span>
        </div>
      )}
    </div>
  );
}
```

#### `frontend/src/components/Sidebar.tsx`
```tsx
import { NavLink } from "react-router-dom";

const linkStyle = (active: boolean): React.CSSProperties => ({
  display: "flex",
  alignItems: "center",
  gap: 10,
  padding: "10px 14px",
  borderRadius: "var(--radius-sm)",
  fontSize: 14,
  fontWeight: 500,
  color: active ? "var(--text-primary)" : "var(--text-secondary)",
  background: active ? "var(--bg-2)" : "transparent",
  border: active ? "1px solid var(--border-subtle)" : "1px solid transparent",
});

export function Sidebar() {
  return (
    <aside
      style={{
        borderRight: "1px solid var(--border-subtle)",
        padding: "24px 16px",
        display: "flex",
        flexDirection: "column",
        gap: 24,
        position: "sticky",
        top: 0,
        height: "100vh",
      }}
    >
      <div style={{ display: "flex", alignItems: "center", gap: 10, padding: "0 6px" }}>
        <div
          style={{
            width: 28,
            height: 28,
            borderRadius: 8,
            background: "var(--accent-gradient)",
            boxShadow: "var(--shadow-glow-teal)",
          }}
        />
        <div style={{ fontSize: 15, fontWeight: 700, letterSpacing: "-0.01em" }}>Volumetric4D</div>
      </div>

      <nav style={{ display: "flex", flexDirection: "column", gap: 4 }}>
        <NavLink to="/" style={({ isActive }) => linkStyle(isActive)}>
          Library
        </NavLink>
        <NavLink to="/capture" style={({ isActive }) => linkStyle(isActive)}>
          New Capture
        </NavLink>
      </nav>

      <div style={{ marginTop: "auto", padding: "12px 6px", fontSize: 12, color: "var(--text-tertiary)" }}>
        <div>Stage A: local monocular 4D</div>
        <div>Stage B: multiview synth — off</div>
      </div>
    </aside>
  );
}
```

#### `frontend/src/components/StatusBadge.tsx`
```tsx
import type { SessionStatus } from "../api/client";

const STYLES: Record<SessionStatus, { color: string; bg: string; label: string; pulse?: boolean }> = {
  created: { color: "#9ba0ae", bg: "rgba(155,160,174,0.14)", label: "Created" },
  queued: { color: "#ffb84d", bg: "rgba(255,184,77,0.14)", label: "Queued" },
  processing: { color: "#8b7bff", bg: "rgba(139,123,255,0.16)", label: "Processing", pulse: true },
  complete: { color: "#2fe6c4", bg: "rgba(47,230,196,0.14)", label: "Complete" },
  error: { color: "#ff6b6b", bg: "rgba(255,107,107,0.14)", label: "Error" },
};

export function StatusBadge({ status }: { status: SessionStatus }) {
  const s = STYLES[status] ?? STYLES.created;
  return (
    <span className="badge" style={{ color: s.color, background: s.bg }}>
      <span className={`badge-dot${s.pulse ? " pulse" : ""}`} />
      {s.label}
    </span>
  );
}
```

#### `frontend/src/components/PipelineTracker.tsx`
```tsx
interface Stage {
  key: string;
  label: string;
  hint: string;
}

const STAGES: Stage[] = [
  { key: "preprocess", label: "Pose & Matting", hint: "Frame extraction, segmentation, SMPL-X tracking" },
  { key: "reconstruct", label: "Gaussian Fitting", hint: "Pose-conditioned dynamic Gaussian avatar" },
  { key: "export", label: "Export", hint: "Baking the animated splat sequence" },
  { key: "done", label: "Complete", hint: "Ready to view" },
];

function stageState(stageKey: string, currentStage: string | null, status: string): "done" | "active" | "pending" {
  const order = STAGES.map((s) => s.key);
  const curIdx = order.indexOf(currentStage ?? "");
  const idx = order.indexOf(stageKey);
  if (status === "complete") return "done";
  if (status === "error") return idx <= curIdx ? "done" : "pending";
  if (curIdx === -1) return "pending";
  if (idx < curIdx) return "done";
  if (idx === curIdx) return "active";
  return "pending";
}

export function PipelineTracker({
  currentStage,
  status,
  pct,
  message,
}: {
  currentStage: string | null;
  status: string;
  pct: number;
  message: string;
}) {
  return (
    <div className="panel" style={{ padding: 28 }}>
      <div style={{ display: "flex", flexDirection: "column", gap: 20 }}>
        {STAGES.map((stage) => {
          const state = stageState(stage.key, currentStage, status);
          return (
            <div key={stage.key} style={{ display: "flex", gap: 16, alignItems: "flex-start" }}>
              <div
                style={{
                  width: 28,
                  height: 28,
                  borderRadius: "50%",
                  flexShrink: 0,
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "center",
                  fontSize: 13,
                  fontWeight: 700,
                  background:
                    state === "done"
                      ? "var(--accent-teal-dim)"
                      : state === "active"
                      ? "var(--accent-violet-dim)"
                      : "var(--bg-2)",
                  color: state === "done" ? "var(--accent-teal)" : state === "active" ? "var(--accent-violet)" : "var(--text-tertiary)",
                  border: `1px solid ${state === "pending" ? "var(--border-subtle)" : "transparent"}`,
                }}
                className={state === "active" ? "pulse" : undefined}
              >
                {state === "done" ? "✓" : STAGES.indexOf(stage) + 1}
              </div>
              <div style={{ flex: 1 }}>
                <div
                  style={{
                    fontSize: 14,
                    fontWeight: 600,
                    color: state === "pending" ? "var(--text-tertiary)" : "var(--text-primary)",
                  }}
                >
                  {stage.label}
                </div>
                <div style={{ fontSize: 12, color: "var(--text-tertiary)", marginTop: 2 }}>{stage.hint}</div>
                {state === "active" && (
                  <div style={{ marginTop: 10 }}>
                    <div
                      style={{
                        height: 6,
                        borderRadius: 4,
                        background: "var(--bg-2)",
                        overflow: "hidden",
                      }}
                    >
                      <div
                        style={{
                          height: "100%",
                          width: `${Math.round(pct * 100)}%`,
                          background: "var(--accent-gradient)",
                          transition: "width 0.3s ease",
                        }}
                      />
                    </div>
                    <div className="mono" style={{ fontSize: 11, color: "var(--text-secondary)", marginTop: 6 }}>
                      {message} — {Math.round(pct * 100)}%
                    </div>
                  </div>
                )}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
```

#### `frontend/src/styles/tokens.css`
```css
:root {
  --bg-0: #0a0b0f;
  --bg-1: #12141a;
  --bg-2: #191c24;
  --bg-panel: rgba(255, 255, 255, 0.03);
  --border-subtle: rgba(255, 255, 255, 0.08);
  --border-strong: rgba(255, 255, 255, 0.16);

  --text-primary: #f2f3f7;
  --text-secondary: #9ba0ae;
  --text-tertiary: #656b7a;

  --accent-teal: #2fe6c4;
  --accent-teal-dim: rgba(47, 230, 196, 0.16);
  --accent-violet: #8b7bff;
  --accent-violet-dim: rgba(139, 123, 255, 0.16);
  --accent-gradient: linear-gradient(135deg, var(--accent-teal), var(--accent-violet));

  --danger: #ff6b6b;
  --danger-dim: rgba(255, 107, 107, 0.14);
  --warn: #ffb84d;
  --warn-dim: rgba(255, 184, 77, 0.14);
  --success: #2fe6c4;

  --radius-sm: 8px;
  --radius-md: 14px;
  --radius-lg: 22px;

  --shadow-panel: 0 20px 60px -20px rgba(0, 0, 0, 0.55);
  --shadow-glow-teal: 0 0 40px -8px rgba(47, 230, 196, 0.35);
  --shadow-glow-violet: 0 0 40px -8px rgba(139, 123, 255, 0.35);

  --font-sans: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  --font-mono: "JetBrains Mono", "SF Mono", Consolas, monospace;

  color-scheme: dark;
}
```

#### `frontend/src/styles/global.css`
```css
@import "./tokens.css";

* {
  box-sizing: border-box;
}

html,
body,
#root {
  height: 100%;
  margin: 0;
}

body {
  background: radial-gradient(ellipse 120% 80% at 50% -10%, #1a1230 0%, var(--bg-0) 55%), var(--bg-0);
  color: var(--text-primary);
  font-family: var(--font-sans);
  -webkit-font-smoothing: antialiased;
  overflow-x: hidden;
}

a {
  color: inherit;
  text-decoration: none;
}

button {
  font-family: inherit;
}

::-webkit-scrollbar {
  width: 10px;
  height: 10px;
}
::-webkit-scrollbar-thumb {
  background: var(--border-strong);
  border-radius: 8px;
}
::-webkit-scrollbar-track {
  background: transparent;
}

.app-shell {
  display: grid;
  grid-template-columns: 240px 1fr;
  min-height: 100vh;
}

.panel {
  background: var(--bg-panel);
  border: 1px solid var(--border-subtle);
  border-radius: var(--radius-lg);
  box-shadow: var(--shadow-panel);
  backdrop-filter: blur(20px);
}

.text-secondary {
  color: var(--text-secondary);
}

.text-tertiary {
  color: var(--text-tertiary);
}

.mono {
  font-family: var(--font-mono);
}

.btn {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  padding: 10px 18px;
  border-radius: var(--radius-sm);
  border: 1px solid var(--border-strong);
  background: var(--bg-2);
  color: var(--text-primary);
  font-size: 14px;
  font-weight: 500;
  cursor: pointer;
  transition: transform 0.15s ease, border-color 0.15s ease, box-shadow 0.15s ease;
}
.btn:hover {
  border-color: var(--accent-teal);
  box-shadow: var(--shadow-glow-teal);
  transform: translateY(-1px);
}
.btn:disabled {
  opacity: 0.4;
  cursor: not-allowed;
  transform: none;
  box-shadow: none;
}
.btn-primary {
  background: var(--accent-gradient);
  color: #071012;
  border-color: transparent;
}
.btn-primary:hover {
  box-shadow: var(--shadow-glow-violet);
}
.btn-danger:hover {
  border-color: var(--danger);
  box-shadow: 0 0 40px -8px rgba(255, 107, 107, 0.35);
}

.badge {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 4px 10px;
  border-radius: 999px;
  font-size: 12px;
  font-weight: 600;
  letter-spacing: 0.02em;
  text-transform: uppercase;
}
.badge-dot {
  width: 6px;
  height: 6px;
  border-radius: 50%;
  background: currentColor;
}

@keyframes pulse {
  0%, 100% { opacity: 1; }
  50% { opacity: 0.4; }
}
.pulse {
  animation: pulse 1.6s ease-in-out infinite;
}

@keyframes fade-in {
  from { opacity: 0; transform: translateY(6px); }
  to { opacity: 1; transform: translateY(0); }
}
.fade-in {
  animation: fade-in 0.4s ease both;
}
```

---

## Not included in this export

- `frontend/src/viewer/syntheticV2.ts` and `frontend/src/perfTest.ts` / `frontend/perf-test.html` — dev-only synthetic-data generator and fps benchmarking harness used during the splatting-quality workflow rounds, not part of the running app's user-facing path.
- `research/NOTES.md` and `research/REAL_INTEGRATION_LOG.md` — the living research notes and the append-only decision/evidence log referenced throughout the code comments above. Read those directly for the full history of every real vs. approximated decision, exact commands run, and measured numbers.
- Generated/vendored content: `backend/.venv/`, `backend/studio.db`, `backend/sessions/*` (per-capture data), `frontend/node_modules/`, `frontend/dist/`.

