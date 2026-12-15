# Volumetric4D Studio — Codebase Export (2/5: Backend Core)

Part of a 5-file export. See CODEBASE_00_CONCEPT.md for the project concept/architecture. Covers: requirements.txt, main.py, db.py, ws_hub.py, orchestrator.py, stage_preprocess.py, stage_reconstruct.py, stage_export.py, multiview_synthesizer.py.

### Project config

#### `.claude/launch.json`
```json
{
  "version": "0.0.1",
  "configurations": [
    {
      "name": "volumetric4d-frontend",
      "runtimeExecutable": "npm",
      "runtimeArgs": ["--prefix", "volumetric4d-studio/frontend", "run", "dev"],
      "port": 5173
    }
  ]
}
```

---

### Backend (`backend/`)

#### `backend/requirements.txt`
```
# Core API
fastapi==0.115.0
uvicorn[standard]==0.30.6
websockets==13.1
python-multipart==0.0.9
aiosqlite==0.20.0
pydantic==2.9.2

# Media / pipeline plumbing (Stage A stubs use these; heavier ML deps
# — torch, rvm, smplx, gaussian-splatting rasterizer — are installed
# separately, see README "Getting started", since they're large,
# GPU-build-specific, and installed/verified in isolation per stage.)
numpy==2.1.1
pillow==10.4.0

# Real matting (Environment & Matting phase, see research/REAL_INTEGRATION_LOG.md).
# torch/torchvision are the CUDA 12.8 build (works on RTX 5060 / sm_120 with
# driver CUDA 12.9 — install with:
#   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
# If no CUDA-capable GPU is present, plain `pip install torch torchvision`
# (CPU build) also works with the same matting.py code, just slower.
torch==2.11.0+cu128
torchvision==0.26.0+cu128
opencv-python-headless==5.0.0.93

# Matting model itself (PeterL1n/RobustVideoMatting, mobilenetv3 backbone) is
# fetched at runtime via torch.hub — no extra pip package. If torch.hub's
# GitHub download fails (network/cert issues), matting.py falls back to
# rembg (ONNX u2net, no license gate); install it only if that fallback path
# is actually needed:
#   pip install rembg==2.0.59

# Real pose estimation (Pose Estimation phase, see
# research/REAL_INTEGRATION_LOG.md). MediaPipe Pose Landmarker — NOT SMPL-X
# (gated license, see project notes) — chosen because its wheel installed
# cleanly on this venv's Python 3.13.9 (no fallback to torchvision
# keypointrcnn was needed). Gives 33-point 2D image-space + real-world 3D
# ("world") landmarks per frame. Runs on CPU only in this Python/OS build
# (no GPU delegate available), ~25-40ms/frame.
mediapipe==1.0.1
# The actual model weights (~9.2MB) are NOT a pip package — fetched once via:
#   curl -L -o app/models/pose_landmarker_full.task https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task
# (public, ungated Google model storage; the file is expected at
# backend/app/models/pose_landmarker_full.task by pose_smplx.py)

# Dense Per-Pixel Splatting pass (see research/REAL_INTEGRATION_LOG.md):
# gaussian_avatar.py now imports scipy.spatial.cKDTree directly (real
# per-frame nearest-neighbour lookups from each dense grid cell to the
# topology proxy, for depth/orientation). scipy was already present in this
# venv as a transitive dependency (pulled in via mediapipe's own dependency
# chain, e.g. matplotlib) — pinning it explicitly now that it's a direct
# import, not just relying on it staying transitively installed.
scipy==1.18.1
```

#### `backend/app/main.py`
```python
from __future__ import annotations

import asyncio
import uuid
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

from app import db
from app.pipeline.orchestrator import SESSIONS_ROOT, run_pipeline
from app.ws_hub import hub

app = FastAPI(title="Volumetric 4D Studio API")

# NOTE: GZipMiddleware was removed here (was: `app.add_middleware(GZipMiddleware,
# minimum_size=1024)`). It was added purely to compress the old all-JSON
# "volumetric4d.frames.v2" export (`export/frames.json`), which at the Dense
# Per-Pixel Splatting pass's point density measured 368MB and took a real
# measured 26.9s of synchronous CPU time to gzip (compresslevel=9) on every
# single request -- see research/REAL_INTEGRATION_LOG.md's "Dense Per-Pixel
# Splatting" and "Binary Export -- Backend" sections. The new
# "volumetric4d.frames.v3-bin" export replaces that JSON file with
# `frames.bin` (raw binary, served uncompressed on purpose -- this app runs
# locally over loopback, so skipping compression entirely is strictly
# better than paying to compress it) plus a small `manifest.json`. No other
# route in this app serves a response anywhere near gzip's 1KB threshold in
# a way that would meaningfully benefit, so the middleware was removed
# outright rather than re-scoped.

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
async def on_startup() -> None:
    await db.init_db()
    SESSIONS_ROOT.mkdir(parents=True, exist_ok=True)


@app.get("/health")
async def health() -> dict:
    return {"ok": True}


class CreateSessionBody(BaseModel):
    name: str = "Untitled capture"
    source: str = "webcam"


@app.post("/sessions")
async def create_session(body: CreateSessionBody) -> dict:
    conn = await db.get_db()
    try:
        session_id = uuid.uuid4().hex[:12]
        created_at = datetime.now(timezone.utc).isoformat()
        await db.create_session(conn, session_id, body.name, created_at, body.source)
        return await db.get_session(conn, session_id)
    finally:
        await conn.close()


@app.get("/sessions")
async def get_sessions() -> list[dict]:
    conn = await db.get_db()
    try:
        return await db.list_sessions(conn)
    finally:
        await conn.close()


@app.get("/sessions/{session_id}")
async def get_session(session_id: str) -> dict:
    conn = await db.get_db()
    try:
        session = await db.get_session(conn, session_id)
        if not session:
            raise HTTPException(404, "session not found")
        return session
    finally:
        await conn.close()


@app.delete("/sessions/{session_id}")
async def delete_session(session_id: str) -> dict:
    conn = await db.get_db()
    try:
        await db.delete_session(conn, session_id)
        return {"ok": True}
    finally:
        await conn.close()


@app.post("/sessions/{session_id}/upload")
async def upload_video(session_id: str, file: UploadFile = File(...)) -> dict:
    conn = await db.get_db()
    try:
        session = await db.get_session(conn, session_id)
        if not session:
            raise HTTPException(404, "session not found")

        work_dir = SESSIONS_ROOT / session_id
        work_dir.mkdir(parents=True, exist_ok=True)
        suffix = Path(file.filename or "capture.webm").suffix or ".webm"
        video_path = work_dir / f"raw{suffix}"
        data = await file.read()
        video_path.write_bytes(data)

        await db.update_session(conn, session_id, video_path=str(video_path), status="queued")
    finally:
        await conn.close()

    asyncio.create_task(run_pipeline(session_id, video_path))
    return {"ok": True, "video_path": str(video_path)}


@app.get("/sessions/{session_id}/export/frames.json")
async def get_export(session_id: str) -> FileResponse:
    # Legacy v1/v2 sessions only -- new sessions (format
    # "volumetric4d.frames.v3-bin") no longer write this file at all (see
    # stage_export.py). Left in place, untouched, so old sessions already
    # on disk keep working exactly as before.
    export_path = SESSIONS_ROOT / session_id / "export" / "frames.json"
    if not export_path.exists():
        raise HTTPException(404, "export not ready")
    return FileResponse(export_path, media_type="application/json")


@app.get("/sessions/{session_id}/export/manifest.json")
async def get_export_manifest(session_id: str) -> FileResponse:
    manifest_path = SESSIONS_ROOT / session_id / "export" / "manifest.json"
    if not manifest_path.exists():
        raise HTTPException(404, "export not ready")
    return FileResponse(manifest_path, media_type="application/json")


@app.get("/sessions/{session_id}/export/frames.bin")
async def get_export_frames_bin(session_id: str) -> FileResponse:
    bin_path = SESSIONS_ROOT / session_id / "export" / "frames.bin"
    if not bin_path.exists():
        raise HTTPException(404, "export not ready")
    # application/octet-stream, and deliberately NOT run through gzip (the
    # GZipMiddleware that used to wrap every response here was removed
    # outright -- see the comment above app.add_middleware(CORSMiddleware, ...)
    # for the real measured numbers this decision is based on).
    return FileResponse(bin_path, media_type="application/octet-stream")


@app.websocket("/ws/sessions/{session_id}")
async def ws_session(websocket: WebSocket, session_id: str) -> None:
    await hub.connect(session_id, websocket)
    try:
        while True:
            await websocket.receive_text()  # client doesn't send anything meaningful; keeps conn open
    except WebSocketDisconnect:
        pass
    finally:
        await hub.disconnect(session_id, websocket)
```

#### `backend/app/db.py`
```python
"""Tiny async SQLite layer for session/job bookkeeping.

No ORM — the schema is small enough that raw SQL stays readable, and it
keeps the dependency footprint light next to the (already heavy) ML stack
this backend will grow into.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import aiosqlite

DB_PATH = Path(__file__).resolve().parent.parent / "studio.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    created_at TEXT NOT NULL,
    source TEXT NOT NULL DEFAULT 'webcam',      -- webcam | upload | phone (future)
    status TEXT NOT NULL DEFAULT 'created',     -- created | processing | complete | error
    current_stage TEXT,
    progress_pct REAL NOT NULL DEFAULT 0,
    video_path TEXT,
    export_path TEXT,
    error_message TEXT,
    meta_json TEXT NOT NULL DEFAULT '{}'
);
"""


async def get_db() -> aiosqlite.Connection:
    db = await aiosqlite.connect(DB_PATH)
    db.row_factory = aiosqlite.Row
    return db


async def init_db() -> None:
    async with aiosqlite.connect(DB_PATH) as db:
        await db.executescript(SCHEMA)
        await db.commit()


async def create_session(db: aiosqlite.Connection, id_: str, name: str, created_at: str, source: str) -> None:
    await db.execute(
        "INSERT INTO sessions (id, name, created_at, source) VALUES (?, ?, ?, ?)",
        (id_, name, created_at, source),
    )
    await db.commit()


async def list_sessions(db: aiosqlite.Connection) -> list[dict[str, Any]]:
    cur = await db.execute("SELECT * FROM sessions ORDER BY created_at DESC")
    rows = await cur.fetchall()
    return [dict(r) for r in rows]


async def get_session(db: aiosqlite.Connection, id_: str) -> Optional[dict[str, Any]]:
    cur = await db.execute("SELECT * FROM sessions WHERE id = ?", (id_,))
    row = await cur.fetchone()
    return dict(row) if row else None


async def update_session(db: aiosqlite.Connection, id_: str, **fields: Any) -> None:
    if not fields:
        return
    if "meta" in fields:
        fields["meta_json"] = json.dumps(fields.pop("meta"))
    cols = ", ".join(f"{k} = ?" for k in fields)
    await db.execute(f"UPDATE sessions SET {cols} WHERE id = ?", (*fields.values(), id_))
    await db.commit()


async def delete_session(db: aiosqlite.Connection, id_: str) -> None:
    await db.execute("DELETE FROM sessions WHERE id = ?", (id_,))
    await db.commit()
```

#### `backend/app/ws_hub.py`
```python
"""In-process pub/sub for per-session pipeline progress.

One FastAPI process, one dict of session_id -> connected WebSockets. Good
enough for a single-machine studio app; if this ever needs multiple worker
processes, swap this for Redis pub/sub without touching call sites.
"""
from __future__ import annotations

import asyncio
import json
from collections import defaultdict

from fastapi import WebSocket


class WSHub:
    def __init__(self) -> None:
        self._conns: dict[str, set[WebSocket]] = defaultdict(set)
        self._lock = asyncio.Lock()

    async def connect(self, session_id: str, ws: WebSocket) -> None:
        await ws.accept()
        async with self._lock:
            self._conns[session_id].add(ws)

    async def disconnect(self, session_id: str, ws: WebSocket) -> None:
        async with self._lock:
            self._conns[session_id].discard(ws)

    async def broadcast(self, session_id: str, event: dict) -> None:
        dead = []
        for ws in list(self._conns.get(session_id, ())):
            try:
                await ws.send_text(json.dumps(event))
            except Exception:
                dead.append(ws)
        if dead:
            async with self._lock:
                for ws in dead:
                    self._conns[session_id].discard(ws)


hub = WSHub()
```

#### `backend/app/pipeline/orchestrator.py`
```python
"""Runs a session's full pipeline (preprocess -> reconstruct -> export),
persisting progress to SQLite and broadcasting it over the session's
WebSocket channel as it goes.
"""
from __future__ import annotations

import traceback
from pathlib import Path

from app import db
from app.ws_hub import hub
from app.pipeline import stage_preprocess, stage_reconstruct, stage_export

SESSIONS_ROOT = Path(__file__).resolve().parent.parent.parent / "sessions"


async def _emit(session_id: str, conn, stage: str, pct: float, message: str) -> None:
    await db.update_session(conn, session_id, current_stage=stage, progress_pct=pct)
    await hub.broadcast(session_id, {"type": "progress", "stage": stage, "pct": pct, "message": message})


async def run_pipeline(session_id: str, video_path: Path) -> None:
    conn = await db.get_db()
    try:
        await db.update_session(conn, session_id, status="processing", current_stage="preprocess", progress_pct=0.0)
        await hub.broadcast(session_id, {"type": "status", "status": "processing"})

        work_dir = SESSIONS_ROOT / session_id
        pre = await stage_preprocess.run(
            video_path, work_dir,
            on_progress=lambda pct, msg: _emit(session_id, conn, "preprocess", pct, msg),
        )

        frames = await stage_reconstruct.run(
            video_path, pre["frame_paths"], pre["poses"],
            on_progress=lambda pct, msg: _emit(session_id, conn, "reconstruct", pct, msg),
            masks=pre.get("masks"),
        )

        export_path = await stage_export.run(
            frames, work_dir / "export", fps=12,
            on_progress=lambda pct, msg: _emit(session_id, conn, "export", pct, msg),
        )

        await db.update_session(
            conn, session_id,
            status="complete", current_stage="done", progress_pct=1.0,
            export_path=str(export_path),
        )
        await hub.broadcast(session_id, {"type": "status", "status": "complete", "export_path": str(export_path)})
    except Exception as exc:  # noqa: BLE001 — surface any stage failure to the UI
        tb = traceback.format_exc()
        await db.update_session(conn, session_id, status="error", error_message=f"{exc}\n{tb}")
        await hub.broadcast(session_id, {"type": "status", "status": "error", "message": str(exc)})
    finally:
        await conn.close()
```

#### `backend/app/pipeline/stage_preprocess.py`
```python
"""Stage 1: frame extraction (real, via ffmpeg) + real matting/pose per frame.

Integration phase note (see research/REAL_INTEGRATION_LOG.md "Integration &
Test"): this loop used to call the stateless `matting.estimate_mask` /
`pose_smplx.estimate_pose` once per frame, discarding matting's real
recurrent state and pose's real VIDEO-mode temporal filtering every
iteration (both prior phases flagged this explicitly). It now drives
`matting.RVMMatting` and `pose_smplx.PoseTracker` directly, one shared
instance per clip, stepped frame-by-frame inside the same progress loop --
so we get RVM's real temporal smoothing and MediaPipe's real cross-frame
tracking, while still emitting a progress event every 5 frames exactly as
before (no regression to the live progress UI).

The real per-frame masks (not just their `.shape`) are now returned too,
so `stage_reconstruct.py` / `gaussian_avatar.fit()` can reuse them instead
of paying for a second full RVM pass over the same clip.
"""
from __future__ import annotations

import asyncio
import os
import shutil
from pathlib import Path
from typing import Callable, Awaitable

import numpy as np
from PIL import Image

from app.workers import matting, pose_smplx

ProgressCB = Callable[[float, str], Awaitable[None]]

# Real ~20s capture cap (was 60 frames / 5s "fast preview" cap). See
# REAL_INTEGRATION_LOG.md's "Real Splatting -- Backend" section for the
# real wall-clock measurement (MediaPipe pose tracking is CPU-only on this
# machine, ~25ms/frame) this number is based on, and the tradeoff reasoning
# for not going higher (total pipeline time starts trending toward a
# minute-plus at the current, much denser v2 point count).
MAX_FRAMES = 240
EXTRACT_FPS = 12  # must match the frame interval fed to pose_smplx.PoseTracker below

# Absolute path to the ffmpeg binary, overridable via env var so the backend
# never depends on shell PATH state (winget installs don't add ffmpeg to
# PATH by default, and a fresh shell / service account may not have it set).
FFMPEG_BIN = os.environ.get(
    "FFMPEG_BIN",
    r"C:\Users\kris\AppData\Local\Microsoft\WinGet\Packages\Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe\ffmpeg-9.0-full_build\bin\ffmpeg.exe",
)


def ffmpeg_available() -> bool:
    return Path(FFMPEG_BIN).is_file() or shutil.which(FFMPEG_BIN) is not None


def _frame_hw(frame_path: Path) -> tuple[int, int]:
    with Image.open(frame_path) as im:
        return im.size[1], im.size[0]  # (H, W)


async def extract_frames(video_path: Path, frames_dir: Path, fps: int = EXTRACT_FPS) -> list[Path]:
    frames_dir.mkdir(parents=True, exist_ok=True)
    pattern = str(frames_dir / "frame_%04d.jpg")
    proc = await asyncio.create_subprocess_exec(
        FFMPEG_BIN, "-y", "-i", str(video_path), "-vf", f"fps={fps}",
        "-frames:v", str(MAX_FRAMES), pattern,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
    )
    _, stderr = await proc.communicate()
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {stderr.decode(errors='ignore')[-500:]}")
    return sorted(frames_dir.glob("frame_*.jpg"))


async def run(video_path: Path, work_dir: Path, on_progress: ProgressCB) -> dict:
    frames_dir = work_dir / "frames"
    await on_progress(0.02, "Extracting frames (ffmpeg)")
    frames = await extract_frames(video_path, frames_dir)
    if not frames:
        raise RuntimeError("No frames extracted from source video")

    total = len(frames)

    # One RVM instance / one PoseTracker instance per clip so their real
    # recurrent/temporal state actually carries across frames (see module
    # docstring). RVMMatting requires the real RVM backend; if only the
    # rembg fallback loaded, fall back to the stateless per-frame call --
    # still real segmentation, just without cross-frame smoothing.
    #
    # ORDER MATTERS: construct RVMMatting (torch/CUDA) BEFORE PoseTracker
    # (MediaPipe's CPU delegate) -- adversarial verification during the real
    # integration pass found the reverse order can hang the process
    # indefinitely on this machine (torch-CUDA + MediaPipe-CPU-delegate
    # init-order contention in one process). Not fully root-caused; keep
    # this order until it is.
    try:
        matter = matting.RVMMatting()
    except RuntimeError:
        matter = None
    tracker = pose_smplx.PoseTracker()
    frame_interval_ms = int(round(1000 / EXTRACT_FPS))

    masks = []
    poses = []
    matting_disabled = False
    try:
        for i, frame_path in enumerate(frames):
            if matting_disabled:
                mask = np.ones(_frame_hw(frame_path), dtype=np.float32)
            else:
                try:
                    mask = matter.step(frame_path) if matter is not None else matting.estimate_mask(frame_path)
                except Exception as exc:  # noqa: BLE001 -- last-resort degrade, never crash the session over matting
                    print(f"[stage_preprocess] matting backend unavailable ({exc!r}); "
                          f"degrading to full-foreground mask for the rest of this clip")
                    matting_disabled = True
                    mask = np.ones(_frame_hw(frame_path), dtype=np.float32)
            masks.append(mask)
            poses.append(tracker.step(frame_path, frame_interval_ms=frame_interval_ms))
            if i % 5 == 0:
                await on_progress(0.05 + 0.35 * (i / total), f"Tracking pose/mask — frame {i + 1}/{total}")
            await asyncio.sleep(0)  # yield to event loop between frames
    finally:
        if matter is not None:
            matter.reset()
        tracker.reset()

    await on_progress(0.40, f"Preprocess complete — {total} frames")
    return {"frame_paths": frames, "poses": poses, "masks": masks}
```

#### `backend/app/pipeline/stage_reconstruct.py`
```python
"""Stage 2: fit the pose-conditioned dynamic Gaussian avatar (real fitter,
see app/workers/gaussian_avatar.py)."""
from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Awaitable, Callable

import numpy as np

from app.workers import gaussian_avatar
from app.pipeline.multiview_synthesizer import get_synthesizer

ProgressCB = Callable[[float, str], Awaitable[None]]


async def run(
    video_path: Path,
    frame_paths: list[Path],
    poses: list[dict],
    on_progress: ProgressCB,
    masks: list[np.ndarray] | None = None,
) -> list[gaussian_avatar.FrameSplats]:
    """`masks` (optional): the real per-frame RVM alpha mattes already
    computed by `stage_preprocess.run()` (see its docstring). Threading them
    through here means `gaussian_avatar.fit()` doesn't need to run RVM a
    second time over the same clip -- see REAL_INTEGRATION_LOG.md's
    "Avatar Builder" phase, which flagged this exact duplicate-compute for
    the Integration phase to fix. If omitted (e.g. a caller that only has
    frame_paths/poses), `fit()` still works -- it computes its own masks.
    """
    await on_progress(0.42, "Checking for multiview synthesis (Stage B)")
    synthesizer = get_synthesizer()
    extra_views = await synthesizer.synthesize(video_path)
    if extra_views.view_video_paths:
        await on_progress(0.45, f"Using {len(extra_views.view_video_paths)} synthesized views")
    else:
        await on_progress(0.45, "Monocular-only reconstruction (no multiview synthesizer configured)")

    await on_progress(0.55, "Fitting canonical Gaussian avatar")
    await asyncio.sleep(0)
    frames = gaussian_avatar.fit(frame_paths, poses, masks=masks)
    await on_progress(0.80, f"Reconstruction complete — {len(frames)} animated frames")
    return frames
```

#### `backend/app/pipeline/stage_export.py`
```python
"""Stage 3: bake fitted frames into a portable binary export the frontend
viewer can load.

Format: "volumetric4d.frames.v3-bin" -- a small `manifest.json` (plain JSON,
still fine to gzip) plus a separate raw binary blob `frames.bin` (served
uncompressed). This replaces the old all-JSON "volumetric4d.frames.v2"
export (every float written out as fixed-decimal ASCII text) because at the
Dense Per-Pixel Splatting pass's point density (~16,000 points x 240 frames)
that JSON file measured 368MB on disk, and Starlette's GZipMiddleware took a
real measured 26.9s (compresslevel=9) to compress it on every single
request before the response even started -- on top of the browser then
needing to JSON.parse() a 368MB string. See
research/REAL_INTEGRATION_LOG.md's "Dense Per-Pixel Splatting" and "Binary
Export -- Backend" sections for the exact numbers this fix responds to.

Writing raw little-endian float32 bytes directly (`ndarray.astype('<f4')
.tobytes()`) means the server never text-formats a single number, and the
browser never JSON.parses one either -- it builds a `Float32Array` VIEW
straight into the fetched `ArrayBuffer`.

Byte layout (locked contract both the backend and frontend agents
implemented against, in parallel, without seeing each other's code):

manifest.json::

    {
      "format": "volumetric4d.frames.v3-bin",
      "frame_count": <int F>,
      "fps": <int>,
      "point_count": <int N>,
      "header_bytes": 24,
      "frame_stride_bytes": <int, = N*(3+3+4+3+1)*4>,
      "field_order": ["positions", "colors", "rotations", "scales", "opacities"],
      "field_components": [3, 3, 4, 3, 1]
    }

frames.bin::

    bytes  0- 7: ASCII magic "V4DSPLT1"
    bytes  8-11: uint32 LE frame_count   (must equal manifest's frame_count)
    bytes 12-15: uint32 LE fps
    bytes 16-19: uint32 LE point_count (N)
    bytes 20-23: uint32 LE reserved (0)
    then exactly frame_count blocks back-to-back, each frame_stride_bytes
    long: positions (N*3 f32) + colors (N*3 f32) + rotations (N*4 f32)
    + scales (N*3 f32) + opacities (N*1 f32), all little-endian, in that
    field order -- matching field_order/field_components above exactly.

Older "volumetric4d.frames.v1"/"volumetric4d.frames.v2" session exports
already on disk (`export/frames.json`) are left completely untouched by
this module -- not migrated, not deleted, not even read.
"""
from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Awaitable, Callable

import numpy as np

from app.workers.gaussian_avatar import FrameSplats

ProgressCB = Callable[[float, str], Awaitable[None]]

FORMAT_NAME = "volumetric4d.frames.v3-bin"
MAGIC = b"V4DSPLT1"  # exactly 8 ASCII bytes
HEADER_BYTES = 24
FIELD_ORDER = ["positions", "colors", "rotations", "scales", "opacities"]
FIELD_COMPONENTS = [3, 3, 4, 3, 1]  # components per point, index-aligned with FIELD_ORDER
_BYTES_PER_FLOAT32 = 4


def _frame_stride_bytes(point_count: int) -> int:
    """N*(3+3+4+3+1)*4 -- one frame block's exact byte length, per the
    locked contract. Kept as one function so the manifest's advertised
    stride and the writer's actual stride can never drift apart."""
    return point_count * sum(FIELD_COMPONENTS) * _BYTES_PER_FLOAT32


async def run(frames: list[FrameSplats], export_dir: Path, fps: int, on_progress: ProgressCB) -> Path:
    export_dir.mkdir(parents=True, exist_ok=True)
    frame_count = len(frames)
    point_count = int(frames[0].positions.shape[0]) if frames else 0
    stride = _frame_stride_bytes(point_count)

    header = struct.pack("<8sIIII", MAGIC, frame_count, fps, point_count, 0)
    assert len(header) == HEADER_BYTES

    bin_path = export_dir / "frames.bin"
    with open(bin_path, "wb") as fh:
        fh.write(header)
        for f in frames:
            # Raw little-endian float32 bytes, no text formatting of any
            # number at all -- this is the entire point of this format.
            # field_order is followed exactly (positions, colors,
            # rotations, scales, opacities) to match the manifest.
            for field_name in FIELD_ORDER:
                arr = getattr(f, field_name)
                fh.write(np.ascontiguousarray(arr, dtype="<f4").tobytes())

    manifest_path = export_dir / "manifest.json"
    # Small and plain JSON on purpose -- this file stays gzip-eligible;
    # only frames.bin needs to skip compression.
    manifest_text = (
        "{"
        f'"format":"{FORMAT_NAME}",'
        f'"frame_count":{frame_count},'
        f'"fps":{fps},'
        f'"point_count":{point_count},'
        f'"header_bytes":{HEADER_BYTES},'
        f'"frame_stride_bytes":{stride},'
        f'"field_order":{json.dumps(FIELD_ORDER)},'
        f'"field_components":{json.dumps(FIELD_COMPONENTS)}'
        "}"
    )
    manifest_path.write_text(manifest_text)

    # Sanity self-check before returning -- a round-trip parse of the
    # manifest plus a real on-disk size check, so a layout/writer bug fails
    # loudly here instead of silently shipping a corrupt export.
    with open(manifest_path) as mh:
        check = json.load(mh)
    assert check["format"] == FORMAT_NAME
    assert check["point_count"] == point_count
    assert check["frame_count"] == frame_count
    assert check["frame_stride_bytes"] == stride
    expected_size = HEADER_BYTES + frame_count * stride
    actual_size = bin_path.stat().st_size
    assert actual_size == expected_size, f"frames.bin size mismatch: {actual_size} != {expected_size}"

    await on_progress(0.98, "Export written")
    return bin_path
```

#### `backend/app/pipeline/multiview_synthesizer.py`
```python
"""Stage B slot: monocular -> multiview-consistent video synthesis.

This is the piece 4DAnyone (arXiv 2608.20335) solves with a diffusion model,
and it's also satisfiable today by other released multiview/4D diffusion
models (SV3D/SV4D-class). Those models need more VRAM than fits alongside
the rest of this pipeline on an 8GB card, so this stage is a pluggable,
optional pre-step to reconstruction rather than something Stage A depends on.

Swap `NoopMultiviewSynthesizer` for a real implementation (local if VRAM
allows, or a thin client that calls a rented cloud GPU) without touching
the orchestrator — it only depends on this ABC.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path


@dataclass
class SynthesizedViews:
    """Output of a multiview synthesis pass: extra pseudo-camera videos."""
    view_video_paths: list[Path]
    camera_params: list[dict]  # per-view intrinsics/extrinsics, synthesized or assumed


class MultiviewSynthesizer(ABC):
    @abstractmethod
    async def synthesize(self, source_video: Path, num_views: int = 8) -> SynthesizedViews:
        """Given one monocular clip, produce `num_views` additional consistent views."""
        raise NotImplementedError


class NoopMultiviewSynthesizer(MultiviewSynthesizer):
    """Default: no extra views. Stage A reconstructs from the single source view only.

    This keeps the pipeline fully local/runnable today. Quality upgrade path:
    implement a real synthesizer (SV3D/SV4D now, or 4DAnyone once released)
    and point the orchestrator at it via config — no other code changes needed.
    """

    async def synthesize(self, source_video: Path, num_views: int = 8) -> SynthesizedViews:
        return SynthesizedViews(view_video_paths=[], camera_params=[])


def get_synthesizer() -> MultiviewSynthesizer:
    # Single seam for swapping implementations later (env var / config driven).
    return NoopMultiviewSynthesizer()
```

