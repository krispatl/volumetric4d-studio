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

# Resolve an executable the backend process can actually launch. The previous
# machine-specific Winget path lived under a protected AppData package folder:
# PowerShell could display it, but a sandboxed FastAPI worker received WinError
# 5 from CreateProcess. ``imageio-ffmpeg`` supplies a versioned executable in
# this project's own virtual environment, avoiding that ACL boundary.
def _resolve_ffmpeg_bin() -> str:
    configured = os.environ.get("FFMPEG_BIN")
    if configured:
        return configured
    try:
        import imageio_ffmpeg

        bundled = imageio_ffmpeg.get_ffmpeg_exe()
        if Path(bundled).is_file():
            return bundled
    except (ImportError, OSError):
        pass
    discovered = shutil.which("ffmpeg")
    if discovered:
        return discovered
    raise RuntimeError(
        "ffmpeg is unavailable. Install imageio-ffmpeg in the backend virtual "
        "environment, put ffmpeg on PATH, or set FFMPEG_BIN to an executable path."
    )


FFMPEG_BIN = _resolve_ffmpeg_bin()


def ffmpeg_available() -> bool:
    try:
        return Path(FFMPEG_BIN).is_file() or shutil.which(FFMPEG_BIN) is not None
    except OSError:
        return False


def _frame_hw(frame_path: Path) -> tuple[int, int]:
    with Image.open(frame_path) as im:
        return im.size[1], im.size[0]  # (H, W)


async def extract_frames(video_path: Path, frames_dir: Path, fps: int = EXTRACT_FPS,
                         start_seconds: float = 0, duration_seconds: float = 20) -> list[Path]:
    from app.media import validate_range
    validate_range(start_seconds, duration_seconds)
    frames_dir.mkdir(parents=True, exist_ok=True)
    # Only derived extraction files; never touch the original source/export.
    for old_frame in frames_dir.glob("frame_*.jpg"):
        old_frame.unlink()
    pattern = str(frames_dir / "frame_%04d.jpg")
    proc = await asyncio.create_subprocess_exec(
        FFMPEG_BIN, "-nostdin", "-y", "-protocol_whitelist", "file,pipe",
        "-ss", str(start_seconds), "-i", str(video_path), "-t", str(duration_seconds), "-vf", f"fps={fps}",
        "-frames:v", str(MAX_FRAMES), pattern,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
    )
    try:
        _, stderr = await asyncio.wait_for(proc.communicate(), 180)
    except BaseException:
        if proc.returncode is None:
            proc.kill()
        await proc.wait()
        raise
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {stderr.decode(errors='ignore')[-500:]}")
    return sorted(frames_dir.glob("frame_*.jpg"))


async def run(video_path: Path, work_dir: Path, on_progress: ProgressCB,
              start_seconds: float = 0, duration_seconds: float = 20) -> dict:
    frames_dir = work_dir / "frames"
    await on_progress(0.02, "Extracting frames (ffmpeg)")
    frames = await extract_frames(video_path, frames_dir, start_seconds=start_seconds, duration_seconds=duration_seconds)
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
    matting_degraded_message: str | None = None
    try:
        for i, frame_path in enumerate(frames):
            if matting_disabled:
                mask = np.ones(_frame_hw(frame_path), dtype=np.float32)
            else:
                try:
                    # step_guarded, not step: it adds real recovery from RVM
                    # recurrent-state collapse, which on a real clip where the
                    # subject leaves and re-enters the frame otherwise leaves
                    # RVM permanently unable to re-acquire them. See
                    # RVMMatting.step_guarded for the measured evidence.
                    mask = (
                        matter.step_guarded(frame_path)
                        if matter is not None
                        else matting.estimate_mask(frame_path)
                    )
                except Exception as exc:  # noqa: BLE001 -- last-resort degrade, never crash the session over matting
                    matting_degraded_message = (
                        f"Matting quality degraded: real RVM backend failed mid-clip at frame "
                        f"{i + 1}/{total} ({exc!r}); falling back to a full-foreground mask for "
                        f"the rest of this clip"
                    )
                    print(f"[stage_preprocess] {matting_degraded_message}")
                    matting_disabled = True
                    mask = np.ones(_frame_hw(frame_path), dtype=np.float32)
                    # Surface this through the same real on_progress pipe used
                    # for normal progress messages, so it reaches the live
                    # WebSocket UI immediately (not just a server-side print()
                    # nobody using the app would ever see).
                    await on_progress(0.05 + 0.35 * (i / total), matting_degraded_message)
            masks.append(mask)
            poses.append(tracker.step(frame_path, frame_interval_ms=frame_interval_ms))
            if i % 5 == 0:
                await on_progress(0.05 + 0.35 * (i / total), f"Tracking pose/mask — frame {i + 1}/{total}")
            await asyncio.sleep(0)  # yield to event loop between frames
    finally:
        if matter is not None:
            matter.reset()
        tracker.close()

    await on_progress(0.40, f"Preprocess complete — {total} frames")
    return {
        "frame_paths": frames,
        "poses": poses,
        "masks": masks,
        # None when matting ran cleanly all the way through; otherwise the
        # human-readable degradation message so the caller (orchestrator.py)
        # can persist it into the session's meta_json -- visible even after
        # a page reload, not just in the live WS stream above.
        "matting_degraded": matting_degraded_message,
    }
