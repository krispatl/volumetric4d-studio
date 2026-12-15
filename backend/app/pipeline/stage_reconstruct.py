"""Stage 2: reconstruct either a fast preview or an SMPL-X quality avatar."""
from __future__ import annotations

import asyncio
import logging
import os
from pathlib import Path
from typing import Awaitable, Callable, Literal

import numpy as np

from app.workers import gaussian_avatar
from app.pipeline.multiview_synthesizer import get_synthesizer

_LOGGER = logging.getLogger(__name__)

ProgressCB = Callable[[float, str], Awaitable[None]]
ReconstructionMode = Literal["fast", "quality"]
# Native CUDA extension compilation and quality fitting are deliberately
# serialized. Concurrent uploads must not race the one-time JIT build or
# oversubscribe this workstation's single 8 GB GPU.
QUALITY_GPU_SEMAPHORE = asyncio.Semaphore(1)


def _positive_env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from exc
    if value < 1:
        raise ValueError(f"{name} must be at least 1, got {value}")
    return value


def _quality_fit(
    frame_paths: list[Path],
    poses: list[dict],
    masks: list[np.ndarray] | None,
) -> list[gaussian_avatar.FrameSplats]:
    """Run the CUDA quality worker in a background thread.

    Imports are deliberately lazy so a machine without the licensed SMPL-X
    asset or native gsplat build can continue to use ``mode="fast"``.
    """
    if masks is None:
        raise ValueError("SMPL-X quality reconstruction requires foreground mattes")
    if not frame_paths or not (len(frame_paths) == len(poses) == len(masks)):
        raise ValueError("quality inputs must be nonempty and have equal lengths")

    detected_indices = [i for i, pose in enumerate(poses) if bool(pose.get("detected"))]
    if not detected_indices:
        raise ValueError("SMPL-X quality reconstruction found no person in the clip")
    # MediaPipe supplies a neutral placeholder before its first detection.
    # Backfill those leading observations from the first actual detection;
    # later dropouts are held consistently by SmplxPoseFitter.fit_sequence().
    first_detected = detected_indices[0]
    quality_poses = list(poses)
    for index in range(first_detected):
        quality_poses[index] = quality_poses[first_detected]

    from app.workers.smplx_photometric import optimize_sequence_appearance
    from app.workers.smplx_quality import SmplxPoseFitter

    fitter = SmplxPoseFitter(device="cuda")
    fitted = fitter.fit_sequence(
        quality_poses,
        first_iterations=_positive_env_int("V4D_SMPLX_FIRST_ITERATIONS", 120),
        tracking_iterations=_positive_env_int("V4D_SMPLX_TRACKING_ITERATIONS", 35),
    )
    requested_iterations = os.environ.get("V4D_PHOTOMETRIC_ITERATIONS")
    photometric_iterations = (
        _positive_env_int("V4D_PHOTOMETRIC_ITERATIONS", 120)
        if requested_iterations is not None
        # Thirty visits per observed frame was the first local setting at
        # which the 31k mesh-densified model consistently beat the 10k seed
        # model, while remaining far inside this GPU's memory budget.
        else max(360, len(frame_paths) * 30)
    )
    optimized = optimize_sequence_appearance(
        frame_paths,
        masks,
        quality_poses,
        fitted,
        fitter.model,
        iterations=photometric_iterations,
        # 512 rather than the previous 384. This became the right budget once
        # optimize_sequence_appearance started cropping each supervision target
        # to the real subject: before the crop this sized the WHOLE 1280x720
        # frame, so the body -- only ~4-6% of a real casual clip's pixels --
        # landed at ~46-80 px wide, and a 512x512 UV texture atlas was being
        # solved from a few thousand real observed pixels per frame. Measured
        # on the real ee5882ff04f9 clip, crop + 512 puts 7.1-8.0x more real
        # body pixels into the fit (e.g. frame 114: 4,644 -> 34,995) for only
        # ~2.2x the rasterized pixels per step.
        render_max_size=_positive_env_int("V4D_RENDER_MAX_SIZE", 512),
    )
    _LOGGER.info(
        "photometric appearance fit: %s",
        {
            key: value
            for key, value in optimized.metrics.items()
            # Skip the genuinely per-frame arrays; they are long and the
            # summary statistics beside them already carry the signal.
            if key
            not in {
                "initial_frame_losses",
                "final_frame_losses",
                "camera_reprojection_rmse_px",
                "subject_crop_render_sizes",
                "rejected_frame_indices",
            }
        },
    )
    rejected = optimized.metrics.get("rejected_frame_indices") or []
    if rejected:
        _LOGGER.info(
            "subject-presence gate excluded %d of %d frames from appearance fitting: %s",
            len(rejected),
            optimized.metrics.get("input_frame_count"),
            rejected,
        )
    return optimized.frames


async def run(
    video_path: Path,
    frame_paths: list[Path],
    poses: list[dict],
    on_progress: ProgressCB,
    masks: list[np.ndarray] | None = None,
    mode: ReconstructionMode = "fast",
) -> list[gaussian_avatar.FrameSplats]:
    """`masks` (optional): the real per-frame RVM alpha mattes already
    computed by `stage_preprocess.run()` (see its docstring). Threading them
    through here means `gaussian_avatar.fit()` doesn't need to run RVM a
    second time over the same clip -- see REAL_INTEGRATION_LOG.md's
    "Avatar Builder" phase, which flagged this exact duplicate-compute for
    the Integration phase to fix. If omitted (e.g. a caller that only has
    frame_paths/poses), `fit()` still works -- it computes its own masks.
    """
    if mode not in {"fast", "quality"}:
        raise ValueError(f"unsupported reconstruction mode {mode!r}")

    await on_progress(0.42, "Checking for multiview synthesis (Stage B)")
    synthesizer = get_synthesizer()
    extra_views = await synthesizer.synthesize(video_path)
    if extra_views.view_video_paths:
        await on_progress(
            0.45,
            f"Found {len(extra_views.view_video_paths)} synthesized views; "
            "current reconstruction workers use the monocular source only",
        )
    else:
        await on_progress(0.45, "Monocular-only reconstruction (no multiview synthesizer configured)")

    if mode == "quality":
        await on_progress(0.50, "Waiting for the SMPL-X quality GPU worker")
        async with QUALITY_GPU_SEMAPHORE:
            await on_progress(0.52, "Fitting SMPL-X motion and optimized Gaussian appearance")
            # Keep FastAPI's event loop responsive while PyTorch/gsplat carry
            # out the long synchronous optimization on the CUDA worker.
            frames = await asyncio.to_thread(_quality_fit, frame_paths, poses, masks)
    else:
        await on_progress(0.55, "Building fast 2.5D Gaussian preview")
        await asyncio.sleep(0)
        frames = gaussian_avatar.fit(frame_paths, poses, masks=masks)
    await on_progress(0.80, f"Reconstruction complete — {len(frames)} animated frames")
    return frames
