"""Build an SMPL-X Gaussian quality export from extracted video frames.

It fits the official SMPL-X body model to the existing MediaPipe observations,
optionally optimizes mesh-attached Gaussian appearance through native gsplat,
and writes the same v3 binary format as the application.

Run from ``backend`` (or from any directory with absolute paths)::

    .venv\\Scripts\\python.exe tools\\build_smplx_preview.py \
        sessions\\<id>\\frames --output quality_preview --max-frames 3
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

import numpy as np

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.pipeline import stage_export  # noqa: E402
from app.workers import matting, pose_smplx  # noqa: E402
from app.workers.smplx_quality import (  # noqa: E402
    SmplxPoseFitter,
    fitted_frame_splats,
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "frames",
        type=Path,
        help="Directory containing ordered frame_*.jpg files, or one image",
    )
    parser.add_argument("--output", type=Path, required=True, help="Output directory")
    parser.add_argument("--max-frames", type=int, default=3)
    parser.add_argument(
        "--stride",
        type=int,
        default=1,
        help="Take every Nth input frame before applying --max-frames",
    )
    parser.add_argument("--fps", type=int, default=12)
    parser.add_argument("--first-iterations", type=int, default=120)
    parser.add_argument("--tracking-iterations", type=int, default=35)
    parser.add_argument(
        "--photometric-iterations",
        type=int,
        default=0,
        help="Run shared differentiable gsplat appearance fitting when greater than zero",
    )
    parser.add_argument("--render-max-size", type=int, default=384)
    parser.add_argument(
        "--no-face-densification",
        action="store_true",
        help="Keep only the 10,475 SMPL-X vertices instead of adding triangle-center Gaussians",
    )
    parser.add_argument("--device", choices=("cuda", "cpu"), default=None)
    return parser.parse_args()


def _frame_paths(source: Path, stride: int, max_frames: int) -> list[Path]:
    if stride < 1:
        raise ValueError("--stride must be at least 1")
    if max_frames < 1:
        raise ValueError("--max-frames must be at least 1")
    if source.is_file():
        frames = [source]
    elif source.is_dir():
        frames = sorted(
            path
            for path in source.iterdir()
            if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
        )
    else:
        raise FileNotFoundError(f"frame source does not exist: {source}")
    selected = frames[::stride][:max_frames]
    if not selected:
        raise RuntimeError(f"no image frames found under {source}")
    return selected


async def _export(frames, output: Path, fps: int) -> Path:
    async def progress(_fraction: float, message: str) -> None:
        print(message, flush=True)

    return await stage_export.run(frames, output, fps, progress)


def main() -> int:
    args = _parse_args()
    frame_paths = _frame_paths(args.frames.resolve(), args.stride, args.max_frames)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)

    # Torch/CUDA must be initialized before MediaPipe on this Windows host;
    # both the application worker and its regression notes document the
    # native-library initialization conflict this order avoids.
    started = time.perf_counter()
    fitter = SmplxPoseFitter(device=args.device)
    model_ready = time.perf_counter()

    try:
        matter = matting.RVMMatting()
    except RuntimeError:
        matter = None
    tracker = pose_smplx.PoseTracker()
    preprocessing_started = time.perf_counter()
    masks: list[np.ndarray] = []
    poses: list[dict] = []
    frame_interval_ms = int(round(1000 / args.fps))
    try:
        for index, path in enumerate(frame_paths):
            mask = matter.step(path) if matter is not None else matting.estimate_mask(path)
            pose = tracker.step(path, frame_interval_ms=frame_interval_ms)
            masks.append(mask)
            poses.append(pose)
            print(
                f"preprocess {index + 1}/{len(frame_paths)}: "
                f"detected={bool(pose['detected'])} mean_alpha={float(mask.mean()):.4f}",
                flush=True,
            )
    finally:
        if matter is not None:
            matter.reset()
        tracker.close()
    preprocessing_done = time.perf_counter()

    fitted = fitter.fit_sequence(
        poses,
        first_iterations=args.first_iterations,
        tracking_iterations=args.tracking_iterations,
    )
    fitting_done = time.perf_counter()
    photometric_metrics = None
    if args.photometric_iterations > 0:
        from app.workers.smplx_photometric import optimize_sequence_appearance

        optimized = optimize_sequence_appearance(
            frame_paths,
            masks,
            poses,
            fitted,
            fitter.model,
            iterations=args.photometric_iterations,
            render_max_size=args.render_max_size,
            densify_face_centers=not args.no_face_densification,
        )
        splats = optimized.frames
        photometric_metrics = optimized.metrics
    else:
        splats = [
            fitted_frame_splats(path, pose, result, fitter.model, mask=mask)
            for path, pose, result, mask in zip(frame_paths, poses, fitted, masks, strict=True)
        ]
    splats_done = time.perf_counter()
    binary_path = asyncio.run(_export(splats, output, args.fps))
    finished = time.perf_counter()

    import torch

    report = {
        "mode": (
            "smplx_photometric_gaussian_preview"
            if photometric_metrics is not None
            else "smplx_mesh_splat_preview"
        ),
        "warning": (
            "Differentiable canonical appearance fit; monocular observations still do "
            "not reveal surfaces that never become visible."
            if photometric_metrics is not None
            else "Geometry validation bridge only; source-color projection does not infer "
            "hidden texture and is not the differentiable photometric optimizer."
        ),
        "source": str(args.frames.resolve()),
        "frame_paths": [str(path) for path in frame_paths],
        "frame_count": len(splats),
        "point_count": int(splats[0].positions.shape[0]),
        "fps": args.fps,
        "detected": [bool(pose["detected"]) for pose in poses],
        "data_loss": [result.data_loss for result in fitted],
        "total_loss": [result.total_loss for result in fitted],
        "body_scale": [result.scale for result in fitted],
        "mean_opacity": [float(frame.opacities.mean()) for frame in splats],
        "active_fraction": [float(np.mean(frame.opacities > 0.01)) for frame in splats],
        "timing_seconds": {
            "model_load": model_ready - started,
            "preprocess": preprocessing_done - preprocessing_started,
            "fit": fitting_done - preprocessing_done,
            "appearance_and_projection": splats_done - fitting_done,
            "export": finished - splats_done,
            "total": finished - started,
        },
        "cuda_peak_allocated_mb": (
            float(torch.cuda.max_memory_allocated() / (1024**2))
            if torch.cuda.is_available() and fitter.device == "cuda"
            else None
        ),
        "frames_bin_bytes": binary_path.stat().st_size,
        "photometric": photometric_metrics,
    }
    report_path = output / "quality_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    print(f"wrote {binary_path}", flush=True)
    print(f"wrote {report_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
