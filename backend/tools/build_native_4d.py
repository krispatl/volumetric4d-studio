"""Train native 4DGS from an extracted frame folder using the local GPU."""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frames", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-frames", type=int, default=24)
    parser.add_argument("--fps", type=float, default=12)
    parser.add_argument("--iterations", type=int, default=3000)
    parser.add_argument("--max-points", type=int, default=64000)
    parser.add_argument("--samples", type=int, default=6000)
    parser.add_argument("--render-size", type=int, default=768)
    args = parser.parse_args()
    import torch
    torch.cuda.init()
    from app.workers import matting, pose_smplx
    from app.workers.spacetime_train import TrainConfig, train_native_4d
    paths = sorted(args.frames.glob("frame_*.jpg"))[:args.max_frames]
    if len(paths) < 6:
        raise ValueError("Choose a folder containing at least six frame_*.jpg images")
    matter = matting.RVMMatting()
    tracker = pose_smplx.PoseTracker()
    masks, poses = [], []
    try:
        for i, path in enumerate(paths):
            masks.append(matter.step_guarded(path))
            poses.append(tracker.step(path, frame_interval_ms=round(1000/args.fps)))
            print(f"Observation {i+1}/{len(paths)}", flush=True)
    finally:
        matter.reset(); tracker.close()
    del matter, tracker
    torch.cuda.empty_cache()
    report = train_native_4d(paths, masks, poses, args.output, args.fps,
        TrainConfig(iterations=args.iterations, max_points=args.max_points,
                    samples_per_segment=args.samples, render_size=args.render_size),
        progress=lambda fraction, message: print(f"{fraction:.0%}: {message}", flush=True))
    print(json.dumps({k: v for k, v in report.items() if k not in {
        "initial_train", "final_train", "initial_validation", "final_validation"}}, indent=2))
    for name in ("initial_train", "final_train", "initial_validation", "final_validation"):
        print(name, {k: v for k, v in (report[name] or {}).items() if k != "frames"})


if __name__ == "__main__":
    main()
