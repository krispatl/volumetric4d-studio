"""Paired refinement ablation; reuses one set of observed masks and poses."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frames", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=1800)
    parser.add_argument("--samples", type=int, default=3000)
    parser.add_argument("--max-points", type=int, default=48000)
    parser.add_argument("--render-size", type=int, default=768)
    parser.add_argument("--variants", nargs="+", choices=["baseline", "adaptive", "boundary", "temporal"], default=["baseline", "adaptive", "boundary"])
    args = parser.parse_args()
    import torch
    torch.cuda.init()
    from app.workers.matting import RVMMatting
    from app.workers.pose_smplx import PoseTracker
    from app.workers.spacetime_train import TrainConfig, train_native_4d
    paths = sorted(args.frames.glob("frame_*.jpg"))[:24]
    if len(paths) < 6:
        raise ValueError("At least six frames are required")
    if any((args.output / mode).exists() for mode in args.variants):
        raise FileExistsError("Use a fresh output directory; previous experiments are preserved")
    masks, poses = [], []
    matter = RVMMatting(); tracker = PoseTracker()
    try:
        for path in paths:
            masks.append(matter.step_guarded(path)); poses.append(tracker.step(path, frame_interval_ms=83))
    finally:
        matter.reset(); tracker.close()
    config = TrainConfig(iterations=args.iterations, samples_per_segment=args.samples,
        max_points=args.max_points, render_size=args.render_size,
        refine_start=300, refine_every=300)
    results = {}
    for name in args.variants:
        variant = replace(config, adaptive=name!="baseline", boundary_weight=.15 if name=="boundary" else 0., temporal_split=name=="temporal")
        report = train_native_4d(paths, masks, poses, args.output/name, 12, variant,
            progress=lambda p, message: print(f"{name} {p:.0%}: {message}", flush=True))
        results[name] = {key: report[key] for key in ["point_count", "selected_step", "seconds", "final_validation", "refinement_events"]}
        print(json.dumps({name: results[name]}, indent=2), flush=True)
    (args.output/"comparison.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
