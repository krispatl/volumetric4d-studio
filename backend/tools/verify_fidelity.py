"""Explicit local verification; never overwrite an existing capture/export."""
import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.jobs import FileLock
from app.paths import SESSIONS_ROOT


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--x", type=float, required=True)
    parser.add_argument("--y", type=float, required=True)
    parser.add_argument("--duration", type=float, default=2)
    parser.add_argument("--start", type=float, default=0)
    parser.add_argument("--preprocess-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--iterations", type=int)
    parser.add_argument("--stop-after-checkpoint", action="store_true")
    args = parser.parse_args()
    if args.output.exists() and not args.resume:
        raise ValueError("Use a fresh verification directory, or explicitly --resume this verification")
    lock = FileLock(SESSIONS_ROOT / ".gpu.lock")
    try:
        from app.media import parse_subject, validate_range
        from app.pipeline.fidelity_preprocess import run_selected
        from app.workers.spacetime_train import config_for_mode, train_native_4d
        validate_range(args.start, args.duration)
        point = parse_subject(json.dumps(dict(x=args.x, y=args.y)))
        def progress(pct, message):
            print(f"{pct:.3f} {message}", flush=True)
            if args.stop_after_checkpoint and (args.output/"export/fidelity_checkpoint.pt").is_file():
                raise RuntimeError("Intentional verification interruption after durable checkpoint")
        pre = run_selected(args.source, args.output, args.start, args.duration, point, True, progress)
        if not args.preprocess_only:
            config = config_for_mode("native4d_fidelity")
            if args.iterations:
                config = replace(config, iterations=args.iterations)
            report = train_native_4d(pre["frame_paths"], pre["masks"], pre["poses"], args.output/"export", pre["fps"], config=config, progress=progress)
            print(json.dumps({k: report[k] for k in ("point_count", "selected_step", "detail_patch_steps", "resumed_from_step", "seconds", "final_validation")}), flush=True)
    finally:
        lock.close()


if __name__ == "__main__":
    main()
