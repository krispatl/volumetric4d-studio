"""Streaming, lossless, selected-person observations for Fidelity.

One decoded frame on the GPU at a time. Derived foreground PNGs and 16-bit
alpha PNGs live on disk; the original uploaded video is never modified.
"""
import hashlib
import json
import math
import shutil
import io
import tempfile
from concurrent.futures import ThreadPoolExecutor
from collections import deque
from collections.abc import Sequence
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
from PIL import Image

from app.workers.matting import RVMMatting
from app.workers.subject_tracking import SubjectTracker, isolate_alpha

VERSION = 2


def save_sequential(image,path,**options):
    """One sequential write on removable media, not thousands of PNG chunks."""
    buffer=io.BytesIO()
    image.save(buffer,format='JPEG' if path.suffix.lower() in ('.jpg','.jpeg') else 'PNG',**options)
    # Replaying recurrent matting after interruption can reproduce an existing
    # frame exactly. Compare bytes, never trust only a filename or file length.
    if path.is_file() and path.read_bytes()==buffer.getvalue():return
    path.write_bytes(buffer.getbuffer())


class DiskMasks(Sequence):
    def __init__(self, paths):
        self.paths = [Path(p) for p in paths]

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        with Image.open(self.paths[index]) as image:
            return np.asarray(image, dtype=np.float32) / 65535.


def input_identity(video, start, duration, point, fidelity):
    stat = video.stat()
    data = dict(version=VERSION if fidelity else 1, source=str(video.resolve()), bytes=stat.st_size,
                mtime_ns=stat.st_mtime_ns, start=start, duration=duration, point=point, fidelity=fidelity)
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def require_space(path, extra=0):
    if shutil.disk_usage(path).free < 2 * 1024**3 + extra:
        raise RuntimeError("Not enough working space for lossless Fidelity frames. Free more disk space or choose a shorter range, then retry. Original video is safe.")


def run_selected(video: Path, work: Path, start: float, duration: float, point, fidelity, progress, *, target_fps=None):
    folder = work / "selected"
    folder.mkdir(parents=True, exist_ok=True)
    identity = input_identity(video, start, duration, point, fidelity)
    if target_fps is not None:
        if not math.isfinite(target_fps) or not 1 <= target_fps <= 30:
            raise ValueError('Invalid shared multi-camera observation rate')
        identity = hashlib.sha256(f'{identity}:shared-fps:{target_fps:.12g}'.encode()).hexdigest()
    receipt = folder / "observations.json"
    if receipt.is_file():
        data = json.loads(receipt.read_text(encoding="utf-8"))
        if data.get("identity") == identity and all((folder / n).is_file() and (folder / n).stat().st_size == size
                                                  for n, size in data["files"].items()):
            progress(.39, "Reusing verified selected-person observations")
            return unpack(folder, data)
    probe = imageio_ffmpeg.read_frames(str(video), input_params=["-protocol_whitelist", "file,pipe"])
    try:
        metadata = next(probe)
    finally:
        probe.close()
    source_fps = float(metadata.get("fps") or 30)
    if not math.isfinite(source_fps) or source_fps <= 0:
        raise ValueError("Cannot determine the source video frame rate")
    fps = min(30., source_fps) if fidelity else min(12., source_fps)
    if target_fps is not None:
        if target_fps > source_fps+.05:raise ValueError('Shared frame rate cannot exceed a camera source rate')
        fps = target_fps
    w, h = metadata["size"]
    if max(w, h) > 4096:
        raise ValueError("Fidelity currently supports up to 4096×4096 decoded source pixels. Export a 4K source first.")
    expected = min(600, math.ceil(duration * fps))
    require_space(folder, w*h*12)
    # Preserve the known CUDA-before-MediaPipe initialization ordering.
    matter = RVMMatting(downsample_ratio=None)
    tracker = None
    reader = None
    frames, masks, poses, diagnostics = [], [], [], []
    # Only the current raw frame is scratch on the fast system drive. All heavy
    # observations/checkpoints remain in the chosen work volume.
    scratch=tempfile.TemporaryDirectory(prefix='v4d-current-frame-')
    raw_path=Path(scratch.name)/'frame.png'
    writer=ThreadPoolExecutor(max_workers=8,thread_name_prefix='fidelity-image-write')
    writes=deque()
    def save_observation(image,path):
        # Bound memory to at most 16 decoded images while overlapping expensive
        # removable-drive file closes. Surface every write error before receipt.
        writes.append(writer.submit(save_sequential,image,path,compress_level=2))
        if len(writes)>=16:writes.popleft().result()
    try:
        tracker = SubjectTracker(point)
        reader = imageio_ffmpeg.read_frames(str(video), pix_fmt="rgb24",
            input_params=["-protocol_whitelist", "file,pipe", "-ss", str(start)],
            output_params=["-t", str(duration), "-vf", f"fps={fps}", "-frames:v", str(expected)])
        decoded = next(reader)
        w, h = decoded["size"]
        for i, raw in enumerate(reader):
            if i >= expected:
                break
            # Reserve enough for the next block, including pending writes.
            # Some removable volumes make a free-space query itself expensive.
            if i%30==0:require_space(folder,w*h*8*46)
            rgb = np.frombuffer(raw, np.uint8).reshape(h, w, 3)
            path = folder / f"frame_{i:04d}.png"
            mask_path = folder / f"alpha_{i:04d}.png"
            Image.fromarray(rgb).save(raw_path, compress_level=2)
            observation, instance, others = tracker.step(raw_path, round(i*1000/fps))
            # No whole-foreground fallback. An exception prevents training.
            alpha = matter.step(raw_path)
            clean = isolate_alpha(alpha, instance, others) if observation["detected"] else np.zeros_like(alpha)
            fg = np.clip(matter.foreground, 0, 1)
            if fg.shape != rgb.shape or not np.isfinite(fg).all():
                raise ValueError("Foreground color recovery returned invalid pixels; no training was started.")
            recovery={}
            if fidelity and observation['detected']:
                from app.workers.matte_recovery import recover_opaque_core
                clean,fg,recovery=recover_opaque_core(clean,fg,rgb/255.,instance,others)
            # Audit images show original / raw RVM / selected matte on white.
            if i in {0, expected//2, expected-1}:
                tiles = np.concatenate([rgb/255., rgb/255.*alpha[..., None]+1-alpha[..., None],
                                        fg*clean[..., None]+1-clean[..., None]], axis=1)
                preview = Image.fromarray(np.rint(np.clip(tiles, 0, 1)*255).astype(np.uint8))
                preview.thumbnail((1920, 1080))
                save_sequential(preview,folder / f"preview_{i:04d}.jpg",quality=94)
            core = clean > .5
            yy, xx = np.nonzero(core)
            box = [int(xx.min()), int(yy.min()), int(xx.max()+1), int(yy.max()+1)] if len(xx) else [0, 0, 0, 0]
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            edge = cv2.Laplacian(gray, cv2.CV_32F)
            diagnostics.append(dict(frame=i, timestamp_seconds=i/fps,
                source_timestamp_seconds=start+i/fps, people=observation["num_poses_detected"],
                subject_box=box, subject_pixels=int(core.sum()),
                sharpness_variance=float(edge[core].var()) if core.any() else None,
                skipped_reason=observation.get("skipped_reason"),
                rejected_alpha_mass=float((alpha-clean).clip(0).sum()),
                association_cost=observation["association_cost"],matte_core_recovery=recovery))
            # RVM's decontaminated foreground, not black-premultiplied RGB.
            save_observation(Image.fromarray(np.rint(fg*255).astype(np.uint8)),path)
            save_observation(Image.fromarray(np.rint(clean*65535).astype(np.uint16)),mask_path)
            frames.append(path.name); masks.append(mask_path.name); poses.append(observation)
            if i == 0:
                for future in writes:future.result()
                estimate = (path.stat().st_size + mask_path.stat().st_size) * max(0, expected-1)
                require_space(folder, estimate)
            if i % 5 == 0:
                progress(.02+.36*(i+1)/expected, f"Selected performer: clean matte {i+1}/{expected} · {w}×{h} · {fps:g} fps")
        for future in writes:future.result()
    finally:
        writer.shutdown(wait=True,cancel_futures=True)
        if reader is not None:
            reader.close()
        if tracker is not None:
            tracker.close()
        matter.reset()
        scratch.cleanup()
    if len(frames) < 6:
        raise ValueError("Choose a range with at least six visible frames of the selected person")
    skipped = sum(not p["detected"] for p in poses)
    if skipped > max(2, len(frames)*.1):
        raise ValueError("Too many uncertain subject observations. Choose a clearer or shorter range; no training was started.")
    report = dict(version=VERSION, identity=identity, frames=frames, masks=masks, poses=poses, fps=fps,
        source_size=[w, h], source_fps=source_fps, subject_point=point,
        rvm_downsample_ratio=matter.actual_ratio, foreground_color_recovery=True,
        skipped_observations=skipped,
        timing="CFR observations resampled from original video; not optical-flow-generated frames",
        matte_core_recovery_version=1 if fidelity else 0,
        diagnostics=diagnostics, files={n: (folder/n).stat().st_size for n in frames+masks})
    temp = receipt.with_suffix(".tmp")
    temp.write_text(json.dumps(report), encoding="utf-8"); temp.replace(receipt)
    public = {k: v for k, v in report.items() if k not in {"poses", "files", "frames", "masks"}}
    public["previews"] = [int(p.stem.split("_")[1]) for p in sorted(folder.glob("preview_*.jpg"))]
    (folder/"report.json").write_text(json.dumps(public), encoding="utf-8")
    progress(.4, "Selected-person masks and lossless foreground targets ready")
    return unpack(folder, report)


def unpack(folder, data):
    return dict(frame_paths=[folder/n for n in data["frames"]], masks=DiskMasks([folder/n for n in data["masks"]]),
                poses=data["poses"], fps=data["fps"], matting_degraded=None)
