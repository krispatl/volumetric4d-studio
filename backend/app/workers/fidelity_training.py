"""Bounded high-resolution supervision and atomic, safe local checkpoints."""
import hashlib
import io
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch


def capture_coordinate_fits(fits, cameras):
    """Bake nuisance per-frame camera fits into one orthographic capture gauge.

    Monocular body fitting can compensate depth/pose errors with wildly changing
    camera rotations. Interpolating those cameras produces fictitious views.
    Preserve EVERY training landmark/vertex's image projection, but represent
    its motion in one camera-aligned frame BEFORE temporal fitting/interpolation.
    This is a fixed-capture prior, not recovered metric depth or camera tracking.
    Only training observations may be supplied here.
    """
    from dataclasses import replace
    from app.workers.smplx_photometric import OrthographicCamera
    if not fits or len(fits) != len(cameras):
        raise ValueError("Aligned training fits and cameras are required")
    scale = float(np.median([c.intrinsics[0, 0] for c in cameras]))
    center = np.median([c.intrinsics[:2, 2] for c in cameras], axis=0)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid capture camera scale")
    rotation = np.diag([1., -1., -1.]).astype(np.float32)
    intrinsics = np.array([[scale, 0, center[0]], [0, scale, center[1]], [0, 0, 1]], np.float32)
    result = []
    for fitted, camera in zip(fits, cameras, strict=True):
        ratio = camera.intrinsics[0, 0] / scale
        offset = np.r_[(camera.intrinsics[:2, 2]-center)/scale, 0.]
        # Keep inferred depth relative to the pelvis; orthography cannot recover
        # absolute depth. Original x/y view translations must also be preserved.
        origin_z = (fitted.joints[0] @ camera.viewmat[2, :3])*ratio
        def transform(points):
            xyz = (points @ camera.viewmat[:3, :3].T)*ratio
            xyz[:, :2] += camera.viewmat[:2, 3]*ratio
            xyz[:, 2] -= origin_z
            return ((xyz+offset) @ rotation).astype(np.float32)
        result.append(replace(fitted, vertices=transform(fitted.vertices), joints=transform(fitted.joints)))
    view = np.eye(4, dtype=np.float32); view[:3, :3] = rotation
    # One common positive depth translation; no time-varying camera values.
    view[2, 3] = 1 - min(float((f.vertices @ rotation[2]).min()) for f in result)
    common = OrthographicCamera(view, intrinsics, 0.)
    return result, [common for _ in result]


def foreground_spill_loss(predicted_alpha, target_alpha):
    """Penalize halos per subject pixel, not per mostly-empty background pixel.

    A 2px tolerance respects soft hair/motion-blur edges. Bounding the denominator
    avoids enormous gradients from an empty detail patch.
    """
    matte = target_alpha.permute(0, 3, 1, 2)
    envelope = torch.nn.functional.max_pool2d(matte, 5, stride=1, padding=2).permute(0, 2, 3, 1)
    denominator = target_alpha.sum().clamp_min(target_alpha.numel()*.05)
    return (predicted_alpha*(1-envelope)).sum()/denominator


def fidelity_scale_loss(scene, priors):
    # A soft cost starts before the hard bound. Descendants inherit smaller
    # priors through the existing topology/optimizer remap.
    excess = (scene.log_scales-priors['log_scales']-np.log(1.25)).clamp_min(0)
    return (excess.square()*scene.opacity_logits.sigmoid().detach()[:, None]).mean()


def validation_preview_indices(measurements, limit=6):
    """Always expose the worst moment, not just the first easy timestamps."""
    if not measurements:
        return []
    worst = sorted(measurements, key=lambda row: (row['alpha_iou'], -row['alpha_spill_per_foreground_pixel']))
    chosen = [row['frame'] for row in worst[:max(1, limit//2)]]
    for row in measurements:
        if row['frame'] not in chosen:
            chosen.append(row['frame'])
        if len(chosen) >= limit:
            break
    return chosen[:limit]


def stage_size(step, config):
    if not config.fidelity:
        return config.render_size
    fraction = step / config.iterations
    return min(config.render_size, 768 if fraction < .2 else 1536 if fraction < .45 else 2048)


def crop_target(target, rng, size, focus_points=None):
    rgb, alpha, k, w, h = target
    pw, ph = min(w, size), min(h, size)
    # Edge-biased but not edge-only: smooth foreground retains 25% base weight.
    small = cv2.resize(rgb, (min(192, w), min(192, h)))
    matte = cv2.resize(alpha, (small.shape[1], small.shape[0]))
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    edges = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0)) + np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1))
    weights = (matte * (.25 + edges / max(float(edges.max()), 1e-6)) + .01).ravel()
    probabilities = weights.astype(np.float64)
    probabilities /= probabilities.sum()
    point = rng.choice(len(weights), p=probabilities)
    cy, cx = divmod(point, small.shape[1])
    px, py = (cx+.5)*w/small.shape[1], (cy+.5)*h/small.shape[0]
    if focus_points is not None and len(focus_points) and rng.random() < .55:
        px, py = focus_points[int(rng.integers(len(focus_points)))]
        px += rng.uniform(-.15,.15)*pw; py += rng.uniform(-.15,.15)*ph
    x = int(np.clip(round(px - pw/2), 0, w-pw))
    y = int(np.clip(round(py - ph/2), 0, h-ph))
    intrinsics = k.copy()
    intrinsics[0, 2] -= x; intrinsics[1, 2] -= y
    return rgb[y:y+ph, x:x+pw].copy(), alpha[y:y+ph, x:x+pw].copy(), intrinsics, pw, ph


def detail_focus_points(pose, source_size, crop_origin, crop_scale):
    """Observed face, wrist/cuff, knee and ankle centers, in target pixels."""
    landmarks=np.asarray(pose.get('landmarks_image',[]),np.float32)
    if landmarks.ndim!=2 or landmarks.shape[0]<33 or landmarks.shape[1]<4:return []
    ids=np.asarray([0,2,5,15,16,17,18,19,20,25,26,27,28,31,32])
    points=landmarks[ids];points=points[np.isfinite(points).all(1)&(points[:,3]>.6)]
    return (points[:,:2]*np.asarray(source_size)-np.asarray(crop_origin))*np.asarray(crop_scale)


def fingerprint(paths, config, fps):
    from dataclasses import asdict
    files = [(str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns) for p in paths]
    receipt = paths[0].parent / "observations.json"
    identity = hashlib.sha256(receipt.read_bytes()).hexdigest() if receipt.is_file() else None
    settings=asdict(config)
    # Adding opt-in research fields must not invalidate old body checkpoints.
    if settings.get('initialization_provider','body')=='body':
        for key in ('initialization_provider','sharp_cache','source_video','source_start'):settings.pop(key,None)
    if settings.get('camera_model')=='ortho':settings.pop('camera_model')
    if settings.get('fidelity_revision',0)<5:
        for key in ('geometry_provider','geometry_cache','detail_focus','detail_gradient_weight'):settings.pop(key,None)
    return hashlib.sha256(json.dumps([settings, fps, files, identity], sort_keys=True).encode()).hexdigest()


def cpu_tree(value):
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, np.ndarray):
        return torch.from_numpy(value.copy())
    if isinstance(value, dict):
        return {k: cpu_tree(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(cpu_tree(v) for v in value)
    return value


def write_checkpoint(path: Path, data):
    _write_snapshot(path,cpu_tree(data))


def _write_snapshot(path: Path, data):
    from app.pipeline.fidelity_preprocess import require_space
    path.parent.mkdir(parents=True, exist_ok=True)
    require_space(path.parent, 256*1024**2)
    temporary = path.with_suffix(".tmp")
    # Serialize locally in memory, then issue one buffered sequential write.
    # Thousands of ZIP-record writes were extremely slow on removable exFAT.
    payload=io.BytesIO();torch.save(data,payload)
    require_space(path.parent,payload.getbuffer().nbytes)
    with temporary.open("wb") as stream:
        stream.write(payload.getbuffer())
        stream.flush(); os.fsync(stream.fileno())
    temporary.replace(path)


_checkpoint_executor=ThreadPoolExecutor(max_workers=1,thread_name_prefix='fidelity-checkpoint')
_checkpoint_writes={}


def submit_checkpoint(path,data,force=False):
    """One frozen CPU snapshot at a time. Never queue unbounded model copies.

    If storage lags, keep training and retain the last durable checkpoint.
    A forced final write waits for the pending snapshot; callers flush on exit.
    """
    path=Path(path)
    prior=_checkpoint_writes.get(path)
    if prior is not None:
        if not prior.done() and not force:return False
        prior.result()  # Surface I/O failure; never claim a failed write saved.
    snapshot=cpu_tree(data)  # Freeze on the training thread before weights move.
    _checkpoint_writes[path]=_checkpoint_executor.submit(_write_snapshot,path,snapshot)
    return True


def flush_checkpoint(path):
    pending=_checkpoint_writes.pop(Path(path),None)
    if pending is not None:pending.result()


def read_checkpoint(path: Path, identity):
    if not path.is_file():
        return None
    # Only local application-created checkpoints. Never unpickle arbitrary code.
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data.get("version") != 1 or data.get("identity") != identity:
        raise ValueError("Fidelity checkpoint does not match these inputs/settings. Create a new capture; the previous run is retained.")
    return data
