"""Human monocular native 4DGS training on a bounded local GPU budget.

SMPL-X supplies initialization only. All Gaussian geometry/motion parameters
receive image gradients. Forward/backward-checked image tracks constrain motion.
Validation frames are excluded from pose fitting, seed colors, and optical flow;
their cameras are interpolated from training cameras. Thus held-out image scores
are useful diagnostics, but are not independent ground-truth camera/3D metrics.
"""
from __future__ import annotations

import json
import time
from functools import lru_cache
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import torch
from PIL import Image
from scipy.spatial.transform import Rotation, Slerp

from app.workers.smplx_quality import SmplxPoseFitter, _vertex_normals_and_spacing
from app.workers.smplx_photometric import _load_target, _dssim, fit_orthographic_camera, OrthographicCamera
from app.workers.spacetime_model import SpacetimeModel, save_model, MAX_POINTS
from app.workers.spacetime_refine import AdaptiveRefiner, image_diagnostics, lineage_color_loss


@dataclass(frozen=True)
class TrainConfig:
    iterations: int = 3000
    max_points: int = 64000
    samples_per_segment: int = 6000
    segment_seconds: float = 0.4
    render_size: int = 768
    validation_every: int = 5
    seed: int = 20260905
    adaptive: bool = False
    refine_every: int = 300
    refine_start: int = 600
    refine_stop_fraction: float = .6
    split_radius_px: float = 6.
    split_absgrad: float = .0008
    boundary_weight: float = 0.
    temporal_split: bool = False
    fidelity: bool = False
    initial_budget_fraction: float = 1.
    detail_size: int = 4096
    patch_size: int = 768
    checkpoint_every: int = 400
    # Incremented when Fidelity geometry/loss semantics change. Old interrupted
    # runs fail identity validation safely; their source/checkpoints stay intact.
    fidelity_revision: int = 0
    capture_coordinates: bool = False
    spill_weight: float = 0.
    scale_growth_limit: float = 0.
    dense_motion_weight: float = 0.
    appearance_degree: int = 1
    geometry_provider: str = "smplx"
    geometry_cache: str = ""
    detail_focus: bool = False
    detail_gradient_weight: float = 0.
    initialization_provider: str = "body"
    sharp_cache: str = ""
    source_video: str = ""
    source_start: float = 0.


def config_for_mode(mode: str) -> TrainConfig:
    if mode == "native4d_fidelity":
        return TrainConfig(iterations=16000, max_points=400000, samples_per_segment=20000,
                           segment_seconds=.1, render_size=2048, adaptive=True, temporal_split=True,
                           refine_start=400, refine_every=400, refine_stop_fraction=.75,
                           fidelity=True, initial_budget_fraction=.5, split_radius_px=4.,
                           fidelity_revision=3, capture_coordinates=True, boundary_weight=.08,
                           spill_weight=.16, scale_growth_limit=2.,
                           dense_motion_weight=1., appearance_degree=0)
    if mode == "native4d_adaptive":
        return TrainConfig(iterations=6000, max_points=240000,
                           samples_per_segment=20000, render_size=2048,
                           adaptive=True, temporal_split=True, refine_start=300)
    if mode == "native4d_ultra":
        return TrainConfig(iterations=6000, max_points=240000,
                           samples_per_segment=20000, render_size=2048)
    if mode == "native4d":
        return TrainConfig()
    raise ValueError(f"Unknown native training mode: {mode}")


def fidelity_candidate_config(points=400000, provider="smplx", geometry_cache="", iterations=16000, initialization_provider="body", sharp_cache="", source_video="", source_start=0.):
    if points not in (400000, 800000, 1200000) or provider not in ("smplx", "sam3d_body"):
        raise ValueError("Unsupported Fidelity candidate")
    if initialization_provider not in ('body','sharp'):raise ValueError('Unsupported initialization provider')
    return replace(config_for_mode("native4d_fidelity"), fidelity_revision=5,
                   max_points=points, geometry_provider=provider, geometry_cache=geometry_cache,
                   detail_focus=True, detail_gradient_weight=.1, iterations=iterations,checkpoint_every=1600,
                   initialization_provider=initialization_provider,sharp_cache=sharp_cache,source_video=source_video,source_start=source_start)


def split_observations(valid: list[int], every: int):
    if every < 2:
        raise ValueError("validation_every must be at least 2")
    held = valid[every-1:-1:every]
    train = [index for index in valid if index not in set(held)]
    return train, held


def _blend_fit(left, right, weight):
    return replace(left, vertices=(1-weight)*left.vertices+weight*right.vertices,
                   joints=(1-weight)*left.joints+weight*right.joints)


def _project(points, camera):
    transformed = points @ camera.viewmat[:3, :3].T + camera.viewmat[:3, 3]
    return transformed[:, :2] * np.diag(camera.intrinsics)[:2] + camera.intrinsics[:2, 2]


def _prepare_observations(paths, masks, poses, fps, config, progress):
    areas = np.array([np.count_nonzero(mask > 0.15) for mask in masks])
    positive = areas[areas > 0]
    if not len(positive):
        raise ValueError("No foreground was found in the clip")
    valid = [i for i, pose in enumerate(poses)
             if pose.get("detected") and areas[i] >= 0.25 * np.median(positive)]
    if len(valid) < 6:
        raise ValueError("Dynamic 4DGS needs at least six frames with a visible tracked person")
    train_ids, held_ids = split_observations(valid, config.validation_every)
    progress(0.02, f"Fitting initialization from {len(train_ids)} frames; withholding {len(held_ids)}")
    if config.geometry_provider == "sam3d_body":
        from app.workers.geometry_provider import prepare_sam_observations
        return prepare_sam_observations(paths, masks, poses, train_ids, held_ids, config, progress)
    fitter = SmplxPoseFitter(device="cuda")
    # Only training observations enter this sequence fit.
    fitted_train = []
    previous = None
    for j, index in enumerate(train_ids):
        previous = fitter.fit(poses[index], iterations=120 if previous is None else 35,
                              initial=previous, optimize_shape=previous is None)
        fitted_train.append(previous)
        if j % 10 == 0:
            progress(0.03 + 0.22*j/len(train_ids), f"Body initialization {j+1}/{len(train_ids)}")
    faces = np.asarray(fitter.model.faces).copy()
    cameras_train = []
    for index, fitted in zip(train_ids, fitted_train, strict=True):
        with Image.open(paths[index]) as image:
            cameras_train.append(fit_orthographic_camera(fitted.joints, poses[index], (image.height, image.width)))
    if config.capture_coordinates:
        from app.workers.fidelity_training import capture_coordinate_fits
        fitted_train, cameras_train = capture_coordinate_fits(fitted_train, cameras_train)
    # Cameras and shapes at excluded times use only neighboring training data.
    fitted_all, cameras_all = [], []
    for index in range(len(paths)):
        upper = min(int(np.searchsorted(train_ids, index)), len(train_ids)-1)
        lower = max(0, upper-1) if train_ids[upper] > index else upper
        weight = (index-train_ids[lower])/max(1, train_ids[upper]-train_ids[lower])
        weight = float(np.clip(weight, 0, 1))
        fitted_all.append(_blend_fit(fitted_train[lower], fitted_train[upper], weight))
        a, b = cameras_train[lower], cameras_train[upper]
        view = a.viewmat.copy()
        if lower != upper:
            view[:3, :3] = Slerp([0, 1], Rotation.from_matrix(np.stack([a.viewmat[:3, :3], b.viewmat[:3, :3]])))(weight).as_matrix()
        view[:3, 3] = (1-weight)*a.viewmat[:3, 3]+weight*b.viewmat[:3, 3]
        cameras_all.append(OrthographicCamera(view, (1-weight)*a.intrinsics+weight*b.intrinsics, 0))
    del fitter
    torch.cuda.empty_cache()
    return faces, fitted_all, cameras_all, train_ids, held_ids


def _initialize(paths, masks, fits, cameras, train_ids, faces, fps, config):
    rng = np.random.default_rng(config.seed)
    duration = (len(paths)-1)/fps
    segments = min(256 if config.fidelity_revision >= 3 else 64 if config.fidelity else 24,
                   max(2, int(np.ceil(duration/config.segment_seconds))+1))
    sample_count = min(config.samples_per_segment, int(config.max_points*config.initial_budget_fraction)//segments)
    if sample_count < 64:
        raise ValueError("max_points is too small for this duration")
    tri = fits[train_ids[0]].vertices[faces]
    area = np.linalg.norm(np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0]), axis=1)
    selected = rng.choice(len(faces), sample_count, p=area/area.sum())
    topology = faces[selected]
    # Uniform barycentric surface samples, stable across time.
    u = np.sqrt(rng.uniform(size=sample_count)); v = rng.uniform(size=sample_count)
    bary = np.stack([1-u, u*(1-v), u*v], axis=1).astype(np.float32)
    positions = np.stack([np.sum(fit.vertices[topology]*bary[..., None], axis=1) for fit in fits])
    times = np.arange(len(paths))/fps
    centers = np.linspace(0, duration, segments)
    spacing_t = centers[1]-centers[0]
    sigma_t = max(1/fps, spacing_t*0.6)
    rows, origins = [], []
    for center in centers:
        near = sorted(train_ids, key=lambda i: abs(times[i]-center))[:max(3, min(9, len(train_ids))) ]
        near.sort()
        weights = np.exp(-0.5*((times[near]-center)/max(spacing_t, 1/fps))**2)
        design = np.stack([np.ones(len(near)), times[near]-center], axis=1)
        coefficients = np.linalg.lstsq(design*weights[:, None], positions[near].reshape(len(near), -1)*weights[:, None], rcond=None)[0]
        mean = coefficients[0].reshape(-1, 3)
        velocity = coefficients[1].reshape(-1, 3)
        nearest = min(near, key=lambda i: abs(times[i]-center))
        verts = fits[nearest].vertices
        normals, _ = _vertex_normals_and_spacing(verts, faces)
        normal = np.sum(normals[topology]*bary[..., None], axis=1)
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-8)
        ref = np.tile([1., 0., 0.], (sample_count, 1)); ref[np.abs(normal[:, 0]) > .9] = [0, 1, 0]
        tangent = np.cross(ref, normal); tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
        rotation = Rotation.from_matrix(np.stack([tangent, np.cross(normal, tangent), normal], axis=2)).as_quat()
        # Surface coverage follows sampled area, not uneven SMPL vertex density.
        radius = np.sqrt(area.sum()*.5/sample_count)*.65
        color_sum = np.zeros((sample_count, 3)); color_weight = np.zeros(sample_count)
        for index in near:
            with Image.open(paths[index]) as im:
                rgb = np.asarray(im.convert("RGB"), dtype=np.float32)/255
            h, w = rgb.shape[:2]; uv = _project(positions[index], cameras[index])
            xy = np.rint(uv).astype(int); inside = (xy[:, 0]>=0)&(xy[:, 0]<w)&(xy[:, 1]>=0)&(xy[:, 1]<h)
            x = xy[:, 0].clip(0, w-1); y = xy[:, 1].clip(0, h-1)
            mask = cv2.resize(masks[index], (w, h))
            world_normal, _ = _vertex_normals_and_spacing(fits[index].vertices, faces)
            sample_normal = np.sum(world_normal[topology]*bary[..., None], axis=1)
            facing = np.maximum(0, -(sample_normal @ cameras[index].viewmat[2, :3]))
            confidence = inside*mask[y, x]*facing
            if config.detail_focus:
                confidence *= mask[y,x]>.9
            color_sum += rgb[y, x]*confidence[:, None]; color_weight += confidence
        colors = color_sum/np.maximum(color_weight[:, None], 1e-5)
        colors[color_weight < 1e-5] = .35
        row = np.zeros((sample_count, 28), dtype=np.float32)
        row[:, :3] = mean; row[:, 3:6] = velocity; row[:, 6:10] = rotation
        row[:, 10:13] = [radius, radius, radius*.2]
        row[:, 13:16] = colors; row[:, 25] = .7; row[:, 26] = center; row[:, 27] = sigma_t
        rows.append(row); origins.append(nearest)
    return np.concatenate(rows), positions, centers, sample_count


def _image_tracks(paths, masks, cameras, train_ids, samples, centers, sample_count, fps):
    tracks = {}
    for a, b in zip(train_ids[:-1], train_ids[1:]):
        gray_a = cv2.imread(str(paths[a]), cv2.IMREAD_GRAYSCALE)
        gray_b = cv2.imread(str(paths[b]), cv2.IMREAD_GRAYSCALE)
        if gray_a.shape != gray_b.shape:
            continue
        points = _project(samples[a], cameras[a]).astype(np.float32)
        h, w = gray_a.shape
        inside = (points[:, 0]>8)&(points[:, 0]<w-8)&(points[:, 1]>8)&(points[:, 1]<h-8)
        ids = np.flatnonzero(inside)[::3]
        if len(ids) < 4:
            continue
        p = points[ids, None, :]
        q, good, _ = cv2.calcOpticalFlowPyrLK(gray_a, gray_b, p, None, winSize=(21, 21), maxLevel=3)
        if q is None:
            continue
        back, good_back, _ = cv2.calcOpticalFlowPyrLK(gray_b, gray_a, q, None, winSize=(21, 21), maxLevel=3)
        if back is None:
            continue
        accepted = good[:, 0].astype(bool)&good_back[:, 0].astype(bool)&(np.linalg.norm(back[:, 0]-p[:, 0], axis=1)<1.5)
        accepted &= np.isfinite(q[:, 0]).all(axis=1)
        for index, xy in [(a, p[:, 0]), (b, q[:, 0])]:
            xx = np.nan_to_num(xy[:, 0]).clip(0, w-1).astype(int)
            yy = np.nan_to_num(xy[:, 1]).clip(0, h-1).astype(int)
            accepted &= cv2.resize(masks[index], (w, h))[yy, xx] > .5
        segment = int(np.argmin(np.abs(centers-a/fps)))
        tracks[a] = (b, ids[accepted]+segment*sample_count,
                     (q[:, 0]-p[:, 0])[accepted], max(w, h))
    return tracks


def train_native_4d(paths: list[Path], masks, poses, output: Path, fps: float = 12,
                    config: TrainConfig | None = None, progress: Callable | None = None) -> dict:
    """Retry R5 OOM with smaller patches, preserving capacity and checkpoint identity."""
    import gc
    config=config or TrainConfig()
    progress=progress or (lambda p,m:None)
    sizes=[config.patch_size]
    if config.fidelity_revision>=5:
        sizes += [s for s in (512,384,256) if s<config.patch_size]
    for patch in sizes:
        try:
            return _train_native_4d(paths,masks,poses,output,fps,config,progress,patch)
        except torch.cuda.OutOfMemoryError:
            if patch==sizes[-1]:raise
            progress(0, f'GPU memory pressure at {patch}px patches; resuming checkpoint with smaller patches, same point budget')
        finally:
            from app.workers.fidelity_training import flush_checkpoint
            flush_checkpoint(Path(output)/'fidelity_checkpoint.pt')
        gc.collect();torch.cuda.empty_cache()


def _train_native_4d(paths, masks, poses, output, fps, config, progress, effective_patch):
    config = config or TrainConfig()
    progress = progress or (lambda value, message: None)
    if len(paths) != len(masks) or len(paths) != len(poses) or len(paths) < 6:
        raise ValueError("4DGS requires aligned paths, masks and poses, at least 6 frames")
    if not np.isfinite(fps) or not 0 < fps <= 240 or config.iterations < 1 or config.segment_seconds <= 0:
        raise ValueError("Invalid native 4DGS training configuration")
    if not 128 <= config.max_points <= MAX_POINTS or config.samples_per_segment < 64 or not 64 <= config.render_size <= 2048:
        raise ValueError("Invalid native 4DGS point budget or render size")
    if config.refine_every < 1 or config.refine_start < 1 or not 0 < config.refine_stop_fraction < 1 or config.boundary_weight < 0:
        raise ValueError("Invalid refinement schedule")
    if not 0 < config.initial_budget_fraction <= 1 or not 64 <= config.patch_size <= 1024 or not 64 <= config.detail_size <= 4096 or config.checkpoint_every < 1:
        raise ValueError("Invalid Fidelity detail/checkpoint configuration")
    if config.fidelity and not config.adaptive:
        raise ValueError("Fidelity requires adaptive refinement for topology-aware recovery")
    if config.spill_weight < 0 or (config.scale_growth_limit and config.scale_growth_limit < 1):
        raise ValueError("Invalid Fidelity anti-ghosting configuration")
    if config.appearance_degree not in (0, 1) or config.dense_motion_weight < 0:
        raise ValueError("Invalid Fidelity motion/appearance configuration")
    if config.geometry_provider not in ("smplx", "sam3d_body"):
        raise ValueError("Unsupported geometry provider")
    sharp=config.initialization_provider=='sharp'
    if config.initialization_provider not in ('body','sharp') or (sharp and not config.fidelity):raise ValueError('Invalid initialization provider')
    camera_model='pinhole' if sharp else 'ortho'
    for mask in masks:
        array = np.asarray(mask)
        if array.ndim != 2 or not array.size or not np.isfinite(array).all() or array.min() < 0 or array.max() > 1:
            raise ValueError("Native 4DGS masks must be finite HxW arrays in [0, 1]")
    if not torch.cuda.is_available():
        raise RuntimeError("Native 4DGS training requires a CUDA GPU")
    from app.workers.gsplat_runtime import get_rasterization
    rasterize = get_rasterization()
    started = time.perf_counter(); torch.manual_seed(config.seed)
    torch.cuda.reset_peak_memory_stats()
    from app.workers.fidelity_training import (stage_size, crop_target, fingerprint,
        read_checkpoint, write_checkpoint, foreground_spill_loss, fidelity_scale_loss,
        validation_preview_indices)
    checkpoint_path = output / "fidelity_checkpoint.pt"
    identity = fingerprint(paths, config, fps) if config.fidelity else None
    checkpoint = read_checkpoint(checkpoint_path, identity) if config.fidelity else None
    if config.fidelity and torch.cuda.mem_get_info()[0] < 1500*1024**2:
        raise RuntimeError("Fidelity needs at least 1.5 GB currently free GPU memory. Close another GPU application, then retry; checkpoint is retained.")
    if checkpoint:
        prepared = checkpoint["prepared"]
        rows, samples, centers = (prepared[k].numpy() for k in ("rows", "samples", "centers"))
        sample_count = prepared["sample_count"]
        train_ids, held_ids = prepared["train_ids"], prepared["held_ids"]
        if sharp:
            from app.workers.sharp_adapter import PerspectiveCamera
            cameras=[PerspectiveCamera(v.numpy(),k.numpy()) for v,k in prepared['cameras']]
        else:cameras = [OrthographicCamera(v.numpy(), k.numpy(), 0) for v, k in prepared["cameras"]]
    else:
        faces, fits, cameras, train_ids, held_ids = _prepare_observations(paths, masks, poses, fps, config, progress)
        if sharp:
            from app.workers.sharp_sequence import initialize
            rows,samples,centers,sample_count,cameras=initialize(paths,masks,poses,fits,cameras,train_ids,fps,config,progress)
        else:rows, samples, centers, sample_count = _initialize(paths, masks, fits, cameras, train_ids, faces, fps, config)
    progress(.27, f"Initialized {len(rows):,} native space-time Gaussians")
    tracks = ({int(k): (v[0], v[1].numpy(), v[2].numpy(), v[3]) for k, v in checkpoint["tracks"].items()} if checkpoint
              else {} if sharp else _image_tracks(paths, masks, cameras, train_ids, samples, centers, sample_count, fps))
    scene = SpacetimeModel(rows, "cuda")
    from app.workers.fidelity_motion import MotionSupervisor
    motion = MotionSupervisor(paths, masks, cameras, train_ids, fps,cache_dir=output/'motion_cache') if config.dense_motion_weight else None
    lineage = torch.arange(len(rows), device="cuda")
    initial_flow_count = int(sum(len(track[1]) for track in tracks.values()))
    refiner = AdaptiveRefiner(len(rows), "cuda", config.max_points,
        config.split_radius_px, config.split_absgrad, config.temporal_split,
        (len(paths)-1)/fps,
        min_temporal_scale=max(1.5/fps,.04) if config.fidelity_revision>=3 else .12) if config.adaptive else None
    refinement_events = []
    original = {name: parameter.detach().clone() for name, parameter in scene.named_parameters()}
    rates = dict(means=.0007, velocities=.001, quaternions=.0005, log_scales=.003,
                 colors=.008, sh_rest=.001, opacity_logits=.01, time_centers=.0003, log_time_scales=.001)
    optimizer = torch.optim.Adam([{"params": [p], "lr": rates[name]} for name, p in scene.named_parameters()])
    if checkpoint:
        for group, (name, value) in zip(optimizer.param_groups, checkpoint["scene"].items(), strict=True):
            parameter = torch.nn.Parameter(value.to("cuda"))
            setattr(scene, name, parameter); group["params"] = [parameter]
        optimizer.load_state_dict(checkpoint["optimizer"])
        original = {k: v.to("cuda") for k, v in checkpoint["original"].items()}
        lineage = checkpoint["lineage"].to("cuda")
        refinement_events = checkpoint["events"]
        refiner.reset(len(lineage))
        for name, value in checkpoint["refiner"].items():
            setattr(refiner, name, value.to("cuda"))
    # Keep targets and observations on the CPU; transfer only a sampled frame.
    target_sizes = dict(checkpoint.get("target_sizes", {})) if checkpoint else {}
    # Avoid retaining every decoded 2K crop in RAM on long ultra captures.
    with Image.open(paths[0]) as source_image:
        source_pixels=source_image.width*source_image.height
    cache_frames = (max(2,min(128,1024**3//max(1,source_pixels*16))) if config.fidelity_revision>=5 else
                    2 if config.fidelity else max(2,min(32,256*1024**2//(config.render_size**2*16))))
    focus_by_target = {}
    @lru_cache(maxsize=cache_frames)
    def target_for(index, size):
        rgb, alpha, _, (h, w), (cx, cy), (sx, sy) = _load_target(paths[index], masks[index], size, precise_alpha=config.fidelity)
        intrinsics = cameras[index].intrinsics.copy()
        intrinsics[0, 2] -= cx; intrinsics[1, 2] -= cy
        intrinsics[0] *= sx; intrinsics[1] *= sy
        if config.detail_focus:
            from app.workers.fidelity_training import detail_focus_points
            with Image.open(paths[index]) as image:
                focus_by_target[(index,size)]=detail_focus_points(poses[index],image.size,(cx,cy),(sx,sy))
        target_sizes[index] = [max(w, target_sizes.get(index, [0, 0])[0]), max(h, target_sizes.get(index, [0, 0])[1])]
        return rgb, alpha, intrinsics, w, h

    detail_steps = checkpoint.get("detail_steps", 0) if checkpoint else 0
    def render(index, degree=1, collect=False, size=None, patch_rng=None):
        target = target_for(index, size or config.render_size)
        if patch_rng is not None:
            target = crop_target(target, patch_rng, effective_patch, focus_by_target.get((index,size or config.render_size)))
        rgb, alpha, k, w, h = target
        view = torch.as_tensor(cameras[index].viewmat, device="cuda")
        image, predicted_alpha, info = scene.render(rasterize, index/fps, view,
            torch.as_tensor(k, device="cuda"), w, h, sh_degree=min(degree,config.appearance_degree),
            absgrad=collect, return_info=True,camera_model=camera_model)
        values = image, predicted_alpha, torch.as_tensor(rgb[None], device="cuda"), torch.as_tensor(alpha[None, ..., None], device="cuda")
        return (*values, info) if collect else values

    def losses(image, predicted_alpha, rgb, alpha):
        fg = alpha.sum().clamp_min(1); bg = (1-alpha).sum().clamp_min(1)
        difference = (image-rgb).abs()
        l1 = .8*(difference*alpha).sum()/(3*fg)+.2*(difference*(1-alpha)).sum()/(3*bg)
        ae = (predicted_alpha-alpha).abs()
        silhouette = .5*((ae*alpha).sum()/fg+(ae*(1-alpha)).sum()/bg)
        value=.8*l1+.15*_dssim(image, rgb)+.3*silhouette
        if config.detail_gradient_weight:
            from app.workers.fidelity_metrics import detail_gradient_loss
            value+=config.detail_gradient_weight*detail_gradient_loss(image,rgb,alpha)
        return value

    def evaluate(indices):
        measurements = []
        with torch.no_grad():
            for i in indices:
                image, pa, target, alpha = render(i)
                mse = ((image-target).square()*alpha).sum()/(3*alpha.sum().clamp_min(1))
                union = ((pa>.5)|(alpha>.5)).sum().clamp_min(1)
                iou = ((pa>.5)&(alpha>.5)).sum()/union
                measurements.append({"frame": i, "loss": float(losses(image, pa, target, alpha)),
                    **image_diagnostics(pa, alpha),
                    "masked_psnr_db": float(-10*torch.log10(mse.clamp_min(1e-10))), "alpha_iou": float(iou)})
                if config.fidelity_revision>=5:
                    from app.workers.fidelity_metrics import foreground_ssim,detail_gradient_loss
                    measurements[-1].update(foreground_ssim=float(foreground_ssim(image,target,alpha)),
                        foreground_gradient_l1=float(detail_gradient_loss(image,target,alpha)))
        return {"frames": measurements, **{key: float(np.mean([row[key] for row in measurements]))
                for key in measurements[0] if key != "frame"}} if measurements else None

    eval_train = train_ids[::max(1, len(train_ids)//12)]
    before_train = checkpoint["before_train"] if checkpoint else evaluate(eval_train)
    before_held = checkpoint["before_held"] if checkpoint else evaluate(held_ids)
    best_score = before_held["loss"] if before_held else before_train["loss"]
    best_state = {k: v.detach().cpu().clone() for k, v in scene.state_dict().items()}
    best_lineage = lineage.cpu().clone()
    best_step = 0; rng = np.random.default_rng(config.seed)
    start_step = 0
    if checkpoint:
        start_step = checkpoint["step"]
        best_score, best_step = checkpoint["best_score"], checkpoint["best_step"]
        best_state, best_lineage = checkpoint["best_state"], checkpoint["best_lineage"]
        rng.bit_generator.state = json.loads(checkpoint["rng"])
        progress(.3+.65*start_step/config.iterations, f"Resuming Fidelity optimizer at step {start_step}/{config.iterations}")
    for step in range(start_step, config.iterations):
        index = int(rng.choice(train_ids))
        optimizer.zero_grad(set_to_none=True)
        collect = refiner is not None and step < config.iterations*config.refine_stop_fraction
        detail = config.fidelity and step >= config.iterations*.4 and step % 3 != 0
        render_size = config.detail_size if detail else stage_size(step, config)
        rendered = render(index, degree=0 if step < config.iterations//4 else 1, collect=collect,
                          size=render_size, patch_rng=rng if detail else None)
        detail_steps += int(detail)
        image, pa, target, alpha = rendered[:4]
        total = losses(image, pa, target, alpha)
        if config.fidelity_revision >= 2:
            total = total + config.spill_weight*foreground_spill_loss(pa, alpha)
            total = total + .01*fidelity_scale_loss(scene, original)
        if motion is not None:
            total = total + config.dense_motion_weight*motion.loss(scene,index)
        if config.boundary_weight:
            matte = alpha.permute(0, 3, 1, 2)
            outer = torch.nn.functional.max_pool2d(matte, 5, stride=1, padding=2)
            inner = -torch.nn.functional.max_pool2d(-matte, 5, stride=1, padding=2)
            band = (outer-inner).permute(0, 2, 3, 1)
            total = total + config.boundary_weight*((pa-alpha).abs()*band).sum()/band.sum().clamp_min(1)
        # Weak geometric priors stabilize unconstrained depth while allowing
        # image evidence to move the splats away from the initialization.
        total = total + .4*(scene.means-original["means"]).square().mean()
        total = total + .01*(scene.velocities-original["velocities"]).square().mean()
        total = total + .003*(scene.log_scales-original["log_scales"]).square().mean()
        total = total + .002*(scene.log_time_scales-original["log_time_scales"]).square().mean()
        total = total + .005*scene.sh_rest.square().mean()
        if config.adaptive and not sharp:
            total = total + .015*lineage_color_loss(scene.colors, lineage, len(rows), sample_count)
        elif not config.adaptive:
            mode_colors = scene.colors.reshape(len(centers), sample_count, 3)
            total = total + .015*(mode_colors[1:]-mode_colors[:-1]).square().mean()
        track = tracks.get(index)
        if track is not None and len(track[1]):
            other, ids, delta, normalizer = track
            ids_t = torch.as_tensor(ids, device="cuda")
            def project_at(i):
                xyz = scene.at(i/fps)[0][ids_t]
                camera = cameras[i]
                view = torch.as_tensor(camera.viewmat, device="cuda")
                k = torch.as_tensor(camera.intrinsics, device="cuda")
                p = xyz @ view[:3, :3].T + view[:3, 3]
                return p[:, :2]*k.diag()[:2]+k[:2, 2]
            error = (project_at(other)-project_at(index)-torch.as_tensor(delta, device="cuda"))/normalizer
            flow_loss = torch.nn.functional.smooth_l1_loss(error, torch.zeros_like(error), beta=.01, reduction="none").mean(-1)
            # A split parent must not gain extra influence just by having children.
            _, inverse, multiplicity = torch.unique(lineage[ids_t], return_inverse=True, return_counts=True)
            weights = 1/multiplicity[inverse].float()
            total = total + .5*(flow_loss*weights).sum()/weights.sum().clamp_min(1)
        if not torch.isfinite(total):
            raise RuntimeError(f"Non-finite native 4DGS loss at step {step}")
        total.backward()
        if collect:
            refiner.observe(rendered[4], scene.at(index/fps)[1].detach())
        torch.nn.utils.clip_grad_norm_(scene.parameters(), 5); optimizer.step()
        with torch.no_grad():
            scene.colors.clamp_(0, 1); scene.sh_rest.clamp_(-.5, .5)
            if config.appearance_degree == 0:
                scene.sh_rest.zero_()
            scene.log_scales.clamp_(np.log(.0002), np.log(.15))
            if config.scale_growth_limit:
                scene.log_scales.copy_(torch.minimum(scene.log_scales,
                    original['log_scales']+np.log(config.scale_growth_limit)))
            scene.opacity_logits.clamp_(-7, 7)
            scene.time_centers.copy_(torch.max(original["time_centers"]-config.segment_seconds*.25,
                torch.min(original["time_centers"]+config.segment_seconds*.25, scene.time_centers)))
            scene.log_time_scales.copy_(torch.maximum(original["log_time_scales"]-.7,
                torch.minimum(original["log_time_scales"]+.4, scene.log_time_scales)))
            if config.fidelity_revision >= 3:
                # Prevent sub-frame opacity collapse; cap broad linear trails.
                scene.log_time_scales.clamp_(np.log(.75/fps),np.log(max(1.5/fps,config.segment_seconds*.8)))
        if (step+1) % 50 == 0 or step+1 == config.iterations:
            progress(.3+.65*(step+1)/config.iterations, f"Learning 4D geometry and motion {step+1}/{config.iterations}")
        if (step+1) % 200 == 0 or step+1 == config.iterations:
            score = evaluate(held_ids or eval_train)["loss"]
            if score < best_score:
                best_score = score; best_step = step+1
                best_state = {k: v.detach().cpu().clone() for k, v in scene.state_dict().items()}
                best_lineage = lineage.cpu().clone()
        if collect and step+1 >= config.refine_start and (step+1) % config.refine_every == 0:
            lineage, tracks, event = refiner.refine(scene, optimizer, original, lineage, tracks)
            event["step"] = step+1; refinement_events.append(event)
            progress(.3+.65*(step+1)/config.iterations,
                f"Adaptive refinement: {event['split']} split, {event['pruned']} pruned; {event['after']:,} splats")
        if config.fidelity and ((step+1) % config.checkpoint_every == 0 or step+1 == config.iterations):
            from app.workers.fidelity_training import submit_checkpoint
            writer=(lambda path,data:submit_checkpoint(path,data,force=step+1==config.iterations)) if config.fidelity_revision>=5 else write_checkpoint
            writer(checkpoint_path, dict(version=1, identity=identity, step=step+1,
                scene=scene.state_dict(), optimizer=optimizer.state_dict(), original=original,
                lineage=lineage, tracks=tracks, events=refinement_events, detail_steps=detail_steps, target_sizes=target_sizes,
                refiner={n: getattr(refiner, n) for n in ("gradient", "observations", "radius", "visibility")},
                best_state=best_state, best_lineage=best_lineage, best_score=best_score, best_step=best_step,
                before_train=before_train, before_held=before_held, rng=json.dumps(rng.bit_generator.state),
                prepared=dict(rows=rows, samples=samples, centers=centers, sample_count=sample_count,
                              train_ids=train_ids, held_ids=held_ids,
                              cameras=[(c.viewmat, c.intrinsics) for c in cameras])))
    # The best checkpoint may have a different topology than the last iteration.
    for name, value in best_state.items():
        setattr(scene, name, torch.nn.Parameter(value.to("cuda")))
    lineage = best_lineage.to("cuda")
    after_train = evaluate(eval_train); after_held = evaluate(held_ids)
    final = scene.rows()
    output.mkdir(parents=True, exist_ok=True)
    # One global shift for display; motion and covariance stay in one frame.
    final[:, 1] -= float(np.quantile(samples[..., 1], .01))
    manifest = save_model(output/"scene.4dgs", final, fps, (len(paths)-1)/fps)
    preview_frames = (validation_preview_indices((after_held or after_train)['frames'])
                      if config.fidelity_revision >= 2 else (held_ids or eval_train)[:3])
    report = {"representation": "native_4d_conditional_gaussians", "source": "monocular_human_video",
        "training_config": asdict(config), "gpu": torch.cuda.get_device_name(),
        "torch_version": str(torch.__version__), "torch_cuda_version": torch.version.cuda,
        "metric_resolution_max_side": config.render_size,
        "actual_training_crop_sizes": target_sizes,
        "detail_patch_steps": detail_steps, "detail_max_side": config.detail_size if config.fidelity else None,
        "effective_patch_size": effective_patch, "detail_focus": config.detail_focus,
        "dense_motion": ({"training_pairs":len(motion.pairs),"checked_pairs":len(motion.confidence),
            "mean_confident_foreground_fraction":float(np.mean(list(motion.confidence.values()))) if motion.confidence else 0.,
            "flow_max_side":motion.size,"held_out_images_used":False} if motion else None),
        "appearance_model":"view_independent_rgb" if config.appearance_degree==0 else "SH1",
        "resumed_from_step": start_step, "checkpoint_available": config.fidelity,
        "camera_model": "sharp_estimated_pinhole" if sharp else "fixed_capture_orthographic_gauge" if config.capture_coordinates else "scaled_orthographic_estimated",
        "projection_model":camera_model,
        "initialization_provider":config.initialization_provider,
        **({'sharp_initialization':json.loads((Path(config.sharp_cache)/'initialization.json').read_text())} if sharp else {}),
        **({"validation_preview_frames": preview_frames} if config.fidelity_revision >= 2 else {}),
        "point_count": len(final),
        "train_indices": train_ids, "held_out_indices": held_ids, "seed": config.seed,
        "iterations": config.iterations, "selected_step": best_step,
        "geometry_learned": best_step > 0,
        "mean_geometry_displacement_m": float(np.linalg.norm(scene.means.detach().cpu().numpy()-rows[best_lineage.numpy(), :3], axis=1).mean()),
        "mean_velocity_change_m_per_s": float(np.linalg.norm(scene.velocities.detach().cpu().numpy()-rows[best_lineage.numpy(), 3:6], axis=1).mean()),
        "flow_tracks": initial_flow_count, "refinement_events": refinement_events,
        "initial_train": before_train, "final_train": after_train,
        "initial_validation": before_held, "final_validation": after_held,
        "peak_cuda_allocated_mib": torch.cuda.max_memory_allocated()/2**20,
        "peak_cuda_reserved_mib": torch.cuda.max_memory_reserved()/2**20,
        "seconds": time.perf_counter()-started, "export_bytes": manifest["byte_length"],
        "validation_scope": "Checkpoint-selection validation, not an independent test set. Withheld RGB/pose-fit/flow frames. " +
            ("Fixed perspective camera estimated from training body fits; SHARP keyframes exclude validation frames. " if sharp else "Fixed capture-coordinate camera derived only from training fits. " if config.capture_coordinates else "Interpolated estimated cameras. ") +
            "Sequential pose/matting preprocessing can share temporal state. No independent novel-camera or 3D ground truth.",
        "limitations": ["Research-only SHARP initialization with body alignment guidance" if sharp else "Human body initialization", "Estimated, not calibrated camera intrinsics" if sharp else "Unknown camera intrinsics", "Unseen surfaces remain prior-dependent",
            "Linear motion within overlapping temporal windows", "No independent novel-camera ground truth"]}
    (output/"training_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (output/"manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    # Side-by-side target/prediction/alpha for validation frames, actual gsplat renders.
    for index in preview_frames:
        with torch.no_grad():
            image, pa, target, alpha = render(index)
            tiles = torch.cat([target[0], image[0].clamp(0, 1), pa[0].expand(-1, -1, 3)], dim=1)
            Image.fromarray((tiles.cpu().numpy()*255).astype(np.uint8)).save(output/f"validation_{index:04d}.png")
            white = torch.cat([(target+1-alpha)[0].clamp(0, 1), (image+1-pa)[0].clamp(0, 1)], dim=1)
            Image.fromarray((white.cpu().numpy()*255).astype(np.uint8)).save(output/f"validation_white_{index:04d}.png")
    progress(1, "Native 4DGS model and validation report exported")
    return report
