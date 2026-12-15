"""Differentiable appearance fitting for the SMPL-X Gaussian quality path.

This is the first real optimization stage in Quality mode.  It keeps the
confidence-fitted SMPL-X geometry fixed, fits an orthographic camera for every
input frame, and jointly optimizes canonical per-vertex color, opacity, and a
bounded scale multiplier through gsplat's packed CUDA rasterizer.  Geometry,
camera, and appearance are deliberately kept as separate tested concerns so a
later residual-deformation field can build on this without replacing it.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from app.workers.gaussian_avatar import FrameSplats
from app.workers import smplx_uv
from app.workers.smplx_quality import (
    MEDIAPIPE_TO_SMPLX_JOINT,
    SmplxFitResult,
    fitted_frame_splats,
)

# Real texture-atlas resolution for UV-space appearance (only used when the
# real official SMPL-X UV map is installed -- see smplx_uv.py). 512 keeps a
# real, meaningful improvement over the ~31k independent scalar colors this
# replaces while staying far inside this GPU's 8GB budget alongside the rest
# of the optimizer.
UV_ATLAS_SIZE = 512

# A matte value above this counts as real foreground, both for locating the
# subject's crop window and for deciding whether a frame contains a subject
# at all.
MASK_PRESENCE_THRESHOLD = 0.15

# Fractional padding around the real matte bounding box. Keeps a margin of
# real background so the silhouette-alpha term still has genuine background
# pixels to push against instead of only ever seeing foreground.
ROI_PADDING = 0.12

# A frame is admitted to the appearance fit only if its real matte area is at
# least this fraction of the clip's MEDIAN real matte area. Real, measured
# reason (backend/sessions/ee5882ff04f9): the subject walks out of frame near
# the end of that clip -- RVM reports 43,296 / 37,244 / 60,307 / 36,980 px for
# frames 1/40/80/114 but literally 0 px at frame 200, 5,128 at 220 and 2,055
# at 240. Those frames still carry a held-over SMPL-X pose, so without this
# gate they entered the fit as "the body is here and it is invisible and
# black", and their alpha/L1 terms actively trained every point toward
# opacity 0 and colour 0.
MIN_MASK_AREA_FRACTION_OF_MEDIAN = 0.25


def _seed_texture_atlas(initial_colors: np.ndarray, point_uv: np.ndarray, atlas_size: int) -> np.ndarray:
    """Real per-texel average of the existing per-point initial colors,
    splatted into a texture atlas via each point's real UV coordinate --
    a real, sensible warm start for the learnable atlas instead of noise
    or a flat gray."""
    height = width = atlas_size
    px = np.clip(np.round(point_uv[:, 0] * (width - 1)).astype(np.int64), 0, width - 1)
    py = np.clip(np.round(point_uv[:, 1] * (height - 1)).astype(np.int64), 0, height - 1)
    flat_index = py * width + px
    sums = np.zeros((height * width, 3), dtype=np.float64)
    counts = np.zeros((height * width, 1), dtype=np.float64)
    np.add.at(sums, flat_index, initial_colors.astype(np.float64))
    np.add.at(counts, flat_index, 1.0)
    seen = counts[:, 0] > 0
    atlas = np.where(counts > 0, sums / np.maximum(counts, 1.0), 0.5)
    if seen.any() and not seen.all():
        # Real texels no point ever mapped to (a real gap in this session's
        # actual UV coverage) get the mean of real seen texels rather than a
        # hard 0.5 gray hole -- a coarse placeholder; those texels also get
        # no real gradient signal during optimization either way.
        atlas[~seen] = atlas[seen].mean(axis=0)
    return atlas.reshape(height, width, 3).astype(np.float32)


def _sample_atlas(atlas_logits, point_uv_tensor):
    """Real differentiable bilinear sampling of the shared texture atlas at
    every point's real UV coordinate. This is what actually fixes the
    independent-per-point-noise bug (see smplx_uv.py's module docstring):
    nearby points sample overlapping, bilinearly-interpolated atlas
    texels, so their colors are architecturally coupled -- not just
    softly encouraged to agree via a separate smoothness loss."""
    import torch.nn.functional as functional

    colors = atlas_logits.sigmoid()
    chw = colors.permute(2, 0, 1).unsqueeze(0)  # (1, 3, H, W)
    grid = (point_uv_tensor * 2.0 - 1.0).view(1, -1, 1, 2)
    sampled = functional.grid_sample(
        chw, grid, mode="bilinear", padding_mode="border", align_corners=True
    )
    return sampled.view(3, -1).t()  # (N, 3)


@dataclass(frozen=True)
class OrthographicCamera:
    viewmat: np.ndarray  # (4, 4), world to camera
    intrinsics: np.ndarray  # (3, 3), pixel-space orthographic scale/center
    reprojection_rmse_px: float


@dataclass(frozen=True)
class PhotometricFitResult:
    frames: list[FrameSplats]
    metrics: dict


def densify_mesh_face_centers(
    frame: FrameSplats,
    unshifted_positions: np.ndarray,
    faces: np.ndarray,
) -> tuple[FrameSplats, np.ndarray]:
    """Add one surface-aligned Gaussian at every SMPL-X triangle center.

    This produces 31,383 useful body-attached points from the 10,475-vertex
    SMPL-X mesh, still far below the old 100k screen grid. Quaternion averaging
    first aligns each triangle to one hemisphere to avoid cancellation.
    """
    vertex_count = frame.positions.shape[0]
    triangles = np.asarray(faces, dtype=np.int64)
    source_positions = np.asarray(unshifted_positions, dtype=np.float32)
    if source_positions.shape != (vertex_count, 3):
        raise ValueError("unshifted_positions must match the frame point count")
    if triangles.ndim != 2 or triangles.shape[1] != 3:
        raise ValueError("faces must have shape (F, 3)")
    if triangles.size and (triangles.min() < 0 or triangles.max() >= vertex_count):
        raise ValueError("faces contain an out-of-range vertex index")

    triangle_quats = frame.rotations[triangles]
    reference = triangle_quats[:, :1]
    signs = np.where(
        np.sum(triangle_quats * reference, axis=2, keepdims=True) < 0.0,
        -1.0,
        1.0,
    )
    center_quats = np.mean(triangle_quats * signs, axis=1)
    center_quats /= np.maximum(
        np.linalg.norm(center_quats, axis=1, keepdims=True), 1e-12
    )
    # Triangle centers approximately halve the largest holes in the vertex
    # cover, so use a smaller tangent footprint while preserving thin normals.
    center_scales = np.mean(frame.scales[triangles], axis=1) * 0.72
    center_opacities = np.mean(frame.opacities[triangles], axis=1)
    dense_frame = FrameSplats(
        positions=np.concatenate(
            [frame.positions, np.mean(frame.positions[triangles], axis=1)], axis=0
        ).astype(np.float32),
        colors=np.concatenate(
            [frame.colors, np.mean(frame.colors[triangles], axis=1)], axis=0
        ).astype(np.float32),
        rotations=np.concatenate([frame.rotations, center_quats], axis=0).astype(np.float32),
        scales=np.concatenate([frame.scales, center_scales], axis=0).astype(np.float32),
        opacities=np.concatenate([frame.opacities, center_opacities], axis=0).astype(np.float32),
    )
    dense_unshifted = np.concatenate(
        [source_positions, np.mean(source_positions[triangles], axis=1)], axis=0
    ).astype(np.float32)
    return dense_frame, dense_unshifted


def fit_orthographic_camera(
    fitted_joints: np.ndarray,
    pose: dict,
    image_size: tuple[int, int],
) -> OrthographicCamera:
    """Robustly fit a scaled-orthographic rigid camera to visible landmarks."""
    height, width = image_size
    image = np.asarray(pose["landmarks_image"], dtype=np.float64)
    joints = np.asarray(fitted_joints, dtype=np.float64)
    mp_indices = np.array([pair[0] for pair in MEDIAPIPE_TO_SMPLX_JOINT])
    smplx_indices = np.array([pair[1] for pair in MEDIAPIPE_TO_SMPLX_JOINT])
    points = joints[smplx_indices]
    targets = image[mp_indices, :2] * np.array([width, height], dtype=np.float64)
    weights = np.square(np.clip(image[mp_indices, 3], 0.0, 1.0))
    if float(weights.sum()) < 1e-4:
        raise ValueError("pose has no visible landmarks for camera fitting")

    # Proper 180-degree X rotation: SMPL-X +Y up to image +Y down while
    # preserving handedness. The optimizer can then correct yaw/roll/pitch.
    initial_rotation = np.diag([1.0, -1.0, -1.0])
    initial_projected = points @ initial_rotation[:2].T
    weighted_target_center = np.average(targets, axis=0, weights=weights)
    weighted_source_center = np.average(initial_projected, axis=0, weights=weights)
    target_radius = np.sqrt(
        np.average(np.sum((targets - weighted_target_center) ** 2, axis=1), weights=weights)
    )
    source_radius = np.sqrt(
        np.average(
            np.sum((initial_projected - weighted_source_center) ** 2, axis=1),
            weights=weights,
        )
    )
    initial_scale = np.clip(target_radius / max(source_radius, 1e-6), 20.0, 4000.0)
    initial_translation = weighted_target_center - initial_scale * weighted_source_center
    initial = np.concatenate(
        [
            Rotation.from_matrix(initial_rotation).as_rotvec(),
            [np.log(initial_scale)],
            initial_translation,
        ]
    )

    root_weights = np.sqrt(weights)[:, None]

    def residual(parameters: np.ndarray) -> np.ndarray:
        rotation = Rotation.from_rotvec(parameters[:3]).as_matrix()
        scale = np.exp(parameters[3])
        predicted = scale * (points @ rotation[:2].T) + parameters[4:6]
        return ((predicted - targets) * root_weights).reshape(-1)

    solution = least_squares(
        residual,
        initial,
        loss="soft_l1",
        f_scale=4.0,
        max_nfev=250,
    )
    rotation = Rotation.from_rotvec(solution.x[:3]).as_matrix()
    scale = float(np.exp(solution.x[3]))
    translation = solution.x[4:6]
    predicted = scale * (points @ rotation[:2].T) + translation
    rmse = float(
        np.sqrt(
            np.sum(weights[:, None] * (predicted - targets) ** 2)
            / max(2.0 * weights.sum(), 1e-8)
        )
    )

    viewmat = np.eye(4, dtype=np.float32)
    viewmat[:3, :3] = rotation.astype(np.float32)
    # Orthographic x/y are translation-free in view space; center is carried
    # by K. Positive z keeps every body point inside gsplat's near plane.
    camera_z = points @ rotation[2]
    viewmat[2, 3] = float(1.0 - camera_z.min())
    intrinsics = np.eye(3, dtype=np.float32)
    intrinsics[0, 0] = scale
    intrinsics[1, 1] = scale
    intrinsics[0, 2] = float(translation[0])
    intrinsics[1, 2] = float(translation[1])
    return OrthographicCamera(viewmat, intrinsics, rmse)


def _sigmoid_logit(values: np.ndarray, epsilon: float = 1e-4) -> np.ndarray:
    clipped = np.clip(values, epsilon, 1.0 - epsilon)
    return np.log(clipped / (1.0 - clipped)).astype(np.float32)


def mask_area_px(mask: np.ndarray, threshold: float = MASK_PRESENCE_THRESHOLD) -> float:
    """Real foreground area of one matte, in that matte's own pixels."""
    return float(np.count_nonzero(np.asarray(mask, dtype=np.float32) > threshold))


def _mask_roi(
    mask: np.ndarray,
    original_size: tuple[int, int],
    padding: float = ROI_PADDING,
) -> tuple[int, int, int, int] | None:
    """Real padded bounding box of the subject, in ORIGINAL IMAGE pixel coords.

    Returns None when the matte has no real foreground at all (the subject has
    genuinely left the frame -- a real, measured property of casual footage,
    see the frame-gating in optimize_sequence_appearance).

    The matte is not guaranteed to share the source frame's resolution (see
    fitted_frame_splats, which resizes it too), so the box is measured in the
    matte's own pixels and then mapped into image pixels.
    """
    array = np.asarray(mask, dtype=np.float32)
    rows = np.flatnonzero(array.max(axis=1) > MASK_PRESENCE_THRESHOLD)
    cols = np.flatnonzero(array.max(axis=0) > MASK_PRESENCE_THRESHOLD)
    if rows.size == 0 or cols.size == 0:
        return None

    mask_height, mask_width = array.shape
    original_height, original_width = original_size
    scale_x = original_width / mask_width
    scale_y = original_height / mask_height

    x0 = float(cols[0]) * scale_x
    x1 = float(cols[-1] + 1) * scale_x
    y0 = float(rows[0]) * scale_y
    y1 = float(rows[-1] + 1) * scale_y
    pad_x = (x1 - x0) * padding
    pad_y = (y1 - y0) * padding
    return (
        int(max(0, np.floor(x0 - pad_x))),
        int(max(0, np.floor(y0 - pad_y))),
        int(min(original_width, np.ceil(x1 + pad_x))),
        int(min(original_height, np.ceil(y1 + pad_y))),
    )


def _load_target(frame_path: Path, mask: np.ndarray, max_size: int, *, crop_to_subject: bool = True, precise_alpha: bool = False):
    """Load one real supervision target, cropped to the real subject.

    Real, measured bug this crop fixes: this project's real source clips are
    casual phone video where the subject is a small part of the frame (on the
    real 1280x720 clip in backend/sessions/ee5882ff04f9 the RVM matte covers
    only ~4-6% of the frame, a ~260x550 px body). Resizing the WHOLE frame so
    its long side is `max_size` (384) left the body only ~46-80 px wide in the
    image the appearance optimizer actually fits against -- so a 512x512 UV
    texture atlas was being solved from a few thousand real observed pixels
    per frame, and ~95% of every rendered pixel (and of the L1/D-SSIM/alpha
    loss) was empty background. Cropping to the real matte bounding box first
    spends the same pixel budget almost entirely on the subject.

    Returns the premultiplied RGB target, the alpha matte, the real crop
    origin in original-image pixels, and the real per-axis resize factors, so
    the caller can map its full-frame camera intrinsics into this crop exactly
    (the camera is affine, so the mapping is exact -- see the caller).
    """
    if max_size < 64:
        raise ValueError("render max_size must be at least 64 pixels")
    with Image.open(frame_path) as source:
        rgb_image = source.convert("RGB")
        original_width, original_height = rgb_image.size
        roi = _mask_roi(mask, (original_height, original_width)) if crop_to_subject else None
        if roi is not None:
            crop_x0, crop_y0, crop_x1, crop_y1 = roi
            rgb_image = rgb_image.crop(roi)
        else:
            crop_x0, crop_y0 = 0, 0
            crop_x1, crop_y1 = original_width, original_height
        crop_width = crop_x1 - crop_x0
        crop_height = crop_y1 - crop_y0
        factor = min(1.0, max_size / max(crop_width, crop_height))
        width = max(1, int(round(crop_width * factor)))
        height = max(1, int(round(crop_height * factor)))
        resized = rgb_image.resize((width, height), Image.Resampling.LANCZOS)
        rgb = np.asarray(resized, dtype=np.float32) / 255.0

    # The matte is cropped in its OWN resolution, using the same fractional
    # window, so a matte that differs in size from the frame still lines up.
    mask_array = np.asarray(mask, dtype=np.float32)
    mask_height, mask_width = mask_array.shape
    alpha_image = Image.fromarray(np.clip(mask_array, 0, 1).astype(np.float32)) if precise_alpha else Image.fromarray(np.clip(mask_array * 255.0, 0, 255).astype(np.uint8))
    alpha_image = alpha_image.crop(
        (
            int(round(crop_x0 * mask_width / original_width)),
            int(round(crop_y0 * mask_height / original_height)),
            max(1 + int(round(crop_x0 * mask_width / original_width)), int(round(crop_x1 * mask_width / original_width))),
            max(1 + int(round(crop_y0 * mask_height / original_height)), int(round(crop_y1 * mask_height / original_height))),
        )
    )
    alpha = np.asarray(
        alpha_image.resize((width, height), Image.Resampling.BILINEAR),
        dtype=np.float32,
    ) / (1.0 if precise_alpha else 255.0)
    return (
        rgb * alpha[..., None],
        alpha,
        (original_height, original_width),
        (height, width),
        (crop_x0, crop_y0),
        (width / crop_width, height / crop_height),
    )


def _dssim(render, target):
    import torch.nn.functional as functional

    render_nchw = render.permute(0, 3, 1, 2)
    target_nchw = target.permute(0, 3, 1, 2)
    mu_x = functional.avg_pool2d(render_nchw, 7, stride=1, padding=3)
    mu_y = functional.avg_pool2d(target_nchw, 7, stride=1, padding=3)
    sigma_x = functional.avg_pool2d(render_nchw.square(), 7, 1, 3) - mu_x.square()
    sigma_y = functional.avg_pool2d(target_nchw.square(), 7, 1, 3) - mu_y.square()
    sigma_xy = functional.avg_pool2d(render_nchw * target_nchw, 7, 1, 3) - mu_x * mu_y
    c1 = 0.01**2
    c2 = 0.03**2
    ssim = ((2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)) / (
        (mu_x.square() + mu_y.square() + c1) * (sigma_x + sigma_y + c2)
    )
    return 0.5 * (1.0 - ssim.mean())


def _build_color_smoothness_edges(faces: np.ndarray, vertex_count: int) -> np.ndarray:
    """Real mesh-topology edges connecting every densified color parameter
    to its actual local neighbours, for a Laplacian smoothness penalty.

    Real, confirmed bug this fixes: with face-center densification, every
    one of the ~31k canonical colors is an independent free parameter with
    NOTHING tying it to its neighbours' colors -- combined with real camera
    reprojection error (this project's own measured ~10.75px mean RMSE),
    each point is free to converge to whatever nearby-but-slightly-wrong
    pixel best explains IT ALONE, producing a real, visually confirmed
    salt-and-pepper noise texture instead of a coherent one (verified by
    rendering the actual exported per-point colors and looking at them
    directly -- see research/testdata/texture_check_frame68.png). The mesh's
    own real face topology (`faces`, already available, already used for
    densify_mesh_face_centers) is the natural, real adjacency graph to
    regularize against -- no additional data needed.

    Returns (E, 2) int64 vertex-index pairs: the mesh's real vertex-vertex
    edges (deduplicated, both directions of a triangle's 3 sides) PLUS each
    triangle-center's real edges to its own 3 corner vertices (matching
    densify_mesh_face_centers's concatenation order: vertex_count real
    vertices, then one center per face, same face order).
    """
    faces = np.asarray(faces, dtype=np.int64)
    vv = np.concatenate(
        [faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], axis=0
    )
    vv = np.sort(vv, axis=1)
    vv = np.unique(vv, axis=0)

    face_indices = np.arange(faces.shape[0], dtype=np.int64) + vertex_count
    vc = np.concatenate(
        [
            np.stack([faces[:, 0], face_indices], axis=1),
            np.stack([faces[:, 1], face_indices], axis=1),
            np.stack([faces[:, 2], face_indices], axis=1),
        ],
        axis=0,
    )
    return np.concatenate([vv, vc], axis=0)


def optimize_sequence_appearance(
    frame_paths: list[Path],
    masks: list[np.ndarray],
    poses: list[dict],
    fitted: list[SmplxFitResult],
    model,
    *,
    iterations: int = 120,
    render_max_size: int = 384,
    learning_rate: float = 0.03,
    densify_face_centers: bool = True,
) -> PhotometricFitResult:
    """Optimize shared canonical appearance through every fitted input view."""
    import torch

    from app.workers.gsplat_runtime import get_rasterization

    count = len(frame_paths)
    if count == 0 or not (len(masks) == len(poses) == len(fitted) == count):
        raise ValueError("photometric inputs must be nonempty and have equal lengths")
    if iterations < 1:
        raise ValueError("iterations must be at least 1")
    rasterization = get_rasterization()
    torch_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch_device.type != "cuda":
        raise RuntimeError("the gsplat quality optimizer requires CUDA")
    torch.cuda.reset_peak_memory_stats()

    vertex_frames = [
        fitted_frame_splats(path, pose, result, model, mask=mask)
        for path, mask, pose, result in zip(frame_paths, masks, poses, fitted, strict=True)
    ]
    vertex_count = vertex_frames[0].positions.shape[0]
    if densify_face_centers:
        smoothness_edges = _build_color_smoothness_edges(model.faces, vertex_count)
        dense_pairs = [
            densify_mesh_face_centers(frame, result.vertices, model.faces)
            for frame, result in zip(vertex_frames, fitted, strict=True)
        ]
        initial_frames = [pair[0] for pair in dense_pairs]
        unshifted_positions = [pair[1] for pair in dense_pairs]
    else:
        initial_frames = vertex_frames
        unshifted_positions = [result.vertices for result in fitted]
        faces_arr = np.asarray(model.faces, dtype=np.int64)
        smoothness_edges = np.unique(
            np.sort(
                np.concatenate(
                    [faces_arr[:, [0, 1]], faces_arr[:, [1, 2]], faces_arr[:, [2, 0]]], axis=0
                ),
                axis=1,
            ),
            axis=0,
        )

    # Real UV-space texture atlas (see smplx_uv.py's module docstring for
    # why this replaces independent per-point colors) when the official
    # SMPL-X UV asset is installed; graceful fallback to the prior
    # per-point scalar-color model (still smoothness-regularized above)
    # when it isn't, so this pipeline keeps working without the extra
    # gated download.
    use_uv_atlas = smplx_uv.uv_asset_available()
    point_uv = None
    if use_uv_atlas:
        uv_map = smplx_uv.load_uv_map(np.asarray(model.faces).shape[0])
        full_point_uv = smplx_uv.assign_point_uvs(uv_map, model.faces, vertex_count)
        point_count = initial_frames[0].positions.shape[0]
        point_uv = full_point_uv[:point_count]

    # Real per-frame subject-presence gate (see MIN_MASK_AREA_FRACTION_OF_MEDIAN
    # for the measured reason). Geometry for EVERY input frame is still exported
    # unchanged further down -- only the appearance supervision, and the seed
    # colours derived from it, are restricted to frames that really show the
    # subject.
    mask_areas = np.array([mask_area_px(mask) for mask in masks], dtype=np.float64)
    positive_areas = mask_areas[mask_areas > 0.0]
    if positive_areas.size == 0:
        raise ValueError("no frame in this clip has any foreground matte to fit appearance against")
    area_threshold = float(np.median(positive_areas)) * MIN_MASK_AREA_FRACTION_OF_MEDIAN
    admitted = [index for index, area in enumerate(mask_areas) if area >= area_threshold]
    if not admitted:
        raise ValueError("subject-presence gate rejected every frame; matte areas are inconsistent")

    opacity_stack = np.stack([initial_frames[index].opacities for index in admitted])
    color_stack = np.stack([initial_frames[index].colors for index in admitted])
    color_weights = np.maximum(opacity_stack, 1e-3)[..., None]
    initial_colors = np.sum(color_stack * color_weights, axis=0) / np.sum(color_weights, axis=0)
    initial_opacities = np.clip(np.max(opacity_stack, axis=0), 0.05, 0.95)

    smoothness_edge_a = torch.as_tensor(smoothness_edges[:, 0], device=torch_device, dtype=torch.long)
    smoothness_edge_b = torch.as_tensor(smoothness_edges[:, 1], device=torch_device, dtype=torch.long)

    atlas_logits = None
    point_uv_tensor = None
    color_logits = None
    if use_uv_atlas:
        seed_atlas = _seed_texture_atlas(initial_colors, point_uv, UV_ATLAS_SIZE)
        atlas_logits = torch.nn.Parameter(
            torch.as_tensor(_sigmoid_logit(seed_atlas), device=torch_device)
        )
        point_uv_tensor = torch.as_tensor(point_uv, device=torch_device)
    else:
        color_logits = torch.nn.Parameter(
            torch.as_tensor(_sigmoid_logit(initial_colors), device=torch_device)
        )
    opacity_logits = torch.nn.Parameter(
        torch.as_tensor(_sigmoid_logit(initial_opacities), device=torch_device)
    )
    log_scale_delta = torch.nn.Parameter(
        torch.zeros((initial_colors.shape[0], 1), device=torch_device)
    )
    color_parameter = atlas_logits if use_uv_atlas else color_logits
    optimizer = torch.optim.Adam(
        [
            {"params": [color_parameter], "lr": learning_rate},
            {"params": [opacity_logits], "lr": learning_rate * 0.7},
            {"params": [log_scale_delta], "lr": learning_rate * 0.15},
        ]
    )
    initial_color_tensor = torch.as_tensor(initial_colors, device=torch_device)

    prepared = []
    camera_rmse = []
    for index in admitted:
        path = frame_paths[index]
        mask = masks[index]
        pose = poses[index]
        result = fitted[index]
        frame = initial_frames[index]
        positions = unshifted_positions[index]
        (
            target_rgb,
            target_alpha,
            original_size,
            render_size,
            crop_origin,
            crop_factor,
        ) = _load_target(path, mask, render_max_size)
        camera = fit_orthographic_camera(result.joints, pose, original_size)
        render_height, render_width = render_size
        # The fitted camera is affine in image pixels
        # (px = scale * R[:2] @ X + translation, see fit_orthographic_camera),
        # so cropping by `crop_origin` and then resizing by `crop_factor` maps
        # into the crop EXACTLY: subtract the crop origin from the principal
        # point in original pixels first, then scale both the orthographic
        # scale and the principal point by the resize factor.
        intrinsics = camera.intrinsics.copy()
        intrinsics[0, 2] -= crop_origin[0]
        intrinsics[1, 2] -= crop_origin[1]
        intrinsics[0] *= crop_factor[0]
        intrinsics[1] *= crop_factor[1]
        prepared.append(
            {
                # Camera fitting uses pelvis-centered SMPL-X coordinates.
                # `frame.positions` is only the viewer's ground-shifted copy.
                "positions": torch.as_tensor(positions, device=torch_device),
                "quats": torch.as_tensor(
                    frame.rotations[:, [3, 0, 1, 2]], device=torch_device
                ),
                "base_scales": torch.as_tensor(frame.scales, device=torch_device),
                "viewmat": torch.as_tensor(camera.viewmat[None], device=torch_device),
                "intrinsics": torch.as_tensor(intrinsics[None], device=torch_device),
                "target_rgb": torch.as_tensor(target_rgb[None], device=torch_device),
                "target_alpha": torch.as_tensor(
                    target_alpha[None, ..., None], device=torch_device
                ),
                "height": render_height,
                "width": render_width,
            }
        )
        camera_rmse.append(camera.reprojection_rmse_px)

    def objective(item):
        colors = _sample_atlas(atlas_logits, point_uv_tensor) if use_uv_atlas else color_logits.sigmoid()
        opacities = opacity_logits.sigmoid()
        scales = item["base_scales"] * log_scale_delta.exp()
        renders, alphas, _ = rasterization(
            item["positions"],
            item["quats"],
            scales,
            opacities,
            colors,
            item["viewmat"],
            item["intrinsics"],
            width=item["width"],
            height=item["height"],
            packed=True,
            sparse_grad=False,
            rasterize_mode="antialiased",
            camera_model="ortho",
        )
        target_alpha = item["target_alpha"]
        pixel_weight = 0.2 + 0.8 * target_alpha
        l1 = ((renders - item["target_rgb"]).abs() * pixel_weight).mean()
        dssim = _dssim(renders, item["target_rgb"])
        # Area-balanced silhouette term. Real, measured bug this fixes: a plain
        # .mean() over every pixel weights the two halves of this term by raw
        # pixel COUNT, and the subject is a small minority of the frame, so
        # "background must be empty" outweighed "the body must be solid" by
        # more than an order of magnitude. Because one shared opacity per point
        # is reused across every frame, and a point that is interior in one
        # frame sits on the moving silhouette edge in another, that imbalance
        # drove opacity down globally: on the real ee5882ff04f9 export, 51.3%
        # of points ended below opacity 0.05 despite being INITIALISED at 0.95,
        # leaving the body surface never reaching opaque coverage -- which is
        # exactly the dark, see-through, muddy render the user reported.
        # Normalising each region by its own real area makes the two
        # requirements comparable regardless of how much of the frame the
        # subject happens to fill. Note the L1 term above was already
        # foreground-weighted via pixel_weight; only this term was not.
        alpha_error = (alphas - target_alpha).abs()
        foreground = target_alpha
        background = 1.0 - target_alpha
        foreground_alpha_loss = (alpha_error * foreground).sum() / foreground.sum().clamp_min(1.0)
        background_alpha_loss = (alpha_error * background).sum() / background.sum().clamp_min(1.0)
        alpha_loss = 0.5 * (foreground_alpha_loss + background_alpha_loss)
        # Mesh-anchored splats sit ON the real fitted body surface, so the
        # correct prior is "solid", unlike free-floating 3DGS where opacity
        # sparsity usefully prunes floaters. This only breaks ties; the
        # silhouette term above still overrides it where the real matte says
        # a point genuinely should not be there.
        opacity_prior = (1.0 - opacities).square().mean()
        color_prior = (colors - initial_color_tensor).abs().mean()
        scale_prior = log_scale_delta.square().mean()
        # Real Laplacian smoothness over the mesh's actual edge topology (see
        # _build_color_smoothness_edges's docstring for the confirmed real
        # bug this fixes -- verified by rendering the actual exported colors
        # and finding real salt-and-pepper noise, not a coherent texture).
        # Zero cost for genuinely smooth regions; only penalizes neighbours
        # that disagree, which is exactly the independent-per-point overfit
        # noise this is meant to suppress, without hard-flattening real
        # local texture edges (skin/clothing boundaries etc).
        smoothness_loss = (colors[smoothness_edge_a] - colors[smoothness_edge_b]).square().mean()
        total = (
            0.75 * l1
            + 0.15 * dssim
            + 0.55 * alpha_loss
            + 0.05 * opacity_prior
            + 0.002 * color_prior
            + 0.01 * scale_prior
            + 0.15 * smoothness_loss
        )
        return total

    with torch.no_grad():
        initial_frame_losses = [float(objective(item).item()) for item in prepared]

    losses: list[float] = []
    admitted_count = len(prepared)
    for step in range(iterations):
        item = prepared[step % admitted_count]
        optimizer.zero_grad(set_to_none=True)
        total = objective(item)
        total.backward()
        optimizer.step()
        with torch.no_grad():
            log_scale_delta.clamp_(-0.65, 0.65)
            opacity_logits.clamp_(-7.0, 7.0)
            color_parameter.clamp_(-7.0, 7.0)
        losses.append(float(total.detach().item()))

    with torch.no_grad():
        final_frame_losses = [float(objective(item).item()) for item in prepared]

    if use_uv_atlas:
        with torch.no_grad():
            shared_colors = _sample_atlas(atlas_logits, point_uv_tensor).cpu().numpy().astype(np.float32)
    else:
        shared_colors = color_logits.sigmoid().detach().cpu().numpy().astype(np.float32)
    shared_opacities = opacity_logits.sigmoid().detach().cpu().numpy().astype(np.float32)
    scale_multiplier = log_scale_delta.exp().detach().cpu().numpy().astype(np.float32)
    output_frames: list[FrameSplats] = []
    previous_rotations = None
    for frame in initial_frames:
        rotations = frame.rotations.copy()
        if previous_rotations is not None:
            flip = np.sum(previous_rotations * rotations, axis=1) < 0.0
            rotations[flip] *= -1.0
        previous_rotations = rotations
        output_frames.append(
            FrameSplats(
                positions=frame.positions,
                colors=shared_colors,
                rotations=rotations,
                scales=(frame.scales * scale_multiplier).astype(np.float32),
                opacities=shared_opacities,
            )
        )

    metrics = {
        "iterations": iterations,
        "render_max_size": render_max_size,
        "input_frame_count": count,
        "appearance_frame_count": len(prepared),
        "rejected_frame_indices": [i for i in range(count) if i not in set(admitted)],
        "mask_area_px_median": float(np.median(positive_areas)),
        "mask_area_gate_px": area_threshold,
        "subject_crop_render_sizes": [(item["height"], item["width"]) for item in prepared],
        "point_count": int(initial_colors.shape[0]),
        "face_center_densification": densify_face_centers,
        "uv_texture_atlas": use_uv_atlas,
        "uv_atlas_size": UV_ATLAS_SIZE if use_uv_atlas else None,
        "initial_mean_loss": float(np.mean(initial_frame_losses)),
        "final_mean_loss": float(np.mean(final_frame_losses)),
        "initial_frame_losses": initial_frame_losses,
        "final_frame_losses": final_frame_losses,
        "first_training_step_loss": losses[0],
        "last_training_step_loss": losses[-1],
        "camera_reprojection_rmse_px": camera_rmse,
        "mean_camera_reprojection_rmse_px": float(np.mean(camera_rmse)),
        "peak_allocated_mb": float(torch.cuda.max_memory_allocated() / (1024**2)),
        "mean_scale_multiplier": float(scale_multiplier.mean()),
        "mean_opacity": float(shared_opacities.mean()),
    }
    return PhotometricFitResult(output_frames, metrics)
