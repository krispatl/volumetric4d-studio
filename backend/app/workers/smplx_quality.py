"""SMPL-X-backed foundations for the high-quality Gaussian-avatar path.

This module deliberately does not replace the fast preview worker yet. It
provides two independently testable pieces required by a real canonical 4D
Gaussian optimizer:

* confidence-weighted fitting of SMPL-X body pose/shape/scale to the existing
  MediaPipe world landmarks;
* canonical, mesh-attached anisotropic Gaussian seeds with valid rotations,
  normals, scales, topology, and SMPL-X linear-blend-skinning weights.

The licensed SMPL-X parameter asset is discovered by ``smplx_body`` and is
never downloaded or redistributed by this project.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from app.workers.smplx_body import Gender, load_model

# MediaPipe index -> SMPL-X output-joint index. These SMPL-X output joints
# include the OpenPose-style face, fingertip, heel, and toe regressors exposed
# by the official package, so no hand-written vertex indices are needed.
MEDIAPIPE_TO_SMPLX_JOINT = (
    (0, 55),   # nose
    (2, 57),   # left eye
    (5, 56),   # right eye
    (7, 59),   # left ear
    (8, 58),   # right ear
    (11, 16),  # left shoulder
    (12, 17),  # right shoulder
    (13, 18),  # left elbow
    (14, 19),  # right elbow
    (15, 20),  # left wrist
    (16, 21),  # right wrist
    (17, 70),  # left pinky tip
    (18, 75),  # right pinky tip
    (19, 67),  # left index tip
    (20, 72),  # right index tip
    (21, 66),  # left thumb tip
    (22, 71),  # right thumb tip
    (23, 1),   # left hip
    (24, 2),   # right hip
    (25, 4),   # left knee
    (26, 5),   # right knee
    (27, 7),   # left ankle
    (28, 8),   # right ankle
    (29, 62),  # left heel
    (30, 65),  # right heel
    (31, 60),  # left big toe / foot index
    (32, 63),  # right big toe / foot index
)


# Real anatomical joint-rotation-magnitude limits (radians), one per SMPL-X
# body_pose joint (21 joints, 0-indexed, standard SMPL/SMPL-X body order --
# see JOINT_NAMES in the diagnostic script this was derived from). This is
# the fix for a REAL, confirmed bug: fit_sequence()'s per-frame warm start
# (initial=previous) plus a generic, uniform, weak pose_prior (2e-4 on the
# WHOLE body_pose vector) let a small per-frame tracking error compound
# monotonically frame-to-frame with nothing to correct it -- on a real 94-
# frame session this ran the left_knee joint's rotation magnitude from
# ~2.39 rad (~137 deg, already near a real limit) at frame 18 to ~3.27 rad
# (~187 deg, anatomically impossible -- a knee cannot hyperextend past
# straight, let alone bend "past straight the other way") by frame 93,
# visibly dragging that leg's mesh vertices into spiky, wrong geometry.
# Limits below are approximate real human range-of-motion figures (hinge
# joints like knees/elbows are tightly bounded and flex in one dominant
# direction; ball joints like hips/shoulders are more permissive; spine
# segments/collars barely rotate individually since the *sum* of several
# segments produces a torso's visible range). Used both as a soft penalty
# during optimization (so the fit is actively discouraged from drifting
# there) and as a hard post-hoc clamp (so an export can never contain an
# impossible pose even if the soft penalty didn't fully converge within
# the iteration budget) -- see _JOINT_LIMIT_WEIGHT and fit()'s clamp below.
JOINT_ROTATION_LIMITS_RAD = np.array(
    [
        2.2, 2.2,        # 0 left_hip, 1 right_hip (ball joint, generous)
        0.6,              # 2 spine1
        2.62, 2.62,       # 3 left_knee, 4 right_knee (hinge, ~150 deg max)
        0.6,              # 5 spine2
        1.05, 1.05,       # 6 left_ankle, 7 right_ankle
        0.6,              # 8 spine3
        0.6, 0.6,         # 9 left_foot, 10 right_foot
        1.0,              # 11 neck
        0.5, 0.5,         # 12 left_collar, 13 right_collar
        1.0,              # 14 head
        2.5, 2.5,         # 15 left_shoulder, 16 right_shoulder (ball joint)
        2.62, 2.62,       # 17 left_elbow, 18 right_elbow (hinge, ~150 deg max)
        1.4, 1.4,         # 19 left_wrist, 20 right_wrist
    ],
    dtype=np.float32,
)
assert JOINT_ROTATION_LIMITS_RAD.shape == (21,)

# Weight for the soft per-joint limit penalty. The existing generic
# pose_prior (2e-4, uniform across all 63 params) demonstrably wasn't
# enough to stop the real drift described above -- this is deliberately
# much stronger, and scoped only to the excess PAST each joint's own real
# limit (a squared-hinge penalty: zero cost inside the limit, quadratic
# cost beyond it), so normal, anatomically real poses are unaffected.
_JOINT_LIMIT_WEIGHT = 0.05

# Consecutive held (undetected) frames after which the next real
# observation is re-acquired from a neutral pose with the first-frame
# iteration budget instead of warm-started from the stale pre-gap pose.
# Two is the smallest gap where the warm start is already more than one
# frame of real motion out of date.
_REACQUIRE_AFTER_HELD_FRAMES = 2


@dataclass(frozen=True)
class SmplxFitResult:
    global_orient: np.ndarray  # (3,) axis-angle
    body_pose: np.ndarray  # (63,) axis-angle for 21 body joints
    betas: np.ndarray  # (num_betas,)
    scale: float
    vertices: np.ndarray  # (10475, 3), pelvis-centered and scaled
    joints: np.ndarray  # (J, 3), pelvis-centered and scaled
    data_loss: float
    total_loss: float


@dataclass(frozen=True)
class CanonicalGaussianSeeds:
    positions: np.ndarray  # (N, 3), one seed per canonical mesh vertex
    rotations: np.ndarray  # (N, 4), xyzw
    scales: np.ndarray  # (N, 3), two tangent axes + thin normal
    colors: np.ndarray  # (N, 3), neutral initialization
    opacities: np.ndarray  # (N,)
    normals: np.ndarray  # (N, 3)
    skinning_weights: np.ndarray  # (N, 55)
    faces: np.ndarray  # (F, 3)


def _prepare_target(pose: dict, device: str):
    import torch

    world = np.asarray(pose["landmarks_world"], dtype=np.float32)
    image = np.asarray(pose["landmarks_image"], dtype=np.float32)
    if world.shape != (33, 3):
        raise ValueError(f"landmarks_world shape {world.shape} != (33, 3)")
    if image.shape != (33, 4):
        raise ValueError(f"landmarks_image shape {image.shape} != (33, 4)")
    if not np.isfinite(world).all() or not np.isfinite(image).all():
        raise ValueError("pose landmarks contain NaN or infinity")

    mp_indices = np.array([pair[0] for pair in MEDIAPIPE_TO_SMPLX_JOINT], dtype=np.int64)
    smplx_indices = np.array([pair[1] for pair in MEDIAPIPE_TO_SMPLX_JOINT], dtype=np.int64)

    # MediaPipe world landmarks are hip-centered with +Y down and its depth
    # sign opposite the SMPL-X convention used here. This is a proper 180°
    # rotation around X, not a reflection.
    converted = world * np.array([1.0, -1.0, -1.0], dtype=np.float32)
    hip_center = 0.5 * (converted[23] + converted[24])
    target = converted[mp_indices] - hip_center

    visibility = np.clip(image[mp_indices, 3], 0.0, 1.0)
    # Keep low-confidence landmarks from becoming numerically irrelevant,
    # while still giving clean torso/limb observations much more influence.
    weights = np.square(visibility).astype(np.float32)
    if float(weights.sum()) < 1e-4:
        raise ValueError("pose has no visible landmarks suitable for SMPL-X fitting")

    return (
        torch.as_tensor(target, device=device),
        torch.as_tensor(weights, device=device),
        torch.as_tensor(smplx_indices, device=device, dtype=torch.long),
    )


class SmplxPoseFitter:
    """Fits body pose, shape, global orientation, and scale to one frame.

    A single instance owns one GPU model and can warm-start successive frames.
    Translation is intentionally omitted because MediaPipe's world landmarks
    are hip-relative; image-space camera fitting belongs in the renderer stage.
    """

    def __init__(
        self,
        gender: Gender = "neutral",
        *,
        device: str | None = None,
        num_betas: int = 10,
    ) -> None:
        import torch

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.num_betas = num_betas
        self.model = load_model(
            gender,
            device=self.device,
            batch_size=1,
            num_betas=num_betas,
        )
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

    def fit(
        self,
        pose: dict,
        *,
        iterations: int = 120,
        learning_rate: float = 0.035,
        initial: SmplxFitResult | None = None,
        optimize_shape: bool = True,
        warm_start_pose: bool = True,
    ) -> SmplxFitResult:
        """Fit one frame.

        `warm_start_pose=False` keeps taking SHAPE (betas, scale) from
        `initial` while starting the POSE from neutral and dropping the
        temporal prior. That combination is what a re-acquisition after a
        tracking dropout needs: the subject's body is still the same body, but
        their pose after an unobserved gap is not usefully predicted by the
        pose from before it. Passing `initial=None` instead would also reset
        betas to zero, and with `optimize_shape=False` they would then stay
        zero -- silently discarding the fitted body shape and reverting to the
        mean SMPL-X body.
        """
        import torch
        import torch.nn.functional as functional

        if iterations < 1:
            raise ValueError("iterations must be at least 1")
        target, weights, joint_indices = _prepare_target(pose, self.device)

        def parameter(value: np.ndarray | None, size: int):
            initial_value = np.zeros(size, dtype=np.float32) if value is None else value
            return torch.nn.Parameter(torch.as_tensor(initial_value, device=self.device).reshape(1, size).clone())

        pose_seed = initial if warm_start_pose else None
        global_orient = parameter(None if pose_seed is None else pose_seed.global_orient, 3)
        body_pose = parameter(None if pose_seed is None else pose_seed.body_pose, 63)
        betas = parameter(None if initial is None else initial.betas, self.num_betas)
        if not optimize_shape:
            betas.requires_grad_(False)
        initial_log_scale = 0.0 if initial is None else float(np.log(max(initial.scale, 1e-6)))
        log_scale = torch.nn.Parameter(torch.tensor([initial_log_scale], device=self.device))

        # `log_scale` is part of the SHAPE solve, not the per-frame motion
        # solve, and is gated exactly like `betas` above.
        #
        # Real, measured bug this fixes: a person's physical size does not
        # change during a clip, but log_scale used to be optimized on every
        # frame while betas was frozen after the first. It is a single scalar
        # multiplying the whole skeleton, and the fit target is MediaPipe's
        # `landmarks_world` (see _prepare_target) -- already metric,
        # hip-centered and depth-independent, so apparent size changes from
        # the subject moving toward or away from the camera are NOT its job
        # (fit_orthographic_camera absorbs those separately, per frame).
        # That left it with nothing to fit but MediaPipe's per-frame
        # world-landmark scale noise, which it tracked 1:1: rigid limb
        # lengths on the real 240-frame ee5882ff04f9 clip breathed 8.7-12.7%
        # over the sequence. Neither existing guard caught it -- scale_prior
        # below pulls toward an absolute log(1.0)=0, not toward the previous
        # frame, and temporal_prior covers global_orient and body_pose only,
        # so nothing coupled scale between consecutive frames. A body that
        # changes size frame to frame also smears the shared canonical
        # texture, since a given surface point lands on a different image
        # pixel purely because the whole body grew.
        if not optimize_shape:
            log_scale.requires_grad_(False)

        parameters = [global_orient, body_pose]
        if optimize_shape:
            parameters.extend([betas, log_scale])
        optimizer = torch.optim.Adam(parameters, lr=learning_rate)

        joint_limits = torch.as_tensor(JOINT_ROTATION_LIMITS_RAD, device=self.device)

        initial_global = None
        initial_body = None
        if pose_seed is not None:
            initial_global = torch.as_tensor(
                pose_seed.global_orient, device=self.device
            ).reshape(1, 3)
            initial_body = torch.as_tensor(
                pose_seed.body_pose, device=self.device
            ).reshape(1, 63)

        last_data = None
        last_total = None
        for _ in range(iterations):
            optimizer.zero_grad(set_to_none=True)
            output = self.model(
                global_orient=global_orient,
                body_pose=body_pose,
                betas=betas,
                return_verts=False,
            )
            centered = output.joints[0] - output.joints[0, 0]
            predicted = centered[joint_indices] * log_scale.exp()
            per_coordinate = functional.smooth_l1_loss(
                predicted, target, beta=0.025, reduction="none"
            )
            data_loss = (per_coordinate * weights[:, None]).sum() / (3.0 * weights.sum())
            pose_prior = 2e-4 * body_pose.square().mean()
            shape_prior = 5e-4 * betas.square().mean()
            scale_prior = 2e-4 * log_scale.square().mean()
            temporal_prior = torch.zeros((), device=self.device)
            if initial_global is not None and initial_body is not None:
                temporal_prior = (
                    1e-3 * (global_orient - initial_global).square().mean()
                    + 5e-4 * (body_pose - initial_body).square().mean()
                )
            # Real anatomical joint-limit penalty (see JOINT_ROTATION_LIMITS_RAD's
            # comment for the confirmed real bug this fixes): zero cost while a
            # joint's rotation magnitude stays within its real range of motion,
            # quadratic cost beyond it -- this is what actually stops the
            # per-frame warm-start drift from compounding into an anatomically
            # impossible pose, which the existing generic pose_prior was too
            # weak (and too uniform across joints) to prevent.
            joint_angles = body_pose.reshape(21, 3)
            joint_magnitudes = torch.linalg.norm(joint_angles, dim=1)
            joint_excess = torch.clamp(joint_magnitudes - joint_limits, min=0.0)
            joint_limit_prior = _JOINT_LIMIT_WEIGHT * joint_excess.square().mean()
            total = data_loss + pose_prior + shape_prior + scale_prior + temporal_prior + joint_limit_prior
            total.backward()
            torch.nn.utils.clip_grad_norm_(parameters, max_norm=10.0)
            optimizer.step()
            with torch.no_grad():
                log_scale.clamp_(np.log(0.55), np.log(1.8))
            last_data = data_loss
            last_total = total

        with torch.no_grad():
            # Hard safety clamp, defense-in-depth alongside the soft
            # joint_limit_prior above: rescale (not truncate a component,
            # which would change the rotation AXIS, not just its magnitude)
            # any joint whose fitted rotation magnitude still exceeds its
            # real anatomical limit after optimization, so the exported
            # pose can never be anatomically impossible even if the soft
            # penalty didn't fully converge within this call's iteration
            # budget (a real risk specifically for tracking_iterations=35,
            # much shorter than the first frame's 120).
            joint_angles = body_pose.reshape(1, 21, 3)
            magnitudes = torch.linalg.norm(joint_angles, dim=2, keepdim=True)
            safe_scale = torch.clamp(joint_limits.reshape(1, 21, 1) / magnitudes.clamp_min(1e-8), max=1.0)
            body_pose.copy_((joint_angles * safe_scale).reshape(1, 63))

            output = self.model(
                global_orient=global_orient,
                body_pose=body_pose,
                betas=betas,
                return_verts=True,
            )
            root = output.joints[:, 0:1]
            fitted_scale = log_scale.exp()
            vertices = (output.vertices - root) * fitted_scale
            joints = (output.joints - root) * fitted_scale

        return SmplxFitResult(
            global_orient=global_orient.detach().cpu().numpy()[0].astype(np.float32),
            body_pose=body_pose.detach().cpu().numpy()[0].astype(np.float32),
            betas=betas.detach().cpu().numpy()[0].astype(np.float32),
            scale=float(fitted_scale.item()),
            vertices=vertices.detach().cpu().numpy()[0].astype(np.float32),
            joints=joints.detach().cpu().numpy()[0].astype(np.float32),
            data_loss=float(last_data.detach().item()),
            total_loss=float(last_total.detach().item()),
        )

    def fit_sequence(
        self,
        poses: list[dict],
        *,
        first_iterations: int = 120,
        tracking_iterations: int = 35,
    ) -> list[SmplxFitResult]:
        """Fit a clip with shared shape and temporally warm-started motion."""
        if not poses:
            raise ValueError("poses must contain at least one frame")
        results: list[SmplxFitResult] = []
        previous = self.fit(poses[0], iterations=first_iterations, optimize_shape=True)
        results.append(previous)
        held = 0
        for pose in poses[1:]:
            if not bool(pose.get("detected", True)):
                # The input is already a held landmark observation. Preserve
                # the whole fitted state rather than introducing fake motion.
                results.append(previous)
                held += 1
                continue
            # After a real tracking dropout, the warm start is stale by however
            # many frames were held, so a short tracking-length solve cannot
            # close the gap and lands somewhere between the old pose and the
            # new observation. Real, measured symptom on the 240-frame
            # ee5882ff04f9 clip, where the dancer walks out of shot near frame
            # 195 and back in a few frames later: the exported geometry held
            # byte-identical through the gap and then jumped 0.298 m in a
            # single frame -- a lone ~9.5-sigma outlier against that clip's own
            # frame-to-frame displacement distribution. Re-acquire from neutral
            # pose with the first-frame iteration budget instead, keeping the
            # already-solved body shape (see fit()'s warm_start_pose docstring
            # for why initial must still be passed here).
            reacquire = held >= _REACQUIRE_AFTER_HELD_FRAMES
            previous = self.fit(
                pose,
                iterations=first_iterations if reacquire else tracking_iterations,
                initial=previous,
                optimize_shape=False,
                warm_start_pose=not reacquire,
            )
            held = 0
            results.append(previous)
        return results


def _vertex_normals_and_spacing(vertices: np.ndarray, faces: np.ndarray):
    triangle = vertices[faces]
    face_normals = np.cross(
        triangle[:, 1] - triangle[:, 0], triangle[:, 2] - triangle[:, 0], axis=1
    )
    normals = np.zeros_like(vertices, dtype=np.float64)
    for corner in range(3):
        np.add.at(normals, faces[:, corner], face_normals)
    lengths = np.stack(
        [
            np.linalg.norm(triangle[:, 1] - triangle[:, 0], axis=1),
            np.linalg.norm(triangle[:, 2] - triangle[:, 1], axis=1),
            np.linalg.norm(triangle[:, 0] - triangle[:, 2], axis=1),
        ],
        axis=1,
    )
    spacing_sum = np.zeros(vertices.shape[0], dtype=np.float64)
    spacing_count = np.zeros(vertices.shape[0], dtype=np.float64)
    for corner in range(3):
        adjacent = 0.5 * (lengths[:, corner] + lengths[:, (corner - 1) % 3])
        np.add.at(spacing_sum, faces[:, corner], adjacent)
        np.add.at(spacing_count, faces[:, corner], 1.0)
    normal_length = np.linalg.norm(normals, axis=1, keepdims=True)
    normals /= np.maximum(normal_length, 1e-12)
    spacing = spacing_sum / np.maximum(spacing_count, 1.0)
    return normals.astype(np.float32), spacing.astype(np.float32)


def build_canonical_seeds(
    model,
    *,
    tangent_std_fraction: float = 0.55,
    normal_std_fraction: float = 0.18,
) -> CanonicalGaussianSeeds:
    """Create one valid, mesh-attached anisotropic Gaussian per vertex."""
    import torch

    if tangent_std_fraction <= 0.0 or not 0.0 < normal_std_fraction < 1.0:
        raise ValueError("canonical Gaussian scale fractions are invalid")
    with torch.no_grad():
        output = model(return_verts=True)
        root = output.joints[:, 0:1]
        vertices = (output.vertices - root).detach().cpu().numpy()[0].astype(np.float32)

    faces = np.asarray(model.faces, dtype=np.int32)
    normals, spacing = _vertex_normals_and_spacing(vertices, faces)

    reference = np.zeros_like(normals)
    reference[:, 0] = 1.0
    use_y = np.abs(normals[:, 0]) > 0.9
    reference[use_y] = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    tangent0 = np.cross(reference, normals, axis=1)
    tangent0 /= np.maximum(np.linalg.norm(tangent0, axis=1, keepdims=True), 1e-12)
    tangent1 = np.cross(normals, tangent0, axis=1)
    matrices = np.stack([tangent0, tangent1, normals], axis=2)
    rotations = Rotation.from_matrix(matrices).as_quat().astype(np.float32)

    tangent_scale = np.maximum(spacing * tangent_std_fraction, 1e-5)
    scales = np.stack(
        [tangent_scale, tangent_scale, tangent_scale * normal_std_fraction], axis=1
    ).astype(np.float32)
    colors = np.full((vertices.shape[0], 3), 0.5, dtype=np.float32)
    opacities = np.full(vertices.shape[0], 0.1, dtype=np.float32)
    skinning_weights = model.lbs_weights.detach().cpu().numpy().astype(np.float32)

    return CanonicalGaussianSeeds(
        positions=vertices,
        rotations=rotations,
        scales=scales,
        colors=colors,
        opacities=opacities,
        normals=normals,
        skinning_weights=skinning_weights,
        faces=faces,
    )


def fit_affine_image_camera(fitted_joints: np.ndarray, pose: dict) -> np.ndarray:
    """Fit a weighted 3D-to-normalized-image affine camera (4x2 matrix)."""
    image = np.asarray(pose["landmarks_image"], dtype=np.float32)
    mp_indices = np.array([pair[0] for pair in MEDIAPIPE_TO_SMPLX_JOINT], dtype=np.int64)
    smplx_indices = np.array([pair[1] for pair in MEDIAPIPE_TO_SMPLX_JOINT], dtype=np.int64)
    points = np.concatenate(
        [
            fitted_joints[smplx_indices],
            np.ones((len(smplx_indices), 1), dtype=np.float32),
        ],
        axis=1,
    )
    targets = image[mp_indices, :2]
    weights = np.clip(image[mp_indices, 3], 0.0, 1.0)[:, None]
    if float(weights.sum()) < 1e-4:
        raise ValueError("pose has no visible landmarks for image-camera fitting")
    root_weights = np.sqrt(weights)
    camera, *_ = np.linalg.lstsq(
        points * root_weights, targets * root_weights, rcond=None
    )
    return camera.astype(np.float32)


def fitted_frame_splats(
    frame_path,
    pose: dict,
    fitted: SmplxFitResult,
    model,
    *,
    mask: np.ndarray | None = None,
):
    """Turn one fitted SMPL-X mesh into source-colored mesh splats.

    This deterministic bridge validates canonical geometry in the existing
    viewer. It is not the later differentiable photometric optimizer and
    cannot infer texture hidden from the source camera.
    """
    from pathlib import Path

    from PIL import Image

    from app.workers.gaussian_avatar import FrameSplats

    vertices = fitted.vertices
    faces = np.asarray(model.faces, dtype=np.int32)
    normals, spacing = _vertex_normals_and_spacing(vertices, faces)
    reference = np.zeros_like(normals)
    reference[:, 0] = 1.0
    use_y = np.abs(normals[:, 0]) > 0.9
    reference[use_y] = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    tangent0 = np.cross(reference, normals, axis=1)
    tangent0 /= np.maximum(np.linalg.norm(tangent0, axis=1, keepdims=True), 1e-12)
    tangent1 = np.cross(normals, tangent0, axis=1)
    rotations = Rotation.from_matrix(
        np.stack([tangent0, tangent1, normals], axis=2)
    ).as_quat().astype(np.float32)
    tangent_scale = np.maximum(spacing * 0.55, 1e-5)
    scales = np.stack(
        [tangent_scale, tangent_scale, tangent_scale * 0.18], axis=1
    ).astype(np.float32)

    with Image.open(Path(frame_path)) as image_file:
        rgb = np.asarray(image_file.convert("RGB"), dtype=np.float32) / 255.0
    height, width = rgb.shape[:2]
    camera = fit_affine_image_camera(fitted.joints, pose)
    homogeneous = np.concatenate(
        [vertices, np.ones((vertices.shape[0], 1), dtype=np.float32)], axis=1
    )
    uv = homogeneous @ camera
    x = np.rint(uv[:, 0] * width).astype(np.int32)
    y = np.rint(uv[:, 1] * height).astype(np.int32)
    inside = (x >= 0) & (x < width) & (y >= 0) & (y < height)
    x_safe = np.clip(x, 0, width - 1)
    y_safe = np.clip(y, 0, height - 1)
    colors = rgb[y_safe, x_safe].astype(np.float32)
    opacities = inside.astype(np.float32) * 0.95
    if mask is not None:
        alpha = np.asarray(mask, dtype=np.float32)
        if alpha.shape != (height, width):
            alpha = np.asarray(
                Image.fromarray(
                    np.clip(alpha * 255.0, 0, 255).astype(np.uint8)
                ).resize((width, height)),
                dtype=np.float32,
            ) / 255.0
        opacities *= np.clip(alpha[y_safe, x_safe], 0.0, 1.0)

    viewer_positions = vertices.copy()
    viewer_positions[:, 1] -= float(viewer_positions[:, 1].min())
    return FrameSplats(
        positions=viewer_positions.astype(np.float32),
        colors=colors,
        rotations=rotations,
        scales=scales,
        opacities=opacities.astype(np.float32),
    )
