"""Native 4D Gaussians, parameterized by their conditional distribution.

For dt=t-mu_t, x|t ~ N(mu_x + velocity*dt, R diag(scale**2) R.T).
The temporal marginal multiplies opacity by exp(-0.5*(dt/sigma_t)**2).
This describes a full positive-definite 4x4 covariance:
 [[C + sigma_t**2 vv.T, sigma_t**2 v], [sigma_t**2 v.T, sigma_t**2]].
It is a native space-time Gaussian, without storing a cloud for each frame.
Quaternion order is xyzw on disk; gsplat expects wxyz.
"""
from __future__ import annotations

import math
import struct
from pathlib import Path

import numpy as np
import torch
from torch import nn

MAGIC = b"V4DGS001"
HEADER = struct.Struct("<8sIIIIff")
STRIDE = 28
FORMAT = "volumetric4d.spacetime.v1"
C0 = 0.28209479177387814
C1 = 0.4886025119029199
MAX_POINTS = 1_200_000


def validate_rows(rows: np.ndarray) -> None:
    if rows.ndim != 2 or rows.shape[1] != STRIDE or not 0 < len(rows) <= MAX_POINTS:
        raise ValueError(f"4DGS rows must have shape (N, 28), 1 <= N <= {MAX_POINTS}")
    if not np.isfinite(rows).all():
        raise ValueError("4DGS data contains NaN or infinity")
    if (rows[:, 10:13] <= 0).any() or (rows[:, 27] <= 0).any():
        raise ValueError("spatial and temporal scales must be positive")
    if not np.allclose(np.linalg.norm(rows[:, 6:10], axis=1), 1, atol=1e-3):
        raise ValueError("4DGS rotations must be unit quaternions")
    if (rows[:, 25] < 0).any() or (rows[:, 25] > 1).any():
        raise ValueError("4DGS opacity must be in [0, 1]")


def evaluate_rows(rows: np.ndarray, time: float, camera_position=None):
    """CPU reference shared by export tests and arbitrary-time inspection."""
    dt = np.float32(time) - rows[:, 26]
    positions = rows[:, :3] + rows[:, 3:6] * dt[:, None]
    alpha = rows[:, 25] * np.exp(-0.5 * (dt / rows[:, 27]) ** 2)
    colors = rows[:, 13:16].copy()
    if camera_position is not None:
        directions = positions - np.asarray(camera_position)
        directions /= np.maximum(np.linalg.norm(directions, axis=1, keepdims=True), 1e-8)
        basis = C1 * directions[:, [1, 2, 0]] * np.array([-1, 1, -1])
        colors += np.einsum("ni,nij->nj", basis, rows[:, 16:25].reshape(-1, 3, 3))
    return positions, np.maximum(colors, 0), alpha


class SpacetimeModel(nn.Module):
    def __init__(self, rows: np.ndarray, device="cpu"):
        super().__init__()
        validate_rows(rows)
        data = torch.as_tensor(rows, dtype=torch.float32, device=device)
        self.means = nn.Parameter(data[:, :3].clone())
        self.velocities = nn.Parameter(data[:, 3:6].clone())
        self.quaternions = nn.Parameter(data[:, 6:10].clone())
        self.log_scales = nn.Parameter(data[:, 10:13].log())
        self.colors = nn.Parameter(data[:, 13:16].clone())
        self.sh_rest = nn.Parameter(data[:, 16:25].reshape(-1, 3, 3).clone())
        self.opacity_logits = nn.Parameter(torch.logit(data[:, 25].clamp(1e-4, 1-1e-4)))
        self.time_centers = nn.Parameter(data[:, 26].clone())
        self.log_time_scales = nn.Parameter(data[:, 27].log())

    def at(self, time):
        dt = time - self.time_centers
        positions = self.means + dt[:, None] * self.velocities
        marginal = torch.exp(-0.5 * (dt / self.log_time_scales.exp()).square())
        return positions, self.opacity_logits.sigmoid() * marginal

    def render(self, rasterization, time, viewmat, intrinsics, width, height,
               camera_model="ortho", sh_degree=1, *, absgrad=False, return_info=False):
        positions, opacities = self.at(time)
        quats = torch.nn.functional.normalize(self.quaternions, dim=-1)[:, [3, 0, 1, 2]]
        sh = torch.cat([((self.colors - 0.5) / C0)[:, None, :], self.sh_rest], dim=1)
        result = rasterization(
            positions, quats, self.log_scales.exp(), opacities, sh,
            viewmat[None], intrinsics[None], width=width, height=height,
            sh_degree=sh_degree, packed=True, sparse_grad=False,
            rasterize_mode="antialiased", camera_model=camera_model, absgrad=absgrad,
        )
        return result if return_info else result[:2]

    def rows(self) -> np.ndarray:
        with torch.no_grad():
            values = torch.cat([
                self.means, self.velocities,
                torch.nn.functional.normalize(self.quaternions, dim=-1),
                self.log_scales.exp(), self.colors, self.sh_rest.flatten(1),
                self.opacity_logits.sigmoid()[:, None], self.time_centers[:, None],
                self.log_time_scales.exp()[:, None],
            ], dim=1).cpu().numpy()
        validate_rows(values)
        return values.astype("<f4")


def save_model(path: Path, rows: np.ndarray, fps: float, duration: float) -> dict:
    validate_rows(rows)
    if not math.isfinite(fps) or not 0 < fps <= 240 or not math.isfinite(duration) or duration <= 0:
        raise ValueError("invalid 4DGS fps or duration")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        stream.write(HEADER.pack(MAGIC, 1, len(rows), 1, STRIDE, fps, duration))
        stream.write(np.asarray(rows, dtype="<f4").tobytes())
    temporary.replace(path)
    manifest = {
        "format": FORMAT, "point_count": len(rows), "fps": fps,
        "duration_seconds": duration, "frame_count": max(1, round(duration * fps) + 1),
        "header_bytes": HEADER.size, "floats_per_primitive": STRIDE,
        "sh_degree": 1, "model_file": path.name, "byte_length": path.stat().st_size,
        "time_unit": "seconds", "quaternion_order": "xyzw",
    }
    return manifest


def load_model(path: Path):
    with path.open("rb") as stream:
        header = stream.read(HEADER.size)
        if len(header) != HEADER.size:
            raise ValueError("truncated 4DGS header")
        magic, version, count, degree, stride, fps, duration = HEADER.unpack(header)
        if (magic, version, degree, stride) != (MAGIC, 1, 1, STRIDE) or not 0 < count <= MAX_POINTS:
            raise ValueError("unsupported or invalid 4DGS header")
        if not math.isfinite(fps) or not 0 < fps <= 240 or not math.isfinite(duration) or duration <= 0:
            raise ValueError("invalid 4DGS timing")
        expected = count * STRIDE * 4
        if path.stat().st_size != HEADER.size + expected:
            raise ValueError("4DGS file size does not match header")
        rows = np.frombuffer(stream.read(expected), dtype="<f4").reshape(count, STRIDE).copy()
    validate_rows(rows)
    return rows, fps, duration
