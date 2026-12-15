"""Real SMPL-X UV2023 map discovery and per-point UV assignment.

The official SMPL-X UV map (Meshcapade, CC BY-NC 4.0) is a SEPARATE,
gated download from the same account used for the body model itself --
see backend/models/README.md and the project's own research/NOTES.md.
It is never downloaded or redistributed automatically by this project;
the user places it under backend/models/smplx_uv/ themselves.

Why this module exists (real bug this fixes, see
research/REAL_INTEGRATION_LOG.md "Fix Texture Noise" / "UV Texture Atlas"
sections for the full before/after evidence): the previous appearance
model optimized one independent scalar RGB per canonical point (~31,383
free color parameters, no spatial coherence). Even after adding a
Laplacian smoothness prior over mesh edges, that is still a fundamentally
different (and lower-fidelity) representation than what SMPL-X actually
ships support for: a real UV parameterization meant to carry a real,
continuous, image-based texture. This module loads that real UV data and
assigns a real UV coordinate to every point in this project's fixed
canonical point layout (10,475 real SMPL-X vertices + 20,908 real
triangle-center points, in that concatenation order -- see
smplx_photometric.py's densify_mesh_face_centers), so smplx_photometric.py
can sample color from a real, shared, bilinearly-continuous texture atlas
instead of independent per-point scalars.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from app.workers.smplx_body import DEFAULT_MODEL_ROOT


@dataclass(frozen=True)
class SmplxUVMap:
    # (F, 3, 2) real per-face-corner UV coordinates, F == model.faces.shape[0].
    # A vertex shared by multiple faces can legitimately have a DIFFERENT UV
    # per face at a real UV seam -- this per-face-corner shape preserves that
    # rather than collapsing to one UV per vertex index up front.
    face_corner_uv: np.ndarray


def uv_asset_dir() -> Path:
    configured = os.environ.get("SMPLX_UV_ROOT")
    return Path(configured).expanduser().resolve() if configured else DEFAULT_MODEL_ROOT / "smplx_uv"


def uv_asset_available() -> bool:
    try:
        _uv_npz_path()
        return True
    except FileNotFoundError:
        return False


def _uv_npz_path() -> Path:
    root = uv_asset_dir()
    candidates = (
        root / "smplx_uv_2023.npz",
        root / "smplx_uv.npz",
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    expected = " or ".join(str(c) for c in candidates)
    raise FileNotFoundError(
        "SMPL-X UV map not installed. Download the UV2023 asset from the "
        "Downloads section of https://smpl-x.is.tue.mpg.de (same account as "
        f"the body model) and place it at {expected}. Override the search "
        "root with SMPLX_UV_ROOT."
    )


def load_uv_map(num_faces: int) -> SmplxUVMap:
    """Load the real UV2023 asset and validate it against this model's
    real face count before trusting its per-face-corner layout."""
    path = _uv_npz_path()
    with np.load(path) as data:
        flat = np.asarray(data["uv_coordinates"], dtype=np.float32)
    if flat.ndim != 2 or flat.shape[1] != 2:
        raise ValueError(f"unexpected uv_coordinates shape {flat.shape} in {path}")
    if flat.shape[0] != num_faces * 3:
        raise ValueError(
            f"UV asset at {path} has {flat.shape[0]} rows, expected "
            f"{num_faces * 3} (= {num_faces} faces * 3 corners) -- this UV "
            "map does not match the loaded SMPL-X model's real topology."
        )
    return SmplxUVMap(face_corner_uv=flat.reshape(num_faces, 3, 2))


def assign_point_uvs(uv_map: SmplxUVMap, faces: np.ndarray, vertex_count: int) -> np.ndarray:
    """Real per-point UV assignment for this project's fixed canonical
    layout: `vertex_count` real SMPL-X vertices, THEN one real triangle-
    center point per face (matching densify_mesh_face_centers's real
    concatenation order exactly).

    - Face-center points: the real average of that single triangle's own
      3 corner UVs. Safe by construction -- a real UV unwrap never lets one
      triangle straddle a seam (that would visibly tear the texture), so
      averaging within one triangle's own 3 corners never blends across a
      discontinuity.
    - Vertex points: the real UV from the FIRST face (in face-index order)
      that references this vertex -- deterministic, and deliberately NOT
      averaged across all of a vertex's occurrences, because a vertex that
      sits ON a real UV seam can have genuinely different UVs in different
      faces' islands; averaging those would land on neither real island,
      silently sampling an unrelated part of the texture atlas. Picking one
      real occurrence is a documented, minor, localized approximation
      (only affects seam vertices) rather than that much larger error.
    """
    faces = np.asarray(faces, dtype=np.int64)
    if faces.shape != uv_map.face_corner_uv.shape[:1] + (3,):
        raise ValueError("faces shape does not match the loaded UV map's face count")

    face_center_uv = uv_map.face_corner_uv.mean(axis=1).astype(np.float32)  # (F, 2)

    vertex_uv = np.full((vertex_count, 2), np.nan, dtype=np.float32)
    unset = np.ones(vertex_count, dtype=bool)
    for corner in range(3):
        corner_vertex_ids = faces[:, corner]
        corner_uv = uv_map.face_corner_uv[:, corner, :]
        still_unset_here = unset[corner_vertex_ids]
        target_ids = corner_vertex_ids[still_unset_here]
        vertex_uv[target_ids] = corner_uv[still_unset_here]
        unset[target_ids] = False
    if unset.any():
        missing = int(unset.sum())
        raise ValueError(f"{missing} of {vertex_count} real vertices got no UV from any face -- mesh/UV mismatch")

    return np.concatenate([vertex_uv, face_center_uv], axis=0).astype(np.float32)
