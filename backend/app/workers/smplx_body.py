"""Licensed SMPL-X asset discovery and model loading.

The open-source ``smplx`` Python package does not contain body-model
parameters. Users must register at https://smpl-x.is.tue.mpg.de, accept the
applicable license, and download the assets themselves. This module never
downloads, bundles, or silently substitutes those files.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

Gender = Literal["neutral", "female", "male"]

_BACKEND_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_ROOT = _BACKEND_ROOT / "models"


def model_root() -> Path:
    """Return the configured root containing the ``smplx`` subdirectory."""
    configured = os.environ.get("SMPLX_MODEL_ROOT")
    return Path(configured).expanduser().resolve() if configured else DEFAULT_MODEL_ROOT


def model_asset_path(gender: Gender = "neutral") -> Path:
    """Resolve an installed SMPL-X asset, preferring the modern NPZ file."""
    normalized = gender.lower()
    if normalized not in {"neutral", "female", "male"}:
        raise ValueError(f"unsupported SMPL-X gender {gender!r}")

    root = model_root()
    folder = root / "smplx"
    stem = f"SMPLX_{normalized.upper()}"
    # Official downloads have shipped both the documented subdirectory
    # layout and flat, year-suffixed filenames such as
    # SMPLX_NEUTRAL_2020.npz. Support both without copying licensed assets.
    candidates = (
        folder / f"{stem}.npz",
        folder / f"{stem}_2020.npz",
        folder / f"{stem}.pkl",
        root / f"{stem}.npz",
        root / f"{stem}_2020.npz",
        root / f"{stem}.pkl",
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate

    expected = " or ".join(str(path) for path in candidates)
    raise FileNotFoundError(
        "SMPL-X model parameters are not installed. Register and accept the "
        "license at https://smpl-x.is.tue.mpg.de, download the model files, "
        f"and place {stem}.npz under {folder}. Expected {expected}. "
        "You may override the models root with SMPLX_MODEL_ROOT."
    )


def load_model(
    gender: Gender = "neutral",
    *,
    device: str | None = None,
    batch_size: int = 1,
    num_betas: int = 10,
    num_expression_coeffs: int = 10,
):
    """Load an official SMPL-X model and move it to the selected device."""
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")

    import smplx
    import torch

    asset = model_asset_path(gender)
    selected_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = smplx.SMPLX(
        str(asset),
        gender=gender,
        ext=asset.suffix.lstrip("."),
        batch_size=batch_size,
        num_betas=num_betas,
        num_expression_coeffs=num_expression_coeffs,
        use_pca=False,
    )
    return model.to(selected_device).eval()
