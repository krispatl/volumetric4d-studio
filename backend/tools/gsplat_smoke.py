"""Compile and exercise gsplat's CUDA forward/backward rasterizer kernels."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

import torch

from app.workers.gsplat_runtime import get_rasterization


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this smoke test")
    rasterization = get_rasterization()
    device = torch.device("cuda")
    torch.sparse.check_sparse_tensor_invariants.enable()
    torch.cuda.reset_peak_memory_stats()
    means = torch.tensor(
        [[-0.15, 0.0, 2.0], [0.15, 0.0, 2.0], [0.0, 0.18, 2.15]],
        device=device,
        dtype=torch.float32,
        requires_grad=True,
    )
    # gsplat uses scalar-first (wxyz) quaternions.
    quats = torch.tensor(
        [[1.0, 0.0, 0.0, 0.0]] * 3,
        device=device,
        dtype=torch.float32,
        requires_grad=True,
    )
    scales = torch.full((3, 3), 0.08, device=device, requires_grad=True)
    opacities = torch.full((3,), 0.8, device=device, requires_grad=True)
    colors = torch.tensor(
        [[1.0, 0.1, 0.1], [0.1, 1.0, 0.1], [0.1, 0.1, 1.0]],
        device=device,
        requires_grad=True,
    )
    viewmats = torch.eye(4, device=device)[None]
    intrinsics = torch.tensor(
        [[[100.0, 0.0, 64.0], [0.0, 100.0, 64.0], [0.0, 0.0, 1.0]]],
        device=device,
    )

    started = time.perf_counter()
    renders, alphas, metadata = rasterization(
        means,
        quats,
        scales,
        opacities,
        colors,
        viewmats,
        intrinsics,
        width=128,
        height=128,
        packed=True,
        sparse_grad=True,
        rasterize_mode="antialiased",
    )
    loss = renders.square().mean() + alphas.square().mean()
    loss.backward()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started

    for name, tensor in {
        "renders": renders,
        "alphas": alphas,
        "means_grad": means.grad,
        "quats_grad": quats.grad,
        "scales_grad": scales.grad,
        "opacities_grad": opacities.grad,
        "colors_grad": colors.grad,
    }.items():
        finite_values = tensor.coalesce().values() if tensor is not None and tensor.is_sparse else tensor
        if finite_values is None or not torch.isfinite(finite_values).all():
            raise RuntimeError(f"{name} is missing or non-finite")

    print(
        json.dumps(
            {
                "torch": torch.__version__,
                "cuda_runtime": torch.version.cuda,
                "device": torch.cuda.get_device_name(),
                "capability": list(torch.cuda.get_device_capability()),
                "render_shape": list(renders.shape),
                "alpha_shape": list(alphas.shape),
                "intersections": int(metadata["flatten_ids"].numel()),
                "loss": float(loss.item()),
                "seconds_including_jit": elapsed,
                "peak_allocated_mb": torch.cuda.max_memory_allocated() / (1024**2),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
