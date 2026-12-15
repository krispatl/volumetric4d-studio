"""Stage B slot: monocular -> multiview-consistent video synthesis.

This is the piece 4DAnyone (arXiv 2608.20335) solves with a diffusion model,
and it's also satisfiable today by other released multiview/4D diffusion
models (SV3D/SV4D-class). Those models need more VRAM than fits alongside
the rest of this pipeline on an 8GB card, so this stage is a pluggable,
optional pre-step to reconstruction rather than something Stage A depends on.

Swap `NoopMultiviewSynthesizer` for a real implementation (local if VRAM
allows, or a thin client that calls a rented cloud GPU) without touching
the orchestrator — it only depends on this ABC.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path


@dataclass
class SynthesizedViews:
    """Output of a multiview synthesis pass: extra pseudo-camera videos."""
    view_video_paths: list[Path]
    camera_params: list[dict]  # per-view intrinsics/extrinsics, synthesized or assumed


class MultiviewSynthesizer(ABC):
    @abstractmethod
    async def synthesize(self, source_video: Path, num_views: int = 8) -> SynthesizedViews:
        """Given one monocular clip, produce `num_views` additional consistent views."""
        raise NotImplementedError


class NoopMultiviewSynthesizer(MultiviewSynthesizer):
    """Default: no extra views. Stage A reconstructs from the single source view only.

    This keeps the pipeline fully local/runnable today. Quality upgrade path:
    implement a real synthesizer (SV3D/SV4D now, or 4DAnyone once released)
    and point the orchestrator at it via config — no other code changes needed.
    """

    async def synthesize(self, source_video: Path, num_views: int = 8) -> SynthesizedViews:
        return SynthesizedViews(view_video_paths=[], camera_params=[])


def get_synthesizer() -> MultiviewSynthesizer:
    # Single seam for swapping implementations later (env var / config driven).
    return NoopMultiviewSynthesizer()
