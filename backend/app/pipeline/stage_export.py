"""Stage 3: bake fitted frames into a portable binary export the frontend
viewer can load.

Format: "volumetric4d.frames.v3-bin" -- a small `manifest.json` (plain JSON,
still fine to gzip) plus a separate raw binary blob `frames.bin` (served
uncompressed). This replaces the old all-JSON "volumetric4d.frames.v2"
export (every float written out as fixed-decimal ASCII text) because at the
Dense Per-Pixel Splatting pass's point density (~16,000 points x 240 frames)
that JSON file measured 368MB on disk, and Starlette's GZipMiddleware took a
real measured 26.9s (compresslevel=9) to compress it on every single
request before the response even started -- on top of the browser then
needing to JSON.parse() a 368MB string. See
research/REAL_INTEGRATION_LOG.md's "Dense Per-Pixel Splatting" and "Binary
Export -- Backend" sections for the exact numbers this fix responds to.

Writing raw little-endian float32 bytes directly (`ndarray.astype('<f4')
.tobytes()`) means the server never text-formats a single number, and the
browser never JSON.parses one either -- it builds a `Float32Array` VIEW
straight into the fetched `ArrayBuffer`.

Byte layout (locked contract both the backend and frontend agents
implemented against, in parallel, without seeing each other's code):

manifest.json::

    {
      "format": "volumetric4d.frames.v3-bin",
      "frame_count": <int F>,
      "fps": <int>,
      "point_count": <int N>,
      "header_bytes": 24,
      "frame_stride_bytes": <int, = N*(3+3+4+3+1)*4>,
      "field_order": ["positions", "colors", "rotations", "scales", "opacities"],
      "field_components": [3, 3, 4, 3, 1]
    }

frames.bin::

    bytes  0- 7: ASCII magic "V4DSPLT1"
    bytes  8-11: uint32 LE frame_count   (must equal manifest's frame_count)
    bytes 12-15: uint32 LE fps
    bytes 16-19: uint32 LE point_count (N)
    bytes 20-23: uint32 LE reserved (0)
    then exactly frame_count blocks back-to-back, each frame_stride_bytes
    long: positions (N*3 f32) + colors (N*3 f32) + rotations (N*4 f32)
    + scales (N*3 f32) + opacities (N*1 f32), all little-endian, in that
    field order -- matching field_order/field_components above exactly.

Older "volumetric4d.frames.v1"/"volumetric4d.frames.v2" session exports
already on disk (`export/frames.json`) are left completely untouched by
this module -- not migrated, not deleted, not even read.
"""
from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Awaitable, Callable

import numpy as np

from app.workers.gaussian_avatar import FrameSplats

ProgressCB = Callable[[float, str], Awaitable[None]]

FORMAT_NAME = "volumetric4d.frames.v3-bin"
MAGIC = b"V4DSPLT1"  # exactly 8 ASCII bytes
HEADER_BYTES = 24
FIELD_ORDER = ["positions", "colors", "rotations", "scales", "opacities"]
FIELD_COMPONENTS = [3, 3, 4, 3, 1]  # components per point, index-aligned with FIELD_ORDER
_BYTES_PER_FLOAT32 = 4


def _frame_stride_bytes(point_count: int) -> int:
    """N*(3+3+4+3+1)*4 -- one frame block's exact byte length, per the
    locked contract. Kept as one function so the manifest's advertised
    stride and the writer's actual stride can never drift apart."""
    return point_count * sum(FIELD_COMPONENTS) * _BYTES_PER_FLOAT32


async def run(frames: list[FrameSplats], export_dir: Path, fps: int, on_progress: ProgressCB) -> Path:
    frame_count = len(frames)
    if frame_count == 0:
        # Fail loudly instead of silently writing a degenerate 0-frame
        # export that main.py/orchestrator.py would otherwise happily mark
        # the session "complete" for. Raised before touching the
        # filesystem at all -- see REAL_INTEGRATION_LOG.md's "Code Review
        # Fixes" section for the reasoning (this propagates up through
        # orchestrator.py's existing try/except, which marks the session
        # "error" on any exception).
        raise RuntimeError(
            "stage_export.run() received an empty frames list (frame_count == 0); "
            "refusing to write a degenerate export"
        )

    if not isinstance(fps, int) or isinstance(fps, bool) or not 1 <= fps <= 240:
        raise ValueError(f"fps must be an integer in 1..240, got {fps!r}")

    point_count = int(frames[0].positions.shape[0])
    expected_shapes = {
        "positions": (point_count, 3),
        "colors": (point_count, 3),
        "rotations": (point_count, 4),
        "scales": (point_count, 3),
        "opacities": (point_count,),
    }
    for frame_index, frame in enumerate(frames):
        for field_name, expected_shape in expected_shapes.items():
            arr = np.asarray(getattr(frame, field_name))
            if arr.shape != expected_shape:
                raise ValueError(
                    f"frame[{frame_index}].{field_name} shape {arr.shape} != {expected_shape}"
                )
            if not np.isfinite(arr).all():
                raise ValueError(f"frame[{frame_index}].{field_name} contains NaN or infinity")
        if np.any(frames[frame_index].scales <= 0.0):
            raise ValueError(f"frame[{frame_index}].scales must all be positive")
        if np.any((frames[frame_index].colors < 0.0) | (frames[frame_index].colors > 1.0)):
            raise ValueError(f"frame[{frame_index}].colors must be in [0, 1]")
        if np.any((frames[frame_index].opacities < 0.0) | (frames[frame_index].opacities > 1.0)):
            raise ValueError(f"frame[{frame_index}].opacities must be in [0, 1]")
        quaternion_norms = np.linalg.norm(frames[frame_index].rotations, axis=1)
        if not np.allclose(quaternion_norms, 1.0, atol=1e-3):
            raise ValueError(f"frame[{frame_index}].rotations must be unit quaternions")

    export_dir.mkdir(parents=True, exist_ok=True)
    stride = _frame_stride_bytes(point_count)

    header = struct.pack("<8sIIII", MAGIC, frame_count, fps, point_count, 0)
    assert len(header) == HEADER_BYTES

    bin_path = export_dir / "frames.bin"
    with open(bin_path, "wb") as fh:
        fh.write(header)
        for f in frames:
            # Raw little-endian float32 bytes, no text formatting of any
            # number at all -- this is the entire point of this format.
            # field_order is followed exactly (positions, colors,
            # rotations, scales, opacities) to match the manifest.
            for field_name in FIELD_ORDER:
                arr = getattr(f, field_name)
                fh.write(np.ascontiguousarray(arr, dtype="<f4").tobytes())

    manifest_path = export_dir / "manifest.json"
    # Small and plain JSON on purpose -- this file stays gzip-eligible;
    # only frames.bin needs to skip compression.
    manifest_text = (
        "{"
        f'"format":"{FORMAT_NAME}",'
        f'"frame_count":{frame_count},'
        f'"fps":{fps},'
        f'"point_count":{point_count},'
        f'"header_bytes":{HEADER_BYTES},'
        f'"frame_stride_bytes":{stride},'
        f'"field_order":{json.dumps(FIELD_ORDER)},'
        f'"field_components":{json.dumps(FIELD_COMPONENTS)}'
        "}"
    )
    manifest_path.write_text(manifest_text)

    # Sanity self-check before returning -- a round-trip parse of the
    # manifest plus a real on-disk size check, so a layout/writer bug fails
    # loudly here instead of silently shipping a corrupt export.
    with open(manifest_path) as mh:
        check = json.load(mh)
    # Explicit exceptions, not bare `assert` -- `python -O` strips asserts
    # entirely, which would silently disable every one of these self-checks.
    if not (check["format"] == FORMAT_NAME):
        raise RuntimeError(
            f"manifest round-trip check failed: format mismatch "
            f"(wrote {FORMAT_NAME!r}, read back {check['format']!r})"
        )
    if not (check["point_count"] == point_count):
        raise RuntimeError(
            f"manifest round-trip check failed: point_count mismatch "
            f"(wrote {point_count}, read back {check['point_count']})"
        )
    if not (check["frame_count"] == frame_count):
        raise RuntimeError(
            f"manifest round-trip check failed: frame_count mismatch "
            f"(wrote {frame_count}, read back {check['frame_count']})"
        )
    if not (check["frame_stride_bytes"] == stride):
        raise RuntimeError(
            f"manifest round-trip check failed: frame_stride_bytes mismatch "
            f"(wrote {stride}, read back {check['frame_stride_bytes']})"
        )
    expected_size = HEADER_BYTES + frame_count * stride
    actual_size = bin_path.stat().st_size
    if not (actual_size == expected_size):
        raise RuntimeError(f"frames.bin size mismatch: {actual_size} != {expected_size}")

    await on_progress(0.98, "Export written")
    return bin_path
