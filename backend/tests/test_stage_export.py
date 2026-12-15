import asyncio
import tempfile
import unittest
from pathlib import Path

import numpy as np

from app.pipeline import stage_export
from app.workers.gaussian_avatar import FrameSplats


async def _progress(_value: float, _message: str) -> None:
    return None


def _frame(point_count: int = 2) -> FrameSplats:
    return FrameSplats(
        positions=np.zeros((point_count, 3), dtype=np.float32),
        colors=np.full((point_count, 3), 0.5, dtype=np.float32),
        rotations=np.tile(np.array([0, 0, 0, 1], dtype=np.float32), (point_count, 1)),
        scales=np.full((point_count, 3), 0.01, dtype=np.float32),
        opacities=np.full(point_count, 0.8, dtype=np.float32),
    )


class ExportValidationTests(unittest.TestCase):
    def test_valid_export_has_exact_size(self):
        with tempfile.TemporaryDirectory() as directory:
            path = asyncio.run(stage_export.run([_frame()], Path(directory), 12, _progress))
            expected = stage_export.HEADER_BYTES + stage_export._frame_stride_bytes(2)
            self.assertEqual(path.stat().st_size, expected)

    def test_rejects_bad_shape_before_writing(self):
        frame = _frame()
        frame.scales = np.ones((2, 2), dtype=np.float32)
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "scales shape"):
                asyncio.run(stage_export.run([frame], Path(directory), 12, _progress))
            self.assertFalse((Path(directory) / "frames.bin").exists())

    def test_rejects_nonfinite_and_invalid_fps(self):
        frame = _frame()
        frame.positions[0, 0] = np.nan
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "NaN or infinity"):
                asyncio.run(stage_export.run([frame], Path(directory), 12, _progress))
            with self.assertRaisesRegex(ValueError, "fps"):
                asyncio.run(stage_export.run([_frame()], Path(directory), 0, _progress))


if __name__ == "__main__":
    unittest.main()
