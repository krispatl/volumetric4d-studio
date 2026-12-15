import asyncio
import os
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from app.pipeline import stage_reconstruct


async def _progress(_fraction: float, _message: str) -> None:
    return None


class StageReconstructQualityTests(unittest.TestCase):
    def test_quality_inputs_are_validated_before_loading_gpu_models(self):
        with self.assertRaisesRegex(ValueError, "requires foreground mattes"):
            stage_reconstruct._quality_fit([Path("frame.jpg")], [{"detected": True}], None)
        with self.assertRaisesRegex(ValueError, "equal lengths"):
            stage_reconstruct._quality_fit([], [], [])
        with self.assertRaisesRegex(ValueError, "found no person"):
            stage_reconstruct._quality_fit(
                [Path("frame.jpg")],
                [{"detected": False}],
                [np.ones((2, 2), dtype=np.float32)],
            )

    def test_positive_environment_integer(self):
        with patch.dict(os.environ, {"V4D_TEST_INT": "17"}):
            self.assertEqual(stage_reconstruct._positive_env_int("V4D_TEST_INT", 3), 17)
        with patch.dict(os.environ, {"V4D_TEST_INT": "0"}):
            with self.assertRaisesRegex(ValueError, "at least 1"):
                stage_reconstruct._positive_env_int("V4D_TEST_INT", 3)

    def test_rejects_unknown_mode_before_external_work(self):
        with self.assertRaisesRegex(ValueError, "unsupported reconstruction mode"):
            asyncio.run(
                stage_reconstruct.run(
                    Path("video.webm"),
                    [],
                    [],
                    _progress,
                    mode="unknown",  # type: ignore[arg-type]
                )
            )


if __name__ == "__main__":
    unittest.main()
