import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app.workers import smplx_body


class SmplxAssetTests(unittest.TestCase):
    def test_missing_asset_has_actionable_error(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.dict(os.environ, {"SMPLX_MODEL_ROOT": directory}):
                with self.assertRaisesRegex(FileNotFoundError, "Register and accept"):
                    smplx_body.model_asset_path()

    def test_npz_asset_is_discovered(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory) / "smplx"
            folder.mkdir()
            expected = folder / "SMPLX_NEUTRAL.npz"
            expected.touch()
            with patch.dict(os.environ, {"SMPLX_MODEL_ROOT": directory}):
                self.assertEqual(smplx_body.model_asset_path(), expected)

    def test_flat_official_2020_asset_is_discovered(self):
        with tempfile.TemporaryDirectory() as directory:
            expected = Path(directory) / "SMPLX_NEUTRAL_2020.npz"
            expected.touch()
            with patch.dict(os.environ, {"SMPLX_MODEL_ROOT": directory}):
                self.assertEqual(smplx_body.model_asset_path(), expected)

    def test_invalid_gender_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "unsupported"):
            smplx_body.model_asset_path("unknown")


if __name__ == "__main__":
    unittest.main()
