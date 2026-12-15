import unittest

import numpy as np

from app.workers.smplx_body import model_asset_path
from app.workers.smplx_quality import MEDIAPIPE_TO_SMPLX_JOINT, build_canonical_seeds


@unittest.skipUnless(model_asset_path().is_file(), "licensed SMPL-X asset is not installed")
class SmplxCanonicalSeedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from app.workers.smplx_body import load_model

        cls.model = load_model(device="cpu")
        cls.seeds = build_canonical_seeds(cls.model)

    def test_joint_mapping_indices_are_unique_and_in_range(self):
        mp = [pair[0] for pair in MEDIAPIPE_TO_SMPLX_JOINT]
        smplx = [pair[1] for pair in MEDIAPIPE_TO_SMPLX_JOINT]
        self.assertEqual(len(mp), len(set(mp)))
        self.assertEqual(len(smplx), len(set(smplx)))
        self.assertTrue(all(0 <= index < 33 for index in mp))
        self.assertTrue(all(0 <= index < 127 for index in smplx))

    def test_seeds_are_finite_unit_and_mesh_attached(self):
        seeds = self.seeds
        self.assertEqual(seeds.positions.shape, (10475, 3))
        self.assertEqual(seeds.faces.shape, (20908, 3))
        self.assertTrue(np.isfinite(seeds.positions).all())
        self.assertTrue(np.isfinite(seeds.scales).all())
        np.testing.assert_allclose(np.linalg.norm(seeds.normals, axis=1), 1.0, atol=2e-5)
        np.testing.assert_allclose(np.linalg.norm(seeds.rotations, axis=1), 1.0, atol=2e-5)
        np.testing.assert_allclose(seeds.skinning_weights.sum(axis=1), 1.0, atol=2e-5)
        self.assertTrue((seeds.scales[:, 2] < seeds.scales[:, 0]).all())


if __name__ == "__main__":
    unittest.main()
