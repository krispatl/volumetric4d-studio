import unittest

import numpy as np

from app.workers import gaussian_avatar as avatar


class DenseGaussianQualityTests(unittest.TestCase):
    def test_dense_gaussians_are_thin_anisotropic_surfels(self):
        u = np.array([0.5], dtype=np.float32)
        v = np.array([0.5], dtype=np.float32)
        mask = np.ones((8, 8), dtype=np.float32)
        rgb = np.ones((8, 8, 3), dtype=np.float32)
        topo_px = np.array([[4.0, 4.0]], dtype=np.float32)
        topo_pos = np.array([[0.0, 0.9, 0.0]], dtype=np.float32)
        topo_q = np.array([[0.0, 0.0, 0.0, 1.0]], dtype=np.float32)

        _, _, rotations, _, scales, _ = avatar._eval_dense_frame(
            u,
            v,
            8,
            8,
            mask,
            rgb,
            topo_px,
            topo_pos,
            topo_q,
            None,
            None,
            None,
            0.1,
            0.1,
            True,
            0.01,
        )

        self.assertAlmostEqual(float(scales[0, 0]), float(scales[0, 1]), places=7)
        self.assertAlmostEqual(
            float(scales[0, 2] / scales[0, 0]), avatar.NORMAL_STD_FRAC, places=6
        )
        self.assertLess(float(scales[0, 2]), float(scales[0, 0]))
        np.testing.assert_allclose(np.linalg.norm(rotations, axis=1), 1.0, atol=1e-6)

    def test_quaternion_hemisphere_is_continuous(self):
        u = np.array([0.5], dtype=np.float32)
        v = np.array([0.5], dtype=np.float32)
        mask = np.ones((8, 8), dtype=np.float32)
        rgb = np.ones((8, 8, 3), dtype=np.float32)
        topo_px = np.array([[4.0, 4.0]], dtype=np.float32)
        topo_pos = np.array([[0.0, 0.9, 0.0]], dtype=np.float32)
        topo_q = np.array([[0.0, 0.0, 0.0, -1.0]], dtype=np.float32)
        previous_q = np.array([[0.0, 0.0, 0.0, 1.0]], dtype=np.float32)

        _, _, rotations, _, _, _ = avatar._eval_dense_frame(
            u,
            v,
            8,
            8,
            mask,
            rgb,
            topo_px,
            topo_pos,
            topo_q,
            np.array([[0.0, 0.9, 0.0]], dtype=np.float32),
            np.ones((1, 3), dtype=np.float32),
            previous_q,
            0.1,
            0.1,
            True,
            0.01,
        )

        self.assertGreaterEqual(float(np.sum(rotations[0] * previous_q[0])), 0.0)

    def test_dense_opacity_preserves_matting_alpha(self):
        u = np.array([0.5], dtype=np.float32)
        v = np.array([0.5], dtype=np.float32)
        mask = np.full((8, 8), 0.8, dtype=np.float32)
        rgb = np.ones((8, 8, 3), dtype=np.float32)

        _, _, _, opacities, _, _ = avatar._eval_dense_frame(
            u,
            v,
            8,
            8,
            mask,
            rgb,
            np.array([[4.0, 4.0]], dtype=np.float32),
            np.array([[0.0, 0.9, 0.0]], dtype=np.float32),
            np.array([[0.0, 0.0, 0.0, 1.0]], dtype=np.float32),
            None,
            None,
            None,
            0.1,
            0.1,
            True,
            0.01,
        )

        self.assertAlmostEqual(float(opacities[0]), 0.8 * 0.95, places=6)

    def test_fit_rejects_empty_or_mismatched_inputs(self):
        with self.assertRaisesRegex(ValueError, "at least one"):
            avatar.fit([], [], [])
        with self.assertRaisesRegex(ValueError, "frame/pose count mismatch"):
            avatar.fit([avatar.Path("missing.jpg")], [], [])
        with self.assertRaisesRegex(ValueError, "frame/mask count mismatch"):
            avatar.fit([avatar.Path("missing.jpg")], [{}], [])


if __name__ == "__main__":
    unittest.main()
