import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from app.workers.spacetime_model import SpacetimeModel, evaluate_rows, save_model, load_model, HEADER
from app.workers.spacetime_train import split_observations


def example_rows():
    rows = np.zeros((2, 28), dtype=np.float32)
    rows[:, :3] = [[0, .2, 2], [.5, 0, 2]]
    rows[:, 3:6] = [[.3, .1, -.2], [-.1, .2, .05]]
    rows[:, 6:10] = Rotation.from_euler("xyz", [[.1, .2, .3], [.2, .1, -.2]]).as_quat()
    rows[:, 10:13] = [.05, .08, .02]
    rows[:, 13:16] = [.2, .6, .8]
    rows[:, 25:] = [.7, .5, .3]
    return rows


class NativeSpacetimeTests(unittest.TestCase):
    def test_conditional_matches_full_4d_covariance(self):
        rows = example_rows()
        for row in rows:
            rotation = Rotation.from_quat(row[6:10]).as_matrix()
            spatial = rotation @ np.diag(row[10:13]**2) @ rotation.T
            velocity = row[3:6]; temporal = float(row[27]**2)
            covariance = np.zeros((4, 4))
            covariance[:3, :3] = spatial + temporal*np.outer(velocity, velocity)
            covariance[:3, 3] = covariance[3, :3] = temporal*velocity
            covariance[3, 3] = temporal
            self.assertTrue((np.linalg.eigvalsh(covariance) > 0).all())
            conditional = covariance[:3, :3]-np.outer(covariance[:3, 3], covariance[3, :3])/temporal
            np.testing.assert_allclose(conditional, spatial, atol=1e-8)
            position, _, _ = evaluate_rows(row[None], .75)
            expected = row[:3]+covariance[:3, 3]/temporal*(.75-row[26])
            np.testing.assert_allclose(position[0], expected, atol=1e-7)

    def test_tensor_cpu_and_export_evaluation_agree_at_fractional_times(self):
        rows = example_rows(); model = SpacetimeModel(rows)
        for time in [0, .013, .5, .947, 1.]:
            xyz, opacity = model.at(time)
            ref_xyz, _, ref_opacity = evaluate_rows(rows, time)
            np.testing.assert_allclose(xyz.detach(), ref_xyz, atol=1e-7)
            np.testing.assert_allclose(opacity.detach(), ref_opacity, atol=1e-7)
        model.at(.73)[0].sum().backward()
        self.assertGreater(float(model.velocities.grad.abs().sum()), 0)
        self.assertGreater(float(model.time_centers.grad.abs().sum()), 0)

    def test_export_roundtrip_and_corruption_rejection(self):
        rows = example_rows()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"scene.4dgs"
            manifest = save_model(path, rows, 12, 1)
            self.assertEqual(manifest["byte_length"], HEADER.size+2*28*4)
            loaded, fps, duration = load_model(path)
            np.testing.assert_array_equal(loaded, rows)
            self.assertEqual((fps, duration), (12, 1))
            path.write_bytes(path.read_bytes()[:-4])
            with self.assertRaisesRegex(ValueError, "size"):
                load_model(path)

    def test_validation_excludes_endpoints_and_does_not_overlap(self):
        train, held = split_observations(list(range(24)), 5)
        self.assertEqual(held, [4, 9, 14, 19])
        self.assertFalse(set(train)&set(held))
        self.assertIn(0, train); self.assertIn(23, train)

    def test_rejects_nonphysical_parameters(self):
        rows = example_rows(); rows[0, 27] = 0
        with self.assertRaisesRegex(ValueError, "positive"):
            SpacetimeModel(rows)
        rows = example_rows(); rows[0, 6:10] = 0
        with self.assertRaisesRegex(ValueError, "unit"):
            SpacetimeModel(rows)


if __name__ == "__main__":
    unittest.main()
