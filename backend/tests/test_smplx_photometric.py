import unittest

import numpy as np

from app.workers.gaussian_avatar import FrameSplats
from app.workers.smplx_photometric import densify_mesh_face_centers, fit_orthographic_camera
from app.workers.smplx_quality import MEDIAPIPE_TO_SMPLX_JOINT


class OrthographicCameraTests(unittest.TestCase):
    def test_recovers_synthetic_visible_landmarks(self):
        rng = np.random.default_rng(17)
        joints = np.zeros((127, 3), dtype=np.float32)
        image_landmarks = np.zeros((33, 4), dtype=np.float32)
        image_landmarks[:, 3] = 0.9
        rotation = np.diag([1.0, -1.0, -1.0])
        scale = 310.0
        translation = np.array([322.0, 236.0])
        width, height = 640, 480

        for media_index, smplx_index in MEDIAPIPE_TO_SMPLX_JOINT:
            point = rng.normal(0.0, [0.24, 0.42, 0.16]).astype(np.float32)
            joints[smplx_index] = point
            pixel = scale * (point @ rotation[:2].T) + translation
            image_landmarks[media_index, :2] = pixel / np.array([width, height])

        pose = {"landmarks_image": image_landmarks.tolist()}
        camera = fit_orthographic_camera(joints, pose, (height, width))
        self.assertLess(camera.reprojection_rmse_px, 1e-3)
        self.assertTrue(
            np.allclose(
                camera.viewmat[:3, :3].T @ camera.viewmat[:3, :3],
                np.eye(3),
                atol=1e-5,
            )
        )
        self.assertGreater(np.linalg.det(camera.viewmat[:3, :3]), 0.999)
        self.assertGreater(camera.intrinsics[0, 0], 0.0)
        self.assertGreater(camera.intrinsics[1, 1], 0.0)

    def test_face_center_densification_is_surface_aligned_and_unit_quaternion(self):
        frame = FrameSplats(
            positions=np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32),
            colors=np.eye(3, dtype=np.float32),
            rotations=np.array(
                [[0, 0, 0, 1], [0, 0, 0, -1], [0, 0, 0, 1]], dtype=np.float32
            ),
            scales=np.full((3, 3), 0.1, dtype=np.float32),
            opacities=np.array([0.3, 0.6, 0.9], dtype=np.float32),
        )
        dense, unshifted = densify_mesh_face_centers(
            frame, frame.positions, np.array([[0, 1, 2]], dtype=np.int32)
        )
        self.assertEqual(dense.positions.shape, (4, 3))
        np.testing.assert_allclose(dense.positions[-1], [1 / 3, 1 / 3, 0], atol=1e-6)
        np.testing.assert_allclose(unshifted[-1], dense.positions[-1], atol=1e-6)
        self.assertAlmostEqual(float(np.linalg.norm(dense.rotations[-1])), 1.0, places=6)
        self.assertAlmostEqual(float(dense.opacities[-1]), 0.6, places=6)
