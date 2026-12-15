import numpy as np
from tools.fidelity_refinement_run import orbit_camera

def test_review_cameras_are_rigid_and_centered():
    for angle in (-30,-15,0,15,30):
        view=orbit_camera(angle)
        np.testing.assert_allclose(view[:3,:3]@view[:3,:3].T,np.eye(3),atol=1e-6)
        np.testing.assert_allclose(view@np.array([0,.9,0,1]),[0,0,3,1],atol=1e-6)
        assert np.isclose(np.linalg.det(view[:3,:3]),1)
