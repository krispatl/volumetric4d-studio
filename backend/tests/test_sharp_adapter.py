import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from app.workers.sharp_adapter import (convert_gaussians,camera_for_image,project_numpy,
    CV_TO_NATIVE,foreground_ids,keyframe_indices,linear_to_srgb)

def fixture():
    return dict(mean_vectors=np.array([[.2,.3,2.],[-.4,.1,3.]]),singular_values=np.array([[.02,.03,.01],[.1,.02,.03]]),
        quaternions=Rotation.from_euler('xyz',[[20,10,30],[0,40,10]],degrees=True).as_quat()[:,[3,0,1,2]],
        colors=np.array([[.18,.5,1.],[0,.003,.8]]),opacities=np.array([.7,.9]))

def test_projection_color_covariance_and_time():
    d=fixture();rows=convert_gaussians(d,time=.7,sigma_time=.06)
    camera=camera_for_image(640,480,500)
    uv,valid=project_numpy(rows[:,:3],camera)
    np.testing.assert_allclose(uv,d['mean_vectors'][:,:2]/d['mean_vectors'][:,2:]*500+[320,240],rtol=1e-6)
    assert valid.all()
    old=Rotation.from_quat(d['quaternions'][:,[1,2,3,0]]).as_matrix()
    new=Rotation.from_quat(rows[:,6:10]).as_matrix()
    for i in range(2):
        covariance=old[i]@np.diag(d['singular_values'][i]**2)@old[i].T
        actual=new[i]@np.diag(rows[i,10:13]**2)@new[i].T
        np.testing.assert_allclose(actual,CV_TO_NATIVE@covariance@CV_TO_NATIVE.T,atol=1e-8)
    np.testing.assert_allclose(rows[:,13:16],linear_to_srgb(d['colors']),rtol=1e-6)
    np.testing.assert_allclose(rows[:,25],d['opacities'])
    np.testing.assert_allclose(rows[:,26],.7);np.testing.assert_allclose(rows[:,27],.06)
    assert not rows[:,3:6].any() and not rows[:,16:25].any()

def test_foreground_and_near_plane_filter():
    rows=convert_gaussians(fixture());camera=camera_for_image(640,480,500)
    alpha=np.zeros((480,640),np.float32);alpha[315,370]=1
    assert foreground_ids(rows,camera,alpha).tolist()==[0]
    rows[0,2]=2
    assert foreground_ids(rows,camera,alpha).tolist()==[]

def test_keyframes_never_use_held_out():
    training=[i for i in range(60) if i%5!=4]
    ids=keyframe_indices(training,30)
    assert set(ids)<=set(training) and len(ids)==11 and ids[-1]==training[-1]

@pytest.mark.parametrize('field,value',[('opacities',[-1,.5]),('singular_values',np.zeros((2,3))),('mean_vectors',np.full((2,3),np.nan)),('quaternions',np.zeros((2,4)))])
def test_reject_invalid_geometry(field,value):
    data=fixture();data[field]=value
    with pytest.raises(ValueError):convert_gaussians(data)

def test_body_checkpoint_fingerprint_is_backwards_compatible(tmp_path):
    import hashlib,json
    from dataclasses import asdict
    from app.workers.spacetime_train import fidelity_candidate_config
    from app.workers.fidelity_training import fingerprint
    path=tmp_path/'frame.png';path.write_bytes(b'identity only')
    config=fidelity_candidate_config();settings=asdict(config)
    for key in ('initialization_provider','sharp_cache','source_video','source_start'):settings.pop(key)
    files=[(str(path.resolve()),path.stat().st_size,path.stat().st_mtime_ns)]
    legacy=hashlib.sha256(json.dumps([settings,30,files,None],sort_keys=True).encode()).hexdigest()
    assert fingerprint([path],config,30)==legacy

def test_perspective_motion_rejects_behind_camera():
    import torch
    from app.workers.fidelity_motion import MotionSupervisor
    from app.workers.spacetime_model import SpacetimeModel
    rows=convert_gaussians(fixture(),sigma_time=1.)
    rows[:,2]=2 # behind native camera
    scene=SpacetimeModel(rows)
    camera=camera_for_image(8,8,5)
    supervisor=MotionSupervisor([],[],[camera,camera],[0,1],30)
    data=np.ones((8,8,7),np.float32);data[:,:,:2]=0
    supervisor.pair=lambda _: (data,(1.,1.))
    assert float(supervisor.loss(scene,0).detach())==0
