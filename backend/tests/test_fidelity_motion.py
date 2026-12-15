import cv2
import numpy as np
import torch
from app.workers.fidelity_motion import checked_flow, MotionSupervisor
from app.workers.spacetime_train import config_for_mode
from app.workers.spacetime_model import SpacetimeModel
from app.workers.smplx_photometric import OrthographicCamera


def test_checked_translation_and_occlusion():
    rng=np.random.default_rng(4)
    a=cv2.GaussianBlur(rng.random((96,128,3)).astype(np.float32),(5,5),0)
    b=np.roll(a,4,axis=1)
    mask=np.ones((96,128),np.float32)
    flow,valid=checked_flow(a,b,mask,mask)
    region=valid[12:-12,12:-12]>.5
    assert region.mean()>.8
    assert abs(np.median(flow[12:-12,12:-12,0][region])-4)<.5
    assert abs(np.median(flow[12:-12,12:-12,1][region]))<.5
    _,invalid=checked_flow(a,b,mask,np.zeros_like(mask))
    assert not invalid.any()


def test_training_pairs_exclude_held_and_long_gaps():
    supervisor=MotionSupervisor([],[],[],[0,1,3,8,9],24)
    assert supervisor.pairs=={0:1,1:3,8:9}
    assert supervisor.pair.cache_info().maxsize==8


def test_no_motion_pair_is_differentiable_and_legacy_unchanged():
    supervisor=MotionSupervisor([],[],[],[],24)
    class Scene:
        means=torch.ones(3,3,requires_grad=True)
    loss=supervisor.loss(Scene(),0)
    assert loss.item()==0
    loss.backward()
    for name in ['native4d','native4d_ultra','native4d_adaptive']:
        c=config_for_mode(name)
        assert c.appearance_degree==1 and c.dense_motion_weight==0


def test_current_gaussian_flow_and_color_receive_finite_gradients():
    camera=OrthographicCamera(np.eye(4,dtype=np.float32),np.array([[20,0,32],[0,20,32],[0,0,1]],np.float32),0)
    supervisor=MotionSupervisor([],[],[camera,camera],[0,1],24)
    data=np.zeros((64,64,7),np.float32);data[...,0]=4;data[...,2]=1;data[...,3:6]=.5;data[...,6]=1
    supervisor.pair=lambda index:(data,(1,1))
    rows=np.zeros((3,28),np.float32);rows[:,9]=1;rows[:,10:13]=.01;rows[:,13:16]=.9;rows[:,25]=.8;rows[:,27]=1
    scene=SpacetimeModel(rows)
    loss=supervisor.loss(scene,0);loss.backward()
    assert torch.isfinite(loss) and loss>0
    assert torch.isfinite(scene.velocities.grad).all() and (scene.velocities.grad[:,0]<0).all()
    assert (scene.colors.grad>0).all()
    # The detached correspondence lookup cannot move the sample into a different
    # flow/foreground region to evade its observed displacement.
    assert torch.isfinite(scene.means.grad).all()


def test_disk_flow_cache_preserves_exact_values_without_recomputing(tmp_path):
    rng=np.random.default_rng(9)
    a=cv2.GaussianBlur(rng.random((64,80,3)).astype(np.float32),(5,5),0)
    b=np.roll(a,3,axis=1);mask=np.ones((64,80),np.float32)
    supervisor=MotionSupervisor([],[],[],[0,1],24,cache_dir=tmp_path)
    supervisor._image=lambda i:(a if i==0 else b,mask,(.5,.5))
    data,scale=supervisor.pair(0)
    loaded=MotionSupervisor([],[],[],[0,1],24,cache_dir=tmp_path)
    def no_recompute(i):raise AssertionError('Cached flow must not decode or recompute')
    loaded._image=no_recompute
    cached,cached_scale=loaded.pair(0)
    assert np.array_equal(data,cached) and tuple(scale)==tuple(cached_scale)
    assert supervisor.confidence==loaded.confidence
