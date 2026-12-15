import numpy as np
import pytest
import torch
from app.workers.fidelity_cleanup import clean_observation, source_support_prior, reject_observed_background
from app.workers.spacetime_model import SpacetimeModel


def test_cleanup_preserves_core_and_mixed_edge_colors_without_expanding_alpha():
    a=np.zeros((40,40),np.float32);a[8:32,8:32]=1;a[7,8:32]=.3;a[1,1]=.5
    instance=np.zeros_like(a);instance[8:32,8:32]=1
    fg=np.full((40,40,3),.2,np.float32);raw=np.full_like(fg,.4)
    before=a.copy();clean,color,report=clean_observation(a,fg,raw,instance)
    assert np.array_equal(a,before) and np.all(clean<=a)
    assert clean[20,20]>.99 and clean[1,1]<.01
    assert np.allclose(color[20,20],.4,atol=.001)
    assert np.allclose(color[7,20],.2) and clean[7,20]>.29
    assert report['source_rgb_core_pixels']>0
    with pytest.raises(ValueError):clean_observation(a,fg,raw,instance*np.nan)


def scene():
    r=np.zeros((2,28),np.float32);r[:,9]=1;r[:,10:13]=.01;r[:,13:16]=.3
    r[:,25]=.8;r[:,27]=.05;r[0,:2]=[12,12];r[1,:2]=[28,28]
    return SpacetimeModel(r)


def test_prior_penalizes_colored_patches_and_off_mask_support_with_finite_gradients():
    s=scene();a=torch.zeros(1,32,32,1);a[:,6:20,6:20]=1;rgb=a.expand(-1,-1,-1,3)*.3
    view=torch.eye(4);k=torch.eye(3)
    base=source_support_prior(s,0,view,k,rgb,a)
    with torch.no_grad():s.colors[0]=torch.tensor([.9,.1,.8])
    bad=source_support_prior(s,0,view,k,rgb,a)
    assert bad>base
    bad.backward()
    assert torch.isfinite(s.colors.grad).all() and s.opacity_logits.grad[1]>0
    assert abs(float(s.opacity_logits.grad[0]))<1e-7


def test_empty_temporal_window_and_empty_matte_are_finite():
    s=scene();a=torch.zeros(1,32,32,1);rgb=a.expand(-1,-1,-1,3)
    for t in (0,99):
        loss=source_support_prior(s,t,torch.eye(4),torch.eye(3),rgb,a)
        assert torch.isfinite(loss)


def test_background_rejection_requires_repeated_local_evidence_and_preserves_dark_cloth():
    a=np.ones((80,80),np.float32);rgb=np.full((80,80,3),.6,np.float32)
    bg=rgb.copy();variance=np.zeros_like(rgb);counts=np.full((80,80),20,np.float32)
    lm=np.zeros((33,4),np.float32);lm[15]=[.5,.5,0,1];pose=dict(landmarks_image=lm.tolist())
    clean,n=reject_observed_background(a,rgb,bg,variance,counts,pose)
    assert n>0 and clean[40,40]<.01 and clean[4,4]==1
    unchanged,_=reject_observed_background(a,rgb,bg,variance,counts*0,pose)
    assert np.array_equal(unchanged,a)
    dark,_=reject_observed_background(a,rgb*.1,bg*.1,variance,counts,pose)
    assert np.array_equal(dark,a)
    moved,_=reject_observed_background(a,rgb*.6,bg,variance,counts,pose)
    assert np.array_equal(moved,a)


def test_lossless_read_cache_is_bounded_and_does_not_change_sources(tmp_path):
    from app.workers.fidelity_cleanup import encoded_observations
    from app.pipeline.fidelity_preprocess import DiskMasks
    rgb=tmp_path/'rgb.png';alpha=tmp_path/'alpha.png'
    rgb.write_bytes(b'original-rgb');alpha.write_bytes(b'original-alpha')
    assert encoded_observations([rgb],DiskMasks([alpha]),2) is None
    assert encoded_observations([rgb],DiskMasks([alpha]),100)==([b'original-rgb'],[b'original-alpha'])
    assert rgb.read_bytes()==b'original-rgb' and alpha.read_bytes()==b'original-alpha'


def test_motion_reads_identical_pixels_from_disk_and_encoded_cache(tmp_path):
    from PIL import Image
    from app.workers.fidelity_cleanup import encoded_observations
    from app.workers.fidelity_motion import MotionSupervisor
    from app.pipeline.fidelity_preprocess import DiskMasks
    rgb=tmp_path/'rgb.png';alpha=tmp_path/'alpha.png'
    rng=np.random.default_rng(4)
    Image.fromarray(rng.integers(0,256,(24,16,3),dtype=np.uint8)).save(rgb)
    Image.fromarray(rng.integers(0,65536,(24,16),dtype=np.uint16)).save(alpha)
    masks=DiskMasks([alpha]);motion=MotionSupervisor([rgb],masks,[],[0],30,size=16)
    disk=motion._image(0);motion.encoded=encoded_observations([rgb],masks)
    cached=motion._image(0)
    assert np.array_equal(disk[0],cached[0]) and np.array_equal(disk[1],cached[1]) and disk[2]==cached[2]
