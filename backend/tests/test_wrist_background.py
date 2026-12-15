import numpy as np
import pytest
from tools.repair_r5_wrist_background import reject,run


def test_two_references_required_and_non_wrist_regions_preserved():
    image=np.random.default_rng(10).integers(80,230,(320,320,3),dtype=np.uint8)
    a=np.zeros((320,320),np.float32);a[130:190,130:190]=1
    lm=np.zeros((33,4),np.float32);lm[15]=[.5,.5,0,1];pose=dict(landmarks_image=lm.tolist())
    clear=np.zeros_like(a)
    one,n=reject(image,[image],[clear],a,pose)
    assert n==0 and np.array_equal(one,a)
    two,n=reject(image,[image,image],[clear,clear],a,pose)
    assert n>0 and two[160,160]<.01 and two[135,135]==1
    occupied,n=reject(image,[image,image],[a,a],a,pose)
    assert n==0 and np.array_equal(occupied,a)
    outside,n=reject(image,[image,image],[clear,clear],a,pose,(.05,.05,.15,.15))
    assert n==0 and np.array_equal(outside,a)
    bounded,n=reject(image,[image,image],[clear,clear],a,pose,(.4,.4,.5,.6))
    assert n>0 and np.array_equal(bounded[:,160:],a[:,160:])


def test_global_exclusion_cannot_be_published():
    with pytest.raises(ValueError,match='blurred-finger QA'):
        run(None,None,5,None,apply=True)


def test_unregistered_flat_background_cannot_erase_a_hand():
    image=np.full((80,80,3),160,np.uint8);a=np.ones((80,80),np.float32)
    lm=np.zeros((33,4),np.float32);lm[15]=[.5,.5,0,1]
    kept,n=reject(image,[image,image],[np.zeros_like(a)]*2,a,dict(landmarks_image=lm.tolist()))
    assert n==0 and np.array_equal(kept,a)


def test_soft_motion_edges_dark_cloth_and_missing_pose_are_not_removed():
    image=np.full((80,80,3),160,np.uint8);a=np.full((80,80),.5,np.float32);clear=np.zeros_like(a)
    lm=np.zeros((33,4),np.float32);lm[15]=[.5,.5,0,1];pose=dict(landmarks_image=lm.tolist())
    soft,n=reject(image,[image,image],[clear,clear],a,pose)
    assert n==0 and np.array_equal(soft,a)
    dark=image//4;opaque=np.ones_like(a)
    kept,n=reject(dark,[dark,dark],[clear,clear],opaque,pose)
    assert n==0 and np.array_equal(kept,opaque)
    kept,n=reject(image,[image,image],[clear,clear],opaque,{})
    assert n==0 and np.array_equal(kept,opaque)
