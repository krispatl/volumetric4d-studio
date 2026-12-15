import numpy as np
import pytest
from app.workers.sharp_adapter import subject_depth_ids, camera_for_image

def test_detached_background_rejected_without_moving_clothing():
    rng=np.random.default_rng(42)
    depth=np.r_[rng.uniform(10,12,1000),[9.2,12.8],rng.uniform(22,28,100)]
    rows=np.zeros((len(depth),28),np.float32);rows[:,2]=-depth
    before=rows.copy()
    ids,stats=subject_depth_ids(rows,camera_for_image(720,1280,3840))
    assert set(ids)==set(range(1002))
    np.testing.assert_array_equal(rows,before)
    shifted=rows.copy();shifted[:,2]-=2
    moved,_=subject_depth_ids(shifted,camera_for_image(720,1280,3840))
    np.testing.assert_array_equal(ids,moved)
    assert stats['revision']=='outer-fence-v1'

def test_nonfinite_depth_fails_explicitly():
    rows=np.zeros((100,28));rows[:,2]=-10;rows[0,2]=np.nan
    with pytest.raises(ValueError):subject_depth_ids(rows,camera_for_image(720,1280,3840))
