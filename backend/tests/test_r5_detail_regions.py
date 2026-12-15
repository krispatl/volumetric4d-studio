import numpy as np
from app.workers.fidelity_detail_regions import observed_detail_boxes
from tools.stage_r5_lab import regional_no_regression


def test_detail_crops_require_pose_confidence_and_stay_inside_source():
    assert observed_detail_boxes({},720,1280)=={}
    lm=np.zeros((33,4),np.float32);lm[:,0]=.5;lm[:,1]=np.linspace(.2,.9,33);lm[:,3]=1
    boxes=observed_detail_boxes({'landmarks_image':lm.tolist()},720,1280)
    assert set(boxes)=={'face','cuff_left','cuff_right','foot_left','foot_right'}
    assert all(0<=x0<x1<=720 and 0<=y0<y1<=1280 for x0,y0,x1,y1 in boxes.values())
    lm[15,3]=0
    assert 'cuff_left' not in observed_detail_boxes({'landmarks_image':lm.tolist()},720,1280)


def test_worse_foot_or_missing_detail_evidence_blocks_cleanup_selection():
    metric=dict(observations=360,psnr_db=30.,ssim=.9,gradient_l1=.005,
                alpha_spill_per_foreground_pixel=.02,boundary_f1_2px=.96)
    base={name:metric.copy() for name in ('face','cuff_left','cuff_right','foot_left','foot_right')}
    assert regional_no_regression(base,base)
    assert not regional_no_regression(base,{})
    candidate={name:value.copy() for name,value in base.items()}
    candidate['foot_left']['alpha_spill_per_foreground_pixel']=.05
    assert not regional_no_regression(base,candidate)
