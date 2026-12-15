"""New isolated diagnostics module, safe to import from long-lived R5 workers.

Do not add late imports from already-loaded training/metrics modules while a
baseline worker is active: its in-memory module predates disk-only additions.
"""
import numpy as np


def observed_detail_boxes(pose,width,height):
    """Pose-guided source-pixel crops; estimates, not anatomical ground truth."""
    landmarks=np.asarray(pose.get('landmarks_image',[]),dtype=np.float32)
    if landmarks.shape!=(33,4):return {}
    valid=np.isfinite(landmarks).all(1)&(landmarks[:,3]>.6)
    if valid.sum()<8:return {}
    body_height=max(64.,float(np.ptp(landmarks[valid,1]))*height)
    boxes={}
    for name,indices,fraction in (('face',range(0,11),.08),('cuff_left',(15,),.075),
            ('cuff_right',(16,),.075),('foot_left',(27,29,31),.08),('foot_right',(28,30,32),.08)):
        selected=[j for j in indices if valid[j]]
        if not selected:continue
        center=landmarks[selected,:2].mean(0)*[width,height];radius=max(16.,body_height*fraction)
        low=np.maximum([0,0],np.floor(center-radius)).astype(int)
        high=np.minimum([width,height],np.ceil(center+radius)).astype(int)
        if min(high-low)>=16:boxes[name]=tuple(map(int,(*low,*high)))
    return boxes
