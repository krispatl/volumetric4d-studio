"""Recover opaque selected-person interiors where recurrent matting loses limbs.

The instance mask is an estimate, not truth. Never extend its boundary or borrow
alpha from an adjacent frame; retain RVM detail at uncertain edges.
"""
import cv2
import numpy as np


def recover_opaque_core(alpha,foreground,rgb,selected,others=()):
    h,w=alpha.shape
    if not all(np.isfinite(x).all() for x in (alpha,foreground,rgb,selected)):
        raise ValueError('Non-finite matte recovery input')
    selected=cv2.resize(selected.astype(np.float32),(w,h))
    # Erode confidence, not the returned silhouette. Stay inside a highly
    # confident instance interior; never seal the background between limbs.
    radius=max(1,min(4,round(max(h,w)/832)))
    inner=cv2.erode(selected,np.ones((2*radius+1,2*radius+1),np.uint8))
    support=np.clip((inner-.90)/.08,0,1)
    for other in others:
        support[cv2.resize(other.astype(np.float32),(w,h))>.2]=0
    repaired=np.maximum(alpha,.98*support).clip(0,1)
    added=repaired-alpha
    # Recover actual source RGB only for newly restored opacity. RVM's
    # decontaminated foreground remains unchanged at every untouched pixel.
    mix=added/np.maximum(repaired,1e-6)
    color=foreground*(1-mix[...,None])+rgb*mix[...,None]
    return repaired.astype(np.float32),color.clip(0,1).astype(np.float32),dict(
        recovered_pixels=int((added>.1).sum()),added_alpha_mass=float(added.sum()),
        scope='Eroded high-confidence selected-person interior; estimated, not manually verified')
