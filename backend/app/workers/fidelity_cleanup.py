"""Opt-in R5 cleanup. Never used by Classic or the baseline R5 queue.

Keep captured RGB in confidently opaque interiors; retain recovered foreground
at mixed edges. A conservative instance envelope rejects background remnants,
not all soft alpha. No sharpening, invented pixels, or temporal alpha borrowing.
"""
import cv2
import numpy as np
import torch
import torch.nn.functional as F


def encoded_observations(paths, masks, byte_budget=512*1024**2):
    """Bounded lossless RAM read cache; no heavy artifacts on the full C: drive."""
    from concurrent.futures import ThreadPoolExecutor
    mask_paths=getattr(masks,'paths',None)
    if mask_paths is None or len(mask_paths)!=len(paths):return None
    files=list(paths)+list(mask_paths)
    if sum(p.stat().st_size for p in files)>byte_budget:return None
    with ThreadPoolExecutor(max_workers=8) as pool:
        payloads=list(pool.map(lambda p:p.read_bytes(),files))
    if sum(map(len,payloads))>byte_budget:return None
    return payloads[:len(paths)],payloads[len(paths):]


def reject_observed_background(alpha, rgb, background, variance, counts, pose):
    """Reject static room fragments only near wrists, with repeated RGB evidence.

    The plate uses pixels classified as background in >=12 original frames.
    Dark surfaces, uncertain/moving background and non-wrist areas are exempt.
    This deliberately does not try to 'unblur' a moving hand or erase a shoe.
    """
    h,w=alpha.shape;landmarks=np.asarray(pose.get('landmarks_image',[]),np.float32)
    if landmarks.shape!=(33,4):return alpha.copy(),0
    roi=np.zeros((h,w),np.uint8)
    yy,xx=np.nonzero(alpha>.5)
    radius=max(12,round((yy.max()-yy.min()+1)*.075)) if len(yy) else 12
    for i in (15,16):
        if np.isfinite(landmarks[i]).all() and landmarks[i,3]>.6:
            cv2.circle(roi,tuple(np.rint(landmarks[i,:2]*[w,h]).astype(int)),radius,1,-1)
    residual=np.max(np.abs(rgb-background),axis=-1)
    confirmed=((counts>=12)&(variance.max(-1)<.0009)&(residual<.035)&
               (background.mean(-1)>.25)&(roi>0))
    # Require a local patch of matching background, not one coincidental pixel.
    confirmed=cv2.erode(confirmed.astype(np.uint8),np.ones((3,3),np.uint8)).astype(np.float32)
    feather=cv2.GaussianBlur(confirmed,(0,0),.6)
    result=alpha*(1-feather)
    return result.astype(np.float32),int(((alpha-result)>.25).sum())


def clean_observation(alpha, foreground, source_rgb, instance, others=(), *, background=None, pose=None):
    h, w = alpha.shape
    if foreground.shape != (h, w, 3) or source_rgb.shape != foreground.shape:
        raise ValueError('RGB and alpha dimensions must agree')
    if not all(np.isfinite(x).all() for x in (alpha, foreground, source_rgb, instance)):
        raise ValueError('Non-finite cleanup inputs')
    instance = cv2.resize(instance.astype(np.float32), (w, h))
    radius = max(2, min(5, round(max(h, w) * .0025)))
    support = (instance > .35).astype(np.uint8)
    if support.sum() < 20:
        raise ValueError('No reliable selected-instance support')
    envelope = cv2.dilate(support, np.ones((2 * radius + 1,) * 2, np.uint8)).astype(np.float32)
    envelope = cv2.GaussianBlur(envelope, (0, 0), .7)
    for other in others:
        other = cv2.resize(other.astype(np.float32), (w, h))
        envelope[(other > .65) & (other > instance + .2)] = 0
    cleaned = np.minimum(alpha, alpha * envelope).clip(0, 1)
    rejected_background=0
    if background is not None and pose is not None:
        cleaned,rejected_background=reject_observed_background(cleaned,source_rgb,*background,pose)
    # Never erode the opaque garment interior merely to make metrics look neat.
    core = cv2.erode(((cleaned > .97) & (instance > .8)).astype(np.uint8), np.ones((5, 5), np.uint8))
    mix = cv2.GaussianBlur(core.astype(np.float32), (0, 0), 1.)
    mix *= np.clip((cleaned - .92) / .07, 0, 1)
    color = foreground * (1 - mix[..., None]) + source_rgb * mix[..., None]
    return cleaned.astype(np.float32), color.clip(0, 1).astype(np.float32), dict(
        removed_alpha_fraction=float((alpha - cleaned).sum() / max(float(alpha.sum()), 1)),
        source_rgb_core_pixels=int((mix > .9).sum()),
        confirmed_background_pixels=rejected_background,
        scope='Estimated instance envelope and captured opaque RGB; not manually labelled ground truth')


def source_support_prior(scene, time, view, intrinsics, rgb, alpha):
    """Discourage off-silhouette temporal tails and unsupported chroma.

    Colors are anchored only where the target is opaque. Silhouette support has
    a 3px tolerance; transparent mixed edges are not assigned background colors.
    This is an observed-view prior, not an assertion about hidden surfaces.
    """
    xyz, opacity = scene.at(time)
    ids = (opacity.detach() > .0039).nonzero().flatten()
    ids = ids[::max(1, (len(ids) + 65535) // 65536)]
    if not len(ids):
        return scene.colors.sum() * 0
    p = xyz[ids] @ view[:3, :3].T + view[:3, 3]
    uv = p[:, :2] * intrinsics.diag()[:2] + intrinsics[:2, 2]
    h, w = alpha.shape[1:3]
    grid = (uv / uv.new_tensor([max(w - 1, 1), max(h - 1, 1)]) * 2 - 1)[None, None]
    def sample(image, detached=False):
        return F.grid_sample(image.permute(0, 3, 1, 2), grid.detach() if detached else grid,
                             align_corners=True, padding_mode='zeros')[0, :, 0].T
    a = sample(alpha, True)[:, 0]
    target = sample(rgb, True) / a.clamp_min(.1)[:, None]
    weight = opacity[ids].detach() * ((a - .9) / .08).clamp(0, 1)
    error = scene.colors[ids] - target
    chroma = error - error.mean(-1, keepdim=True)
    color = F.smooth_l1_loss(chroma, torch.zeros_like(chroma), beta=.03, reduction='none').mean(-1)
    color += .1 * error.mean(-1).abs()
    envelope = F.max_pool2d(alpha.permute(0, 3, 1, 2), 7, 1, 3).permute(0, 2, 3, 1)
    support = sample(envelope)[:, 0]
    # Opacity and temporal width receive gradients, so bad tails can disappear
    # without globally shrinking spatial splats and opening holes everywhere.
    spill = (opacity[ids] * (1 - support).square()).sum() / opacity[ids].detach().sum().clamp_min(1)
    return .2 * (color * weight).sum() / weight.sum().clamp_min(1) + .12 * spill
