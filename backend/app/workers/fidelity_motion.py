"""Training-only, confidence-checked image motion; no held-out images or pseudo RGB.

Dense correspondences constrain current Gaussian trajectories, rather than only
the original SMPL seeds. Short local windows can learn different limb velocities.
"""
from functools import lru_cache
import io
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def checked_flow(first, second, alpha_a, alpha_b):
    gray_a = cv2.cvtColor(np.uint8(first.clip(0, 1)*255), cv2.COLOR_RGB2GRAY)
    gray_b = cv2.cvtColor(np.uint8(second.clip(0, 1)*255), cv2.COLOR_RGB2GRAY)
    estimator = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    forward = estimator.calc(gray_a, gray_b, None)
    backward = estimator.calc(gray_b, gray_a, None)
    yy, xx = np.mgrid[:gray_a.shape[0], :gray_a.shape[1]].astype(np.float32)
    xy = np.stack([xx, yy], -1)+forward
    back = cv2.remap(backward, xy[..., 0], xy[..., 1], cv2.INTER_LINEAR)
    other_alpha = cv2.remap(alpha_b, xy[..., 0], xy[..., 1], cv2.INTER_LINEAR)
    other_rgb = cv2.remap(second, xy[..., 0], xy[..., 1], cv2.INTER_LINEAR)
    inside = (xy[..., 0]>=1)&(xy[..., 0]<gray_a.shape[1]-1)&(xy[..., 1]>=1)&(xy[..., 1]<gray_a.shape[0]-1)
    valid = inside & (alpha_a>.8)&(other_alpha>.8)
    valid &= np.linalg.norm(forward+back, axis=-1)<1.25
    valid &= np.abs(first-other_rgb).mean(-1)<.12
    valid &= np.isfinite(forward).all(-1)
    return np.nan_to_num(forward), valid.astype(np.float32)


class MotionSupervisor:
    def __init__(self, paths, masks, cameras, train_ids, fps, size=384, cache_dir=None):
        self.paths, self.masks, self.cameras, self.fps = paths, masks, cameras, fps
        self.size = size
        self.encoded = None  # Optional lossless RAM cache, cleanup jobs only.
        self.pairs = {a:b for a,b in zip(train_ids[:-1], train_ids[1:]) if b-a<=2}
        self.confidence = {}
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True,exist_ok=True)
        # Bound host RAM on long 4K clips. Never cache decoded full-size images.
        self.pair = lru_cache(maxsize=8)(self._pair)

    def _image(self, i):
        if self.encoded is None:
            image = cv2.cvtColor(cv2.imread(str(self.paths[i])), cv2.COLOR_BGR2RGB)
            matte = self.masks[i]
        else:
            with Image.open(io.BytesIO(self.encoded[0][i])) as im:image=np.asarray(im.convert('RGB'))
            with Image.open(io.BytesIO(self.encoded[1][i])) as im:matte=np.asarray(im,np.float32)/65535
        h,w = image.shape[:2]; ratio = min(1., self.size/max(h,w))
        shape = (round(w*ratio), round(h*ratio))
        return (cv2.resize(image, shape).astype(np.float32)/255,
                cv2.resize(matte, shape).astype(np.float32), (shape[0]/w,shape[1]/h))

    def _pair(self, i):
        cached = self.cache_dir/f'flow-v1-{self.size}-{i:04d}-{self.pairs[i]:04d}.npz' if self.cache_dir else None
        if cached and cached.is_file():
            with np.load(cached,allow_pickle=False) as archive:
                data=archive['data'];scale=archive['scale']
            if data.ndim!=3 or data.shape[2]!=7 or max(data.shape[:2])>self.size or scale.shape!=(2,) or not np.isfinite(data).all():
                raise ValueError('Invalid local motion cache; preserve the capture and create a new job')
            self.confidence[i]=float(data[...,2].sum()/max(1,(data[...,6]>.8).sum()))
            return data,tuple(scale)
        a,ma,scale = self._image(i)
        b,mb,_ = self._image(self.pairs[i])
        flow,valid = checked_flow(a,b,ma,mb)
        self.confidence[i] = float(valid.sum()/max(1,(ma>.8).sum()))
        data=np.concatenate([flow,valid[...,None],a,ma[...,None]],-1)
        if cached:
            temporary=cached.with_suffix('.tmp')
            buffer=io.BytesIO();np.savez(buffer,data=data,scale=np.asarray(scale))
            temporary.write_bytes(buffer.getbuffer())
            temporary.replace(cached)
        return data, scale

    def loss(self, scene, index):
        if index not in self.pairs:
            return scene.means.sum()*0
        data, scale = self.pair(index)
        other = self.pairs[index]
        xyz, opacity = scene.at(index/self.fps)
        xyz_b, opacity_b = scene.at(other/self.fps)
        ids = ((opacity.detach()>.05)&(opacity_b.detach()>.05)).nonzero().flatten()
        ids = ids[::max(1,(len(ids)+32767)//32768)]
        if not len(ids):
            return scene.means.sum()*0
        def project(points, camera):
            view = torch.as_tensor(camera.viewmat,device=points.device)
            k = torch.as_tensor(camera.intrinsics,device=points.device)
            p = points@view[:3,:3].T+view[:3,3]
            if getattr(camera,'camera_model','ortho')=='pinhole':p=torch.cat([p[:,:2]/p[:,2:3].clamp_min(1e-5),p[:,2:3]],dim=1)
            return (p[:,:2]*k.diag()[:2]+k[:2,2])*points.new_tensor(scale)
        uv = project(xyz[ids],self.cameras[index])
        uv_b = project(xyz_b[ids],self.cameras[other])
        h,w = data.shape[:2]
        grid = uv.detach()/uv.new_tensor([w-1,h-1])*2-1
        sampled = F.grid_sample(torch.as_tensor(data,device=xyz.device).permute(2,0,1)[None],
            grid[None,None],align_corners=True,padding_mode='zeros')[0,:,0].T
        weight = sampled[:,2]*torch.sqrt(opacity[ids]*opacity_b[ids]).detach()
        if getattr(self.cameras[index],'camera_model','ortho')=='pinhole':
            def in_front(points,camera):
                view=points.new_tensor(camera.viewmat)
                return (points@view[:3,:3].T+view[:3,3])[:,2]>1e-5
            weight=weight*in_front(xyz[ids],self.cameras[index])*in_front(xyz_b[ids],self.cameras[other])
        error = (uv_b-uv-sampled[:,:2])/max(w,h)
        motion = F.smooth_l1_loss(error,torch.zeros_like(error),beta=.01,reduction='none').mean(-1)
        # A weak source-color anchor discourages compensating a bad fit with
        # saturated individual splats. It is NOT novel-view appearance evidence.
        color = F.smooth_l1_loss(scene.colors[ids],sampled[:,3:6],beta=.1,reduction='none').mean(-1)
        return ((motion+.025*color)*weight).sum()/weight.sum().clamp_min(1)
