"""Source-observation finishing and mobile recovery, without changing the format.

These are explicitly IN-SAMPLE fits, after checkpoint-selection validation.
Intermediate timestamps and unseen viewpoints do not acquire ground truth here.
"""
from dataclasses import dataclass, asdict
from functools import lru_cache
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from app.workers.spacetime_model import SpacetimeModel
from app.workers.smplx_photometric import _load_target, _dssim, OrthographicCamera
from app.workers.spacetime_refine import image_diagnostics
from app.workers.fidelity_training import crop_target, foreground_spill_loss, fingerprint, read_checkpoint, write_checkpoint
from app.workers.fidelity_motion import MotionSupervisor


def save_finish_checkpoint(path, data, *, asynchronous, final=False):
    """Tolerate a long-lived worker that imported the pre-async training module.

    Never reload a module underneath an active CUDA worker. The original atomic
    synchronous writer is a safe compatibility fallback, not a skipped save.
    """
    from app.workers import fidelity_training as checkpoint_io
    submit = getattr(checkpoint_io, 'submit_checkpoint', None)
    if asynchronous and submit is not None:
        return submit(path, data, force=final)
    checkpoint_io.write_checkpoint(path, data)
    return True


def flush_finish_checkpoint(path):
    from app.workers import fidelity_training as checkpoint_io
    flush = getattr(checkpoint_io, 'flush_checkpoint', None)
    if flush is not None:
        flush(path)


@dataclass(frozen=True)
class FinishConfig:
    version: int = 1
    iterations: int = 4000
    mobile: bool = False
    scale_limit: float = .85
    render_size: int = 2048
    detail_size: int = 4096
    patch_size: int = 768
    seed: int = 20261016
    camera_model: str = 'ortho'


def observation_loss(image, pa, target, alpha):
    fg=alpha.sum().clamp_min(1);bg=(1-alpha).sum().clamp_min(1)
    error=(image-target).abs();ae=(pa-alpha).abs()
    rgb=.8*(error*alpha).sum()/(3*fg)+.2*(error*(1-alpha)).sum()/(3*bg)
    silhouette=.5*((ae*alpha).sum()/fg+(ae*(1-alpha)).sum()/bg)
    matte=alpha.permute(0,3,1,2)
    band=(F.max_pool2d(matte,5,1,2)+F.max_pool2d(-matte,5,1,2)).permute(0,2,3,1)
    return (.8*rgb+.15*_dssim(image,target)+.4*silhouette+
            .3*foreground_spill_loss(pa,alpha)+.12*((pa-alpha).abs()*band).sum()/band.sum().clamp_min(1))


def constrain(scene, original, fps, config):
    """Measured bounded support, not a viewer-wide sharpening effect."""
    with torch.no_grad():
        scene.colors.clamp_(0,1);scene.sh_rest.zero_();scene.opacity_logits.clamp_(-7,7)
        maximum=torch.clamp(original['log_scales']+np.log(config.scale_limit),min=np.log(.0002))
        scene.log_scales.copy_(torch.minimum(scene.log_scales.clamp_min(np.log(.0002)),maximum))
        if not config.mobile:
            scene.time_centers.copy_(torch.clamp(scene.time_centers,
                original['time_centers']-.25/fps,original['time_centers']+.25/fps))
            scene.log_time_scales.clamp_(np.log(.75/fps),np.log(max(1.5/fps,.08)))


def refit(rows,paths,masks,cameras,indices,fps,output,config,progress=lambda p,m:None):
    if (config.iterations<1 or not 0<config.scale_limit<=2 or not indices or
        not np.isfinite(fps) or fps<=0 or not paths or len(paths)!=len(masks) or len(paths)!=len(cameras) or
        config.render_size<64 or config.detail_size<64 or config.patch_size<1 or
        any(not isinstance(i,(int,np.integer)) or i<0 or i>=len(paths) for i in indices)):
        raise ValueError('Invalid source finishing configuration')
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    identity=hashlib.sha256((fingerprint(paths,config,fps)+hashlib.sha256(rows.tobytes()).hexdigest()+
        json.dumps(indices)+hashlib.sha256(b''.join(np.asarray(x).tobytes() for pair in cameras for x in pair)).hexdigest()).encode()).hexdigest()
    checkpoint=read_checkpoint(output/'optimizer.pt',identity)
    from app.workers.gsplat_runtime import get_rasterization
    rasterize=get_rasterization();scene=SpacetimeModel(rows,'cuda')
    original={k:v.detach().clone() for k,v in scene.named_parameters()}
    rates=dict(means=.0002,velocities=.0005,quaternions=.0002,log_scales=.001,
               colors=.004,sh_rest=0,opacity_logits=.015,time_centers=.00005,log_time_scales=.0002)
    if config.mobile:
        for name in ('velocities','time_centers','log_time_scales','quaternions','sh_rest'):
            getattr(scene,name).requires_grad_(False)
        rates['means']=.0001
    else:
        # Retain coverage while tightening the initial footprint. Optimization
        # subsequently learns opacity, not a permanent blanket gain in playback.
        with torch.no_grad():
            scene.log_scales.add_(np.log(config.scale_limit))
            a=scene.opacity_logits.sigmoid()
            scene.opacity_logits.copy_(torch.logit((1-(1-a)**(1/config.scale_limit**2)).clamp(1e-4,1-1e-4)))
    optimizer=torch.optim.Adam([{'params':[p],'lr':rates[n]} for n,p in scene.named_parameters() if p.requires_grad])
    rng=np.random.default_rng(config.seed);start=0;best_score=float('inf');best_state=None;best_step=0
    if checkpoint:
        scene.load_state_dict(checkpoint['scene']);optimizer.load_state_dict(checkpoint['optimizer'])
        start=checkpoint['step'];rng.bit_generator.state=json.loads(checkpoint['rng'])
        best_state=checkpoint['best_state'];best_score=checkpoint['best_score'];best_step=checkpoint['best_step']
    constrain(scene,original,fps,config)
    if config.camera_model not in ('ortho','pinhole'):raise ValueError('Unknown finishing camera model')
    if config.camera_model=='pinhole':
        from app.workers.sharp_adapter import PerspectiveCamera
        cams=[PerspectiveCamera(np.asarray(v),np.asarray(k)) for v,k in cameras]
    else:cams=[OrthographicCamera(np.asarray(v),np.asarray(k),0) for v,k in cameras]
    # All valid observations now supervise the final asset. This must NEVER be
    # described as held-out validation in reports or the UI.
    motion=None if config.mobile else MotionSupervisor(paths,masks,cams,indices,fps,cache_dir=output/'motion')
    with Image.open(paths[0]) as first:
        cache_count=max(2,min(128,1024**3//max(1,first.width*first.height*16))) if config.version>=2 else 2
        source_size=np.asarray([first.width,first.height])
    cleanup_poses=[]
    encoded=None
    if config.version>=3:
        from app.workers.fidelity_cleanup import encoded_observations
        encoded=encoded_observations(paths,masks)
        if motion is not None:
            motion.encoded=encoded
            # <=~600 MiB at the fixed 384px flow scale; avoids repeatedly
            # opening hundreds of tiny files on removable exFAT storage.
            motion.pair=lru_cache(maxsize=256)(motion._pair)
        observation_file=paths[0].parent/'observations.json'
        if observation_file.is_file():cleanup_poses=json.loads(observation_file.read_text()).get('poses',[])
    @lru_cache(maxsize=cache_count)
    def target(index,size):
        frame,mask=paths[index],None
        if encoded is not None:
            frame=io.BytesIO(encoded[0][index])
            with Image.open(io.BytesIO(encoded[1][index])) as decoded_mask:
                mask=np.asarray(decoded_mask,np.float32)/65535
        else:mask=masks[index]
        rgb,a,_,(h,w),(cx,cy),(sx,sy)=_load_target(frame,mask,size,precise_alpha=True)
        k=cams[index].intrinsics.copy();k[0,2]-=cx;k[1,2]-=cy;k[0]*=sx;k[1]*=sy
        return rgb,a,k,w,h
    def render(index,patch=False):
        size=config.detail_size if patch else config.render_size
        values=target(index,max(64,min(size,int(source_size.max()))) if config.version>=3 else size)
        if patch:
            focus=None
            if config.version>=3 and index<len(cleanup_poses):
                from app.workers.fidelity_training import detail_focus_points
                k=values[2];base=cams[index].intrinsics
                scale=np.asarray([k[0,0]/base[0,0],k[1,1]/base[1,1]])
                origin=base[:2,2]-k[:2,2]/scale
                focus=detail_focus_points(cleanup_poses[index],source_size,origin,scale)
            values=crop_target(values,rng,min(config.patch_size,384) if config.version>=3 else config.patch_size,focus_points=focus)
        rgb,a,k,w,h=values
        im,pa=scene.render(rasterize,index/fps,torch.as_tensor(cams[index].viewmat,device='cuda'),
            torch.as_tensor(k,device='cuda'),w,h,sh_degree=0,camera_model=config.camera_model)
        return im,pa,torch.as_tensor(rgb[None],device='cuda'),torch.as_tensor(a[None,...,None],device='cuda')
    def evaluate():
        scores=[]
        with torch.no_grad():
            for i in indices:
                im,pa,rgb,a=render(i)
                mse=((im-rgb).square()*a).sum()/(3*a.sum().clamp_min(1))
                scores.append(dict(frame=i,loss=float(observation_loss(im,pa,rgb,a)),
                    masked_psnr_db=float(-10*torch.log10(mse.clamp_min(1e-10))),
                    alpha_iou=float(((pa>.5)&(a>.5)).sum()/((pa>.5)|(a>.5)).sum().clamp_min(1)),
                    **image_diagnostics(pa,a)))
        return dict(frames=scores,**{k:float(np.mean([s[k] for s in scores])) for k in scores[0] if k!='frame'})
    before=checkpoint['before'] if checkpoint else evaluate()
    hardest=[s['frame'] for s in sorted(before['frames'],key=lambda x:-x['loss'])[:max(1,len(indices)//8)]]
    if best_state is None:
        best_state={k:v.detach().cpu().clone() for k,v in scene.state_dict().items()};best_score=before['loss']
    for step in range(start,config.iterations):
        # Keep every observation represented while spending extra steps on the
        # worst motion/occlusion moments; no fabricated intermediate RGB targets.
        index=int(rng.choice(hardest if step%3==0 else indices))
        optimizer.zero_grad(set_to_none=True)
        im,pa,rgb,a=render(index,patch=step%3==2)
        total=observation_loss(im,pa,rgb,a)
        if config.version>=2:
            from app.workers.fidelity_metrics import detail_gradient_loss
            total+=.1*detail_gradient_loss(im,rgb,a)
        if config.version>=3:
            # Explicit isolated experiment only; baseline v1/v2 math is intact.
            from app.workers.fidelity_cleanup import source_support_prior
            full_rgb,full_a,full_k,_,_=target(index,max(64,min(config.render_size,int(source_size.max()))))
            total+=source_support_prior(scene,index/fps,
                torch.as_tensor(cams[index].viewmat,device='cuda'),torch.as_tensor(full_k,device='cuda'),
                torch.as_tensor(full_rgb[None],device='cuda'),torch.as_tensor(full_a[None,...,None],device='cuda'))
        total+=.5*(scene.means-original['means']).square().mean()
        total+=.01*(scene.velocities-original['velocities']).square().mean()
        if motion is not None:total+=.5*motion.loss(scene,index)
        if not torch.isfinite(total):raise RuntimeError('Non-finite source finishing loss')
        total.backward();torch.nn.utils.clip_grad_norm_(scene.parameters(),5);optimizer.step()
        constrain(scene,original,fps,config)
        if (step+1)%50==0:progress((step+1)/config.iterations,f"{'Pico recovery' if config.mobile else 'All-observation Fidelity finishing'} {step+1}/{config.iterations}")
        if (step+1)%400==0 or step+1==config.iterations:
            score=evaluate()['loss']
            if score<best_score:
                best_score=score;best_step=step+1;best_state={k:v.detach().cpu().clone() for k,v in scene.state_dict().items()}
            if config.version<2 or (step+1)%1600==0 or step+1==config.iterations:
                save_finish_checkpoint(output/'optimizer.pt',dict(version=1,identity=identity,step=step+1,
                    scene=scene.state_dict(),optimizer=optimizer.state_dict(),best_state=best_state,best_score=best_score,
                    best_step=best_step,before=before,rng=json.dumps(rng.bit_generator.state)),
                    asynchronous=config.version>=2, final=step+1==config.iterations)
    scene.load_state_dict(best_state)
    flush_finish_checkpoint(output/'optimizer.pt')
    after=evaluate();result=scene.rows()
    summary=dict(config=asdict(config),selected_step=best_step,resumed_from_step=start,
        diagnostic_scope='All-observation in-sample fit; not withheld validation or novel-view ground truth',
        observed_indices=indices,before=before,after=after)
    (output/'report.json').write_text(json.dumps(summary,indent=2))
    del scene,optimizer;torch.cuda.empty_cache()
    return result,summary
