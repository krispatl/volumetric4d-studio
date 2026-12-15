"""Fidelity MV1: one native 4D model supervised by every calibrated camera.

Separate from monocular fitting/finishing. No orthographic camera substitution,
per-camera model concatenation, or source-view repainting after training.
"""
import gc
import json
import time
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from scipy.spatial.transform import Rotation

from app.camera_calibration import fingerprint
from app.workers.spacetime_model import SpacetimeModel, save_model
from app.workers.multiview_geometry import triangulate, hull_seed


@dataclass(frozen=True)
class MultiConfig:
    iterations: int = 16000
    max_points: int = 400000
    patch_size: int = 768
    render_size: int = 1536
    detail_size: int = 4096
    segment_seconds: float = .1
    checkpoint_every: int = 800
    refine_every: int = 400
    seed: int = 20261020
    fidelity: bool = True
    fidelity_revision: str = 'MV1'


class Targets:
    def __init__(self,views,cameras):
        self.views=views;self.cameras=cameras
        pixels=max(c['image_size'][0]*c['image_size'][1] for c in cameras.values())
        # Bound decoded CPU cache by source pixels; tiny fixtures/low-res views
        # need not repeatedly reopen files on removable media.
        self.get=lru_cache(maxsize=max(2,min(128,256*1024**2//max(1,pixels*16))))(self._get)

    def _get(self,key,index,size):
        view=self.views[key];camera=self.cameras[key]
        with Image.open(view['frame_paths'][index]) as image:rgb=np.asarray(image.convert('RGB'),np.float32)/255
        alpha=np.asarray(view['masks'][index],np.float32)
        h,w=alpha.shape
        if rgb.shape!=(h,w,3) or [w,h]!=camera['image_size']:raise ValueError('Observation dimensions do not match calibrated lens')
        k=np.asarray(camera['intrinsics'],np.float32);d=np.asarray(camera['distortion'],np.float32)
        # Remap premultiplied color and alpha together: no colored edge leakage.
        rgb=cv2.undistort(rgb*alpha[...,None],k,d,None,k)
        alpha=np.clip(cv2.undistort(alpha,k,d,None,k),0,1)
        scale=min(1.,size/max(w,h));nw,nh=max(1,round(w*scale)),max(1,round(h*scale))
        rgb=cv2.resize(rgb,(nw,nh),interpolation=cv2.INTER_AREA);alpha=cv2.resize(alpha,(nw,nh),interpolation=cv2.INTER_AREA)
        k=k.copy();k[0]*=nw/w;k[1]*=nh/h
        return rgb,alpha,k,nw,nh


def initialize(views,cameras,train_ids,fps,config,targets,progress):
    rng=np.random.default_rng(config.seed);keys=list(views)
    centers=sorted(set(min(train_ids,key=lambda i:abs(i/fps-t)) for t in np.arange(0,(len(views[keys[0]]['frame_paths'])-1)/fps+1e-6,config.segment_seconds)))
    if len(centers)<2:raise ValueError('Need at least two temporal segments')
    per_segment=max(128,int(config.max_points*.5)//len(centers));rows=[];diagnostics=[]
    for j,index in enumerate(centers):
        joints,error=triangulate({key:views[key]['poses'][index] for key in keys},cameras)
        low=joints.min(0)-.25;high=joints.max(0)+.25
        full={}
        for key in keys:
            rgb,a,_,_,_=targets.get(key,index,4096)
            full[key]=(rgb/np.maximum(a[...,None],1e-6),a)
        xyz,color,radius=hull_seed(full,cameras,(low,high),per_segment,rng)
        row=np.zeros((len(xyz),28),np.float32);row[:,:3]=xyz;row[:,9]=1
        row[:,10:13]=radius;row[:,13:16]=color;row[:,25]=.45
        row[:,26]=index/fps;row[:,27]=max(1/fps,config.segment_seconds*.65)
        rows.append(row);diagnostics.append(dict(frame=index,points=len(row),triangulation_p95_px=error))
        progress(.22+.1*(j+1)/len(centers),f'Calibrated silhouette initialization {j+1}/{len(centers)}')
    return np.concatenate(rows),diagnostics


def observation_split(views):
    lengths={len(v['frame_paths']) for v in views.values()}
    if len(lengths)!=1 or min(lengths)<10:raise ValueError('Every camera needs the same shared timeline, at least ten observations')
    valid=[i for i in range(next(iter(lengths))) if all(v['poses'][i].get('detected') for v in views.values())]
    if len(valid)<10:raise ValueError('Need ten jointly visible subject observations; choose a clearer shared range')
    held=valid[4:-1:5];train=[i for i in valid if i not in held]
    return train,held


def summarize_evaluation(rows):
    """Retain per-camera evidence alongside unweighted observation averages."""
    if not rows:raise ValueError('Evaluation requires observations')
    names=('loss','masked_psnr_db','foreground_ssim','alpha_iou','boundary_f1_2px','alpha_spill_per_foreground_pixel')
    return dict(frames=rows,**{key:float(np.mean([row[key] for row in rows])) for key in names})


def train_multiview(views,cameras,output,fps,identity,config=None,progress=None,*,initial_rows=None):
    config=config or MultiConfig();progress=progress or (lambda *_:None)
    patch=config.patch_size
    while True:
        try:return _train(views,cameras,Path(output),fps,identity,config,progress,patch,initial_rows)
        except torch.OutOfMemoryError:
            gc.collect();torch.cuda.empty_cache()
            if patch<=256:raise
            patch=max(256,patch//2)
            progress(.3,f'GPU pressure: retrying from checkpoint with {patch}px patches; model budget retained')


def _train(views,cameras,output,fps,identity,config,progress,patch,initial_rows):
    from app.workers.fidelity_training import crop_target, read_checkpoint, write_checkpoint, foreground_spill_loss, fidelity_scale_loss
    from app.workers.spacetime_refine import AdaptiveRefiner, image_diagnostics
    from app.workers.smplx_photometric import _dssim
    from app.workers.fidelity_metrics import detail_gradient_loss,foreground_ssim
    from app.workers.gsplat_runtime import get_rasterization
    if set(views)!=set(cameras) or not 2<=len(views)<=4:raise ValueError('Every camera must provide observations and calibration')
    if not torch.cuda.is_available():raise RuntimeError('Multi-camera Fidelity requires CUDA')
    if not 1<=fps<=30 or config.iterations<1 or not 128<=config.max_points<=1200000:raise ValueError('Invalid multi-camera training configuration')
    output.mkdir(parents=True,exist_ok=True);keys=list(views);train,held=observation_split(views)
    identity=fingerprint(dict(input=identity,config=asdict(config),train=train,held=held))
    checkpoint_path=output/'multiview_checkpoint.pt';checkpoint=read_checkpoint(checkpoint_path,identity)
    targets=Targets(views,cameras);rng=np.random.default_rng(config.seed)
    started=time.perf_counter();torch.manual_seed(config.seed);torch.cuda.reset_peak_memory_stats()
    if checkpoint:rows=checkpoint['rows'].numpy();initialization=checkpoint['initialization']
    elif initial_rows is not None:rows=initial_rows;initialization=[]
    else:rows,initialization=initialize(views,cameras,train,fps,config,targets,progress)
    scene=SpacetimeModel(rows,'cuda');rasterize=get_rasterization()
    rates=dict(means=.0005,velocities=.001,quaternions=.0005,log_scales=.003,colors=.008,sh_rest=0.,opacity_logits=.01,time_centers=.0003,log_time_scales=.001)
    optimizer=torch.optim.Adam([dict(params=[p],lr=rates[name]) for name,p in scene.named_parameters()])
    prior={name:p.detach().clone() for name,p in scene.named_parameters()};lineage=torch.arange(len(rows),device='cuda')
    refiner=AdaptiveRefiner(len(rows),'cuda',config.max_points,4.,.0008,True,(len(views[keys[0]]['frame_paths'])-1)/fps,min_temporal_scale=1.5/fps)
    events=[];counts={key:0 for key in keys};start=0
    if checkpoint:
        for group,(name,p) in zip(optimizer.param_groups,checkpoint['scene'].items(),strict=True):
            parameter=torch.nn.Parameter(p.to('cuda'));setattr(scene,name,parameter);group['params']=[parameter]
        optimizer.load_state_dict(checkpoint['optimizer']);prior={k:v.to('cuda') for k,v in checkpoint['prior'].items()}
        lineage=checkpoint['lineage'].to('cuda');refiner.reset(len(lineage))
        for k,v in checkpoint['refiner'].items():setattr(refiner,k,v.to('cuda'))
        start=checkpoint['step'];counts=checkpoint['counts'];events=checkpoint['events'];rng.bit_generator.state=json.loads(checkpoint['rng'])
    def render(key,index,training=False,step=0):
        detail=training and step>=config.iterations*.4 and step%3!=0
        size=config.detail_size if detail else min(config.render_size,768 if training and step<config.iterations*.2 else config.render_size)
        target=targets.get(key,index,size)
        # Every training render is bounded under OOM retries; capacity is not reduced.
        if training:target=crop_target(target,rng,patch)
        rgb,a,k,w,h=target
        image,alpha,info=scene.render(rasterize,index/fps,torch.tensor(cameras[key]['world_to_camera'],device='cuda',dtype=torch.float32),
            torch.as_tensor(k,device='cuda'),w,h,camera_model='pinhole',sh_degree=0,absgrad=training and step<config.iterations*.75,return_info=True)
        return image,alpha,torch.as_tensor(rgb[None],device='cuda'),torch.as_tensor(a[None,...,None],device='cuda'),info
    def loss(image,pa,rgb,a):
        fg=a.sum().clamp_min(1);bg=(1-a).sum().clamp_min(1);difference=(image-rgb).abs();ae=(pa-a).abs()
        return .8*(.8*(difference*a).sum()/(3*fg)+.2*(difference*(1-a)).sum()/(3*bg))+.15*_dssim(image,rgb)+.15*((ae*a).sum()/fg+(ae*(1-a)).sum()/bg)+.16*foreground_spill_loss(pa,a)+.1*detail_gradient_loss(image,rgb,a)
    def evaluate(indices):
        rows_eval=[]
        with torch.no_grad():
            for key in keys:
                for index in indices:
                    image,pa,rgb,a,_=render(key,index)
                    mse=((image-rgb).square()*a).sum()/(3*a.sum().clamp_min(1))
                    predicted=pa>.5;expected=a>.5
                    iou=float((predicted&expected).sum()/(predicted|expected).sum().clamp_min(1))
                    rows_eval.append(dict(camera=key,frame=index,loss=float(loss(image,pa,rgb,a)),masked_psnr_db=float(-10*torch.log10(mse.clamp_min(1e-10))),
                        alpha_iou=iou,foreground_ssim=float(foreground_ssim(image,rgb,a)),**image_diagnostics(pa,a)))
        return summarize_evaluation(rows_eval)
    eval_train=train[::max(1,len(train)//4)];eval_held=held[::max(1,len(held)//6)]
    initial=checkpoint['initial'] if checkpoint else evaluate(eval_train)
    best=checkpoint['best'] if checkpoint else {k:v.detach().cpu().clone() for k,v in scene.state_dict().items()}
    best_score=checkpoint['best_score'] if checkpoint else evaluate(eval_held)['loss'];best_step=checkpoint['best_step'] if checkpoint else 0
    for step in range(start,config.iterations):
        # Deterministic round-robin cameras guarantees no extra angle is ignored.
        key=keys[step%len(keys)];index=int(rng.choice(train));optimizer.zero_grad(set_to_none=True)
        image,pa,rgb,a,info=render(key,index,True,step)
        total=loss(image,pa,rgb,a)+.01*fidelity_scale_loss(scene,prior)+.1*(scene.means-prior['means']).square().mean()+.005*scene.velocities.square().mean()+.002*(scene.log_time_scales-prior['log_time_scales']).square().mean()
        if not torch.isfinite(total):raise RuntimeError('Non-finite multi-camera training loss')
        total.backward();counts[key]+=1
        if step<config.iterations*.75:refiner.observe(info,scene.at(index/fps)[1].detach())
        torch.nn.utils.clip_grad_norm_(scene.parameters(),5);optimizer.step()
        with torch.no_grad():
            scene.colors.clamp_(0,1);scene.sh_rest.zero_();scene.opacity_logits.clamp_(-7,7)
            scene.log_scales.clamp_(np.log(.0002),np.log(.1));scene.log_scales.copy_(torch.minimum(scene.log_scales,prior['log_scales']+np.log(2)))
            scene.time_centers.copy_(torch.maximum(prior['time_centers']-config.segment_seconds*.25,torch.minimum(prior['time_centers']+config.segment_seconds*.25,scene.time_centers)))
            scene.log_time_scales.clamp_(np.log(.75/fps),np.log(max(1.5/fps,config.segment_seconds*.8)))
        if (step+1)%config.refine_every==0 and step<config.iterations*.75:
            lineage,_,event=refiner.refine(scene,optimizer,prior,lineage,{});events.append(dict(step=step+1,**event))
        if (step+1)%400==0 or step+1==config.iterations:
            score=evaluate(eval_held)['loss']
            if score<best_score:best_score=score;best_step=step+1;best={k:v.detach().cpu().clone() for k,v in scene.state_dict().items()}
        if (step+1)%50==0:progress(.33+.62*(step+1)/config.iterations,f'Joint Fidelity {step+1}/{config.iterations} · {len(keys)} calibrated views')
        if (step+1)%config.checkpoint_every==0 or step+1==config.iterations:
            write_checkpoint(checkpoint_path,dict(version=1,identity=identity,rows=rows,initialization=initialization,initial=initial,step=step+1,scene=scene.state_dict(),optimizer=optimizer.state_dict(),prior=prior,lineage=lineage,counts=counts,events=events,rng=json.dumps(rng.bit_generator.state),
                refiner={n:getattr(refiner,n) for n in ('gradient','observations','radius','visibility')},best=best,best_score=best_score,best_step=best_step))
    if any(n==0 for n in counts.values()):raise RuntimeError('A camera received no training updates; refusing to export')
    for name,value in best.items():setattr(scene,name,torch.nn.Parameter(value.to('cuda')))
    final_train=evaluate(eval_train);validation=evaluate(eval_held)
    for n,key in enumerate(keys):
        with torch.no_grad():
            image,pa,rgb,a,_=render(key,eval_held[0]);tiles=torch.cat([rgb[0]+1-a[0],image[0]+1-pa[0]],dim=1).clamp(0,1)
            Image.fromarray((tiles.cpu().numpy()*255).astype(np.uint8)).save(output/f'validation_white_{n:04d}.png')
            black=torch.cat([rgb[0],image[0]],dim=1).clamp(0,1)
            Image.fromarray((black.cpu().numpy()*255).astype(np.uint8)).save(output/f'validation_{n:04d}.png')
    final=scene.rows();rotation=np.diag([1.,-1.,-1.])
    final[:,:3]=final[:,:3]@rotation;final[:,3:6]=final[:,3:6]@rotation
    final[:,6:10]=(Rotation.from_matrix(rotation)*Rotation.from_quat(final[:,6:10])).as_quat()
    # Stable metric display origin; camera calibration remains in the report.
    offset=np.array([np.median(final[:,0]),np.quantile(final[:,1],.01),np.median(final[:,2])]);final[:,:3]-=offset
    manifest=save_model(output/'scene.4dgs',final,fps,(len(views[keys[0]]['frame_paths'])-1)/fps)
    report=dict(representation='native_4d_conditional_gaussians',source='calibrated_multicamera_human_video',camera_model='calibrated_pinhole',
        training_config=asdict(config),point_count=len(final),camera_training_updates=counts,train_indices=train,held_out_indices=held,
        initial_train=initial,final_train=final_train,final_validation=validation,selected_step=best_step,iterations=config.iterations,
        initialization=initialization,refinement_events=events,cameras=cameras,effective_patch_size=patch,
        display_transform=dict(rotation=rotation.tolist(),translation=(-offset).tolist()),validation_preview_frames=list(range(len(keys))),
        validation_preview_cameras=[dict(image=n,camera=key,frame=eval_held[0]) for n,key in enumerate(keys)],
        checkpoint_available=True,resumed_from_step=start,appearance_model='view_independent_rgb',peak_cuda_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
        seconds=time.perf_counter()-started,validation_scope='All cameras withheld at validation timestamps; checkpoint-selection scores, not independent novel-view ground truth. Recurrent matting shares temporal context.',
        limitations=['Manual synchronization; no rolling-shutter correction','Silhouette hull initialization cannot recover unseen concavities','No monocular finisher applied to calibrated multi-view geometry'])
    (output/'training_report.json').write_text(json.dumps(report,indent=2,allow_nan=False));(output/'manifest.json').write_text(json.dumps(manifest,indent=2))
    progress(1,'Calibrated multi-camera Fidelity exported');return report
