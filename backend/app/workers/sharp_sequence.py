"""Training-only SHARP keyframes and native temporal seeds; no renderer changes."""
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
import cv2
from PIL import Image
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from app.workers.sharp_adapter import convert_gaussians,camera_for_image,foreground_ids,keyframe_indices,project_numpy

ROOT=Path('C:/Users/kris/Desktop/Sharptd/ml-sharp')
PYTHON=Path('C:/Users/kris/miniconda3/envs/sharp/python.exe')
WEIGHTS=Path('C:/Users/kris/.cache/torch/hub/checkpoints/sharp_2572gikvuh.pt')

def check_available():
    if not all(p.exists() for p in (ROOT/'src/sharp',PYTHON,WEIGHTS)):
        raise RuntimeError('Local SHARP environment, source and weights are required; no fallback or download')

def estimate_focal(fits,cameras,train_ids,width,height):
    """One regularized perspective fit using training body geometry only.

    Absolute focal/depth are weakly identifiable from monocular bodies. Report
    this as an estimated prior, never calibration or metric ground truth.
    """
    ids=train_ids[::max(1,len(train_ids)//12)];points=[];targets=[]
    for i in ids:
        xyz=fits[i].joints@cameras[i].viewmat[:3,:3].T
        xyz[:,2]-=np.median(xyz[:,2])
        points.append(xyz)
        uv,_=project_numpy(fits[i].joints,cameras[i]);targets.append(uv)
    pts=np.concatenate(points);uv=np.concatenate(targets);s=float(np.median([cameras[i].intrinsics[0,0] for i in ids]))
    prior=float(max(width,height));center=np.array([width/2,height/2])
    def loss(x):
        focal=np.exp(x[0]);z=focal/s+pts[:,2]
        predicted=pts[:,:2]/np.maximum(z[:,None],.1)*focal+center
        return np.r_[(predicted-uv).ravel()/max(width,height),.02*(x[0]-np.log(prior))]
    fit=least_squares(loss,[np.log(prior)],bounds=([np.log(prior*.5)],[np.log(prior*3)]),loss='soft_l1')
    return float(np.exp(fit.x[0]))

def infer(paths,masks,poses,fps,config,fits,cameras,train_ids,progress):
    """Caller owns shared GPU lock. Child exits before trainer allocates CUDA."""
    import imageio_ffmpeg
    import torch
    check_available();folder=Path(config.sharp_cache);folder.mkdir(parents=True,exist_ok=True)
    video=Path(config.source_video)
    if not video.is_file():raise ValueError('SHARP requires retained original video, not recovered foreground targets')
    ids=keyframe_indices(train_ids,fps)
    with Image.open(paths[0]) as im:w,h=im.size
    focal=estimate_focal(fits,cameras,train_ids,w,h)
    focal_source='regularized_training_body_estimate'
    # An orthographic body fit cannot identify physical focal length. Explicit
    # research priors must use a separate cache/checkpoint identity, never reuse
    # the bound-saturated estimate as though it were a calibrated camera.
    prior_file=folder/'camera-prior.json'
    if prior_file.is_file():
        prior=json.loads(prior_file.read_text())
        focal=float(prior['focal_px'])
        if not np.isfinite(focal) or not .5*max(w,h)<=focal<=3*max(w,h):
            raise ValueError('Invalid research focal prior')
        focal_source='explicit_uncalibrated_research_prior'
    identity=dict(version=1,video=str(video.resolve()),video_size=video.stat().st_size,
        video_mtime_ns=video.stat().st_mtime_ns,start=config.source_start,fps=fps,keyframes=ids,
        focal_px=focal,training_indices=train_ids,held_out_excluded=True,research_only=True)
    if prior_file.is_file():identity['focal_source']=focal_source
    identity_file=folder/'sequence.json'
    if identity_file.exists() and json.loads(identity_file.read_text())!=identity:raise ValueError('SHARP sequence identity changed')
    identity_file.write_text(json.dumps(identity,indent=2))
    reader=imageio_ffmpeg.read_frames(str(video),pix_fmt='rgb24',
        input_params=['-protocol_whitelist','file,pipe','-ss',str(config.source_start)],
        output_params=['-vf',f'fps={fps}','-frames:v',str(len(paths))])
    try:
        meta=next(reader)
        if tuple(meta['size'])!=(w,h):raise ValueError('Original RGB and masks have different dimensions')
        for i,raw in enumerate(reader):
            if i in ids:
                path=folder/f'original-{i:04d}.png'
                if not path.exists():Image.fromarray(np.frombuffer(raw,np.uint8).reshape(h,w,3)).save(path)
    finally:reader.close()
    request=dict(sharp_root=str(ROOT),checkpoint=str(WEIGHTS),frames=[dict(index=i,image=str(folder/f'original-{i:04d}.png'),
        output=str(folder/f'geometry-{i:04d}.npz'),focal_px=focal) for i in ids])
    req=folder/'request.json';req.write_text(json.dumps(request,indent=2))
    gc.collect();torch.cuda.empty_cache()
    progress(.24,f'SHARP: full-resolution geometry for {len(ids)} training keyframes; held-out frames excluded')
    with (folder/'inference.log').open('a') as log:
        result=subprocess.run([str(PYTHON),str(Path(__file__).with_name('sharp_inference.py')),str(req)],
            stdout=log,stderr=subprocess.STDOUT,creationflags=0x08000000 if os.name=='nt' else 0,timeout=3600)
    if result.returncode:raise RuntimeError(f'SHARP inference failed (exit {result.returncode}). Cache retained at {folder}; no fallback or quality reduction.')
    return ids,focal

def initialize(paths,masks,poses,fits,cameras,train_ids,fps,config,progress):
    ids,focal=infer(paths,masks,poses,fps,config,fits,cameras,train_ids,progress)
    folder=Path(config.sharp_cache)
    with Image.open(paths[0]) as im:w,h=im.size
    camera=camera_for_image(w,h,focal)
    # Shared metric-ish scale from training body extents; no per-frame recentering.
    clouds=[];body_heights=[];sharp_heights=[];depth_stats=[]
    for i in ids:
        with np.load(folder/f'geometry-{i:04d}.npz',allow_pickle=False) as data:rows=convert_gaussians(data,time=i/fps,sigma_time=.08)
        keep=foreground_ids(rows,camera,np.asarray(masks[i]))
        if len(keep)<64:raise ValueError(f'SHARP found too little foreground at keyframe {i}')
        rows=rows[keep]
        if (folder/'enable-subject-depth-v1.json').is_file():
            from app.workers.sharp_adapter import subject_depth_ids
            keep,stats=subject_depth_ids(rows,camera)
            rows=rows[keep];depth_stats.append(dict(frame=i,**stats))
        clouds.append(rows)
        sharp_heights.append(np.ptp(np.quantile(rows[:,1],[.02,.98])))
        body_heights.append(np.ptp(np.quantile(fits[i].vertices[:,1],[.02,.98])))
    scale=float(np.median(np.asarray(body_heights)/np.maximum(sharp_heights,1e-6)))
    if not np.isfinite(scale) or not .02<scale<50:raise ValueError('SHARP scale alignment is invalid')
    for rows in clouds:rows[:,:3]*=scale;rows[:,10:13]*=scale
    # A single origin shift keeps models close to zero for existing viewers.
    center=np.median(np.concatenate([r[::max(1,len(r)//1000),:3] for r in clouds]),axis=0)
    center[1]=0
    for rows in clouds:rows[:,:3]-=center
    view=camera.viewmat.copy();view[:3,3]=view[:3,:3]@center
    camera=type(camera)(view,camera.intrinsics)
    rng=np.random.default_rng(config.seed)
    count=min(config.samples_per_segment,int(config.max_points*config.initial_budget_fraction)//len(ids))
    if count<64:raise ValueError('Insufficient SHARP initialization budget')
    selected=[];motion_stats=[]
    from app.workers.fidelity_motion import checked_flow
    for n,(i,cloud) in enumerate(zip(ids,clouds)):
        # Distribute capacity spatially, rather than taking only high-opacity cores.
        pick=rng.choice(len(cloud),size=min(count,len(cloud)),replace=False);rows=cloud[pick].copy()
        if len(rows)<count:raise ValueError('Too few SHARP foreground primitives for requested seed budget')
        accepted=np.zeros(count,bool)
        if n+1<len(ids):
            j=ids[n+1];other=clouds[n+1]
            with Image.open(folder/f'original-{i:04d}.png') as im:a=np.array(im,np.float32)/255
            with Image.open(folder/f'original-{j:04d}.png') as im:b=np.array(im,np.float32)/255
            ratio=min(1.,768/max(w,h));size=(round(w*ratio),round(h*ratio))
            flow,valid=checked_flow(cv2.resize(a,size),cv2.resize(b,size),cv2.resize(np.asarray(masks[i]),size),cv2.resize(np.asarray(masks[j]),size))
            uv,_=project_numpy(rows[:,:3],camera);uv_other,_=project_numpy(other[:,:3],camera)
            xy=np.rint(uv*ratio).astype(int);xy[:,0]=xy[:,0].clip(0,size[0]-1);xy[:,1]=xy[:,1].clip(0,size[1]-1)
            target=uv+flow[xy[:,1],xy[:,0]]/ratio
            distance,match=cKDTree(uv_other).query(target)
            pa=rows[:,:3]@view[:3,:3].T+view[:3,3];pb=other[match,:3]@view[:3,:3].T+view[:3,3]
            accepted=(valid[xy[:,1],xy[:,0]]>.5)&(distance<2/ratio)&(abs(pa[:,2]-pb[:,2])<np.maximum(.08,pa[:,2]*.04))
            accepted &= np.abs(rows[:,13:16]-other[match,13:16]).mean(1)<.12
            rows[accepted,3:6]=(other[match[accepted],:3]-rows[accepted,:3])/((j-i)/fps)
            rows[accepted,27]=min(.08,(j-i)/fps*.5)
        rows[~accepted,27]=max(.75/fps,.035)
        selected.append(rows);motion_stats.append(dict(frame=i,accepted=int(accepted.sum()),seed_count=len(rows)))
    rows=np.concatenate(selected)
    # Samples are only used for a fixed global floor estimate; SHARP has no
    # cross-keyframe vertex topology and must not receive topology color loss.
    samples=rows[None,:,:3].copy();centers=np.array(ids,np.float32)/fps
    receipts=[json.loads((folder/f'geometry-{i:04d}.json').read_text()) for i in ids]
    provenance=dict(initialization_provider='sharp',camera_model='pinhole',focal_px=focal,
        focal_source=json.loads((folder/'sequence.json').read_text()).get('focal_source','regularized_training_body_estimate'),scale=scale,origin_shift=center.tolist(),
        focal_estimate_at_bound=bool(focal<=max(w,h)*.501 or focal>=max(w,h)*2.999),
        intrinsics=camera.intrinsics.tolist(),world_to_camera=camera.viewmat.tolist(),
        checkpoint_sha256=receipts[0]['checkpoint_sha256'],sharp_revision=receipts[0]['sharp_revision'],
        sharp_source_sha256=receipts[0]['sharp_source_sha256'],
        frames=[{k:r[k] for k in ('index','source_sha256','output_sha256')} for r in receipts],
        keyframes=ids,flow_depth_consistency=motion_stats,subject_depth_filter=depth_stats,source_cache=str(folder),research_only=True)
    (folder/'initialization.json').write_text(json.dumps(provenance,indent=2))
    return rows,samples,centers,count,[camera for _ in paths]
