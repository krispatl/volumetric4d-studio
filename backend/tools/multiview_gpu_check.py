"""Real CUDA check with labelled synthetic multi-view data, not a real-rig claim."""
import hashlib
import json
import sys
from dataclasses import replace
from contextlib import closing
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app.jobs import FileLock
from app.paths import SESSIONS_ROOT


def main(root):
    import cv2
    import numpy as np
    import torch
    from PIL import Image
    from app.workers.gsplat_runtime import get_rasterization
    from app.workers.spacetime_model import SpacetimeModel,load_model
    from app.workers.multiview_train import train_multiview,MultiConfig
    root.mkdir(parents=True,exist_ok=False)
    rasterize=get_rasterization();rng=np.random.default_rng(15)
    rows=np.zeros((512,28),np.float32);rows[:,:3]=rng.uniform([-.4,-.6,2],[.4,.6,2.2],(512,3))
    rows[:,3]=.12;rows[:,9]=1;rows[:,10:13]=.035;rows[:,13:16]=rng.uniform(.2,.85,(512,3))
    rows[:,25]=.65;rows[:,26]=.5;rows[:,27]=.4
    scene=SpacetimeModel(rows,'cuda');views={};cameras={}
    for j,key in enumerate(('front','side')):
        folder=root/key;folder.mkdir();view=np.eye(4,dtype=np.float32)
        view[:3,:3]=cv2.Rodrigues(np.array([0.,-.18*j,0.]))[0];view[0,3]=-.35*j
        k=np.array([[65.,0,48],[0,65.,48],[0,0,1]],np.float32)
        cameras[key]=dict(world_to_camera=view.tolist(),intrinsics=k.tolist(),distortion=[0]*5,image_size=[96,96])
        paths=[];masks=[];poses=[]
        for i in range(11):
            with torch.no_grad():image,alpha=scene.render(rasterize,i/10,torch.as_tensor(view,device='cuda'),torch.as_tensor(k,device='cuda'),96,96,camera_model='pinhole',sh_degree=0)
            rgb=image[0].cpu().numpy();a=alpha[0,:,:,0].cpu().numpy();rgb=rgb/np.maximum(a[...,None],1e-6)
            path=folder/f'{i:03d}.png';Image.fromarray(np.rint(np.clip(rgb,0,1)*255).astype(np.uint8)).save(path)
            paths.append(path);masks.append(a);poses.append({'detected':True})
        views[key]=dict(frame_paths=paths,masks=masks,poses=poses)
    del scene;torch.cuda.empty_cache()
    initial=rows.copy();initial[:,0]+=.04;initial[:,13:16]=np.clip(initial[:,13:16]-.12,0,1)
    config=MultiConfig(iterations=100,max_points=1024,patch_size=96,render_size=96,detail_size=96,refine_every=20,checkpoint_every=50,segment_seconds=.4)
    report=train_multiview(views,cameras,root/'fit',10,'synthetic-mv-test-v1',config,initial_rows=initial)
    assert report['camera_training_updates']=={'front':50,'side':50}
    assert report['selected_step']>0 and report['final_train']['loss']<report['initial_train']['loss']
    assert np.isfinite(report['final_validation']['masked_psnr_db']) and 0<=report['final_validation']['alpha_iou']<=1
    assert report['validation_preview_cameras']==[dict(image=i,camera=key,frame=4) for i,key in enumerate(cameras)]
    for i in range(len(cameras)):
        with Image.open(root/f'fit/validation_white_{i:04d}.png') as preview:assert preview.size==(192,96)
    for key in cameras:
        before=np.mean([r['loss'] for r in report['initial_train']['frames'] if r['camera']==key])
        after=np.mean([r['loss'] for r in report['final_train']['frames'] if r['camera']==key])
        assert after<before,(key,before,after)
    model=root/'fit/scene.4dgs';digest=hashlib.sha256(model.read_bytes()).hexdigest();load_model(model)
    resumed=train_multiview(views,cameras,root/'fit',10,'synthetic-mv-test-v1',config,initial_rows=initial)
    assert resumed['resumed_from_step']==100 and resumed['camera_training_updates']==report['camera_training_updates']
    assert hashlib.sha256(model.read_bytes()).hexdigest()==digest
    # Interrupt after a durable checkpoint, then continue real optimizer work.
    recovery_config=replace(config,checkpoint_every=25)
    def interrupt(pct,message):
        if message.startswith('Joint Fidelity 50/'):
            raise RuntimeError('deliberate test interruption')
    try:
        train_multiview(views,cameras,root/'interrupted',10,'synthetic-resume-test',recovery_config,interrupt,initial_rows=initial)
        raise AssertionError('Recovery test did not interrupt')
    except RuntimeError as exc:
        if str(exc)!='deliberate test interruption':raise
    recovery=train_multiview(views,cameras,root/'interrupted',10,'synthetic-resume-test',recovery_config,initial_rows=initial)
    assert recovery['resumed_from_step']==25 and recovery['camera_training_updates']=={'front':50,'side':50}
    assert recovery['final_train']['loss']<recovery['initial_train']['loss']
    # Perspective 400K capacity, two cameras: real forward/backward and Adam.
    import gc
    gc.collect();torch.cuda.empty_cache();large=np.zeros((400000,28),np.float32)
    large[:,:3]=rng.uniform([-.4,-.75,1.9],[.4,.75,2.1],(len(large),3));large[:,3]=.05
    large[:,9]=1;large[:,10:13]=[.002,.003,.0006];large[:,13:16]=.5;large[:,25]=.6
    large[:,26]=np.repeat(np.linspace(0,2,20),20000);large[:,27]=.08
    scene=SpacetimeModel(large,'cuda');optimizer=torch.optim.Adam(scene.parameters(),lr=.0001);capacity=[]
    for key,camera in cameras.items():
        optimizer.zero_grad(set_to_none=True);k=np.array(camera['intrinsics'],np.float32)*16;k[2]=[0,0,1]
        image,alpha=scene.render(rasterize,1.,torch.tensor(camera['world_to_camera'],device='cuda'),torch.as_tensor(k,device='cuda'),1536,1536,camera_model='pinhole',sh_degree=0)
        loss=image.square().mean()+alpha.square().mean();loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in scene.parameters())
        optimizer.step();capacity.append(dict(camera=key,points=len(large),loss=float(loss.detach())))
        del image,alpha,loss
    result=dict(passed=True,synthetic=True,real_rig_validated=False,views=list(cameras),updates=report['camera_training_updates'],
        initial_loss=report['initial_train']['loss'],final_loss=report['final_train']['loss'],held_out_loss=report['final_validation']['loss'],
        resume_exact=True,interrupted_resume_from_step=recovery['resumed_from_step'],capacity=capacity,peak_cuda_allocated_mib=torch.cuda.max_memory_allocated()/2**20)
    (root/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':
    with closing(FileLock(SESSIONS_ROOT/'.gpu.lock')):main(Path(sys.argv[1]))
