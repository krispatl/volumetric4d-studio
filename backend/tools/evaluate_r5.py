"""Source-view image and flow-residual diagnostics; never novel-view accuracy.

Accepts a pilot export folder or a session/export folder. Does not fit weights.
Common full-frame cameras keep adjacent images in the same pixel coordinate frame.
"""
import argparse
from contextlib import closing
import json
import hashlib
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
import torch
from PIL import Image
from app.paths import SESSIONS_ROOT
from app.jobs import FileLock
from app.pipeline.fidelity_preprocess import unpack
from app.workers.spacetime_model import load_model,SpacetimeModel
from app.workers.gsplat_runtime import get_rasterization
from app.workers.spacetime_refine import image_diagnostics
from app.workers.fidelity_metrics import foreground_ssim,detail_gradient_loss
from app.workers.fidelity_detail_regions import observed_detail_boxes


def temporal_residual(previous,current):
    """Backward source flow + forward/backward rejection, opaque intersection.

    Measures reconstruction-error change after flow, not raw animation change.
    Optical flow is an estimator, not ground-truth correspondence.
    """
    p,pt,pa=previous;c,ct,ca=current
    gray=lambda x:np.uint8(np.clip(cv2.cvtColor(x,cv2.COLOR_RGB2GRAY)*255,0,255))
    backward=cv2.calcOpticalFlowFarneback(gray(ct),gray(pt),None,.5,4,21,4,7,1.5,0)
    forward=cv2.calcOpticalFlowFarneback(gray(pt),gray(ct),None,.5,4,21,4,7,1.5,0)
    yy,xx=np.mgrid[:ct.shape[0],:ct.shape[1]].astype(np.float32)
    mx=xx+backward[...,0];my=yy+backward[...,1]
    warp=lambda x:cv2.remap(x,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
    consistency=np.linalg.norm(backward+warp(forward),axis=-1)<1.5
    core=cv2.erode(((ca>.9)&(warp(pa)>.9)&consistency).astype(np.uint8),np.ones((5,5),np.uint8)).astype(bool)
    if not core.any():return None
    residual=(c-ct)-warp(p-pt)
    return dict(flow_residual_mae=float(np.abs(residual[core]).mean()),flow_valid_pixels=int(core.sum()))


def evaluate(export,selected,output,frames=None):
    output.mkdir(parents=True,exist_ok=False)
    pre=unpack(selected,json.loads((selected/'observations.json').read_text()))
    if (export/'render_context.pt').is_file():
        prepared=torch.load(export/'render_context.pt',map_location='cpu',weights_only=True)
        floor=prepared['floor']
    else:
        checkpoint=torch.load(export/'fidelity_checkpoint.pt',map_location='cpu',weights_only=True)
        prepared=checkpoint['prepared'];floor=float(np.quantile(prepared['samples'].numpy()[...,1],.01))
    cameras=prepared['cameras'];held=set(prepared['held_ids'])
    report=json.loads((export/'training_report.json').read_text())
    projection=prepared.get('camera_model',report.get('projection_model','ortho'))
    rows,fps,duration=load_model(export/'scene.4dgs')
    rows[:,1]+=floor
    scene=SpacetimeModel(rows,'cuda');rasterize=get_rasterization()
    ids=list(range(len(cameras))) if frames is None else sorted(set(frames))
    scores=[];regional={};previous=None;previous_id=None
    with torch.no_grad():
        for i in ids:
            rgb=np.asarray(Image.open(pre['frame_paths'][i]).convert('RGB'),np.float32)/255
            alpha=pre['masks'][i];rgb*=alpha[...,None]
            h,w=alpha.shape;view,k=cameras[i]
            im,pa=scene.render(rasterize,i/fps,view.cuda(),k.cuda(),w,h,sh_degree=0,camera_model=projection)
            target=torch.as_tensor(rgb[None],device='cuda');a=torch.as_tensor(alpha[None,...,None],device='cuda')
            mse=((im-target).square()*a).sum()/(3*a.sum().clamp_min(1))
            row=dict(frame=i,held_out_before_finishing=i in held,psnr_db=float(-10*torch.log10(mse.clamp_min(1e-10))),
                ssim=float(foreground_ssim(im,target,a)),gradient_l1=float(detail_gradient_loss(im,target,a)),
                **image_diagnostics(pa,a))
            for region,(x0,y0,x1,y1) in observed_detail_boxes(pre['poses'][i],w,h).items():
                crop=lambda tensor:tensor[:,y0:y1,x0:x1]
                ci,ct,ca,cp=map(crop,(im,target,a,pa))
                if float(ca.sum())<32:continue
                error=((ci-ct).square()*ca).sum()/(3*ca.sum().clamp_min(1))
                regional.setdefault(region,[]).append(dict(frame=i,psnr_db=float(-10*torch.log10(error.clamp_min(1e-10))),
                    ssim=float(foreground_ssim(ci,ct,ca)),gradient_l1=float(detail_gradient_loss(ci,ct,ca)),
                    **image_diagnostics(cp,ca)))
            current=(im[0].cpu().numpy(),rgb,alpha)
            if previous is not None and previous_id==i-1:
                temporal=temporal_residual(previous,current)
                if temporal:row.update(temporal)
            scores.append(row);previous=current;previous_id=i
            if i in (4,14,24,34,44,54,75,150,214,270,323,329,350) or i==ids[-1]:
                pair=torch.cat([(target+1-a)[0],(im+1-pa)[0]],dim=1).clamp(0,1)
                from app.pipeline.fidelity_preprocess import save_sequential
                save_sequential(Image.fromarray(np.uint8(pair.cpu().numpy()*255)),output/f'frame-{i:04d}.png')
                if i in (14,214,329,350) or i==ids[-1]:
                    for region,(x0,y0,x1,y1) in observed_detail_boxes(pre['poses'][i],w,h).items():
                        detail=torch.cat([(target+1-a)[0,y0:y1,x0:x1],(im+1-pa)[0,y0:y1,x0:x1]],dim=1).clamp(0,1)
                        save_sequential(Image.fromarray(np.uint8(detail.cpu().numpy()*255)),output/f'{region}-{i:04d}.png')
            print(f'evaluate {i+1}/{len(cameras)} PSNR {row["psnr_db"]:.2f}',flush=True)
    def average(group):
        keys=('psnr_db','ssim','gradient_l1','boundary_f1_2px','alpha_spill_per_foreground_pixel','flow_residual_mae')
        return {key:float(np.mean([r[key] for r in group if key in r])) for key in keys if any(key in r for r in group)}
    report=dict(scope='Estimated source-camera diagnostics. Flow estimated from source; not independent 3D or novel-view evidence.',
        master_sha256=hashlib.sha256((export/'scene.4dgs').read_bytes()).hexdigest(),
        post_all_frame_fit=(export/'source_before_finish.4dgs').exists(),frames=scores,
        all_frames=average(scores),held_index_group=average([r for r in scores if r['held_out_before_finishing']]),
        regional={name:dict(**average(values),observations=len(values)) for name,values in regional.items()},
        regional_frames=regional,regional_scope='Pose-estimated fixed source crops; not manual labels or novel-view validation')
    (output/'metrics.json').write_text(json.dumps(report,indent=2))
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--export',type=Path,required=True);p.add_argument('--selected',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    with closing(FileLock(SESSIONS_ROOT/'.gpu.lock')):print(json.dumps(evaluate(a.export,a.selected,a.output)['all_frames'],indent=2))
