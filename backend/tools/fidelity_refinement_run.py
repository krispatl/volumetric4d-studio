"""Isolated ordinary Fidelity finishing and fixed-angle review. No deployment."""
from contextlib import closing
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from PIL import Image
from app.jobs import FileLock
from app.paths import SESSIONS_ROOT
from app.pipeline.fidelity_preprocess import unpack
from app.workers.fidelity_delivery import render_context,atomic_json
from app.workers.fidelity_finish import refit,FinishConfig
from app.workers.spacetime_model import load_model,save_model,SpacetimeModel
from app.workers.gsplat_runtime import get_rasterization
from tools.evaluate_r5 import evaluate

ROOT=Path('D:/Volumetric4D/experiments/fidelity-aimi-refinement-20261022')
SOURCE=Path('D:/Volumetric4D/experiments/sharp-aimi-20261022/body-16000')
SELECTED=SESSIONS_ROOT/'06c2188bc5cd/selected'

def orbit_camera(degrees,distance=3.):
    angle=np.deg2rad(degrees);target=np.array([0.,.9,0.])
    eye=target+distance*np.array([np.sin(angle),0.,np.cos(angle)])
    forward=(target-eye)/distance
    right=np.cross(forward,[0.,1.,0.]);right/=np.linalg.norm(right)
    down=np.cross(forward,right)
    view=np.eye(4,dtype=np.float32);view[:3,:3]=np.stack([right,down,forward]);view[:3,3]=-view[:3,:3]@eye
    return view

def views(paths):
    output=ROOT/'angle-review';output.mkdir(exist_ok=True)
    rasterize=get_rasterization();panels={}
    with torch.no_grad():
        for label,path in paths:
            rows,fps,_=load_model(path);scene=SpacetimeModel(rows,'cuda')
            k=torch.tensor([[700.,0,384],[0,700.,384],[0,0,1]],device='cuda')
            for frame in (0,14,29,44,59):
                for angle in (-30,-15,0,15,30):
                    im,a=scene.render(rasterize,frame/fps,torch.tensor(orbit_camera(angle),device='cuda'),k,768,768,sh_degree=0,camera_model='pinhole')
                    panels.setdefault((frame,angle),[]).append(np.uint8((im[0]+.15*(1-a[0])).clamp(0,1).cpu().numpy()*255))
            del scene;torch.cuda.empty_cache()
    for (frame,angle),pair in panels.items():Image.fromarray(np.concatenate(pair,axis=1)).save(output/f'frame-{frame:04d}-angle-{angle:+03d}.png')
    atomic_json(output/'review.json',dict(order=['baseline','candidate'],angles=[-30,-15,0,15,30],distance_metres=3,
        scope='Matched synthetic viewpoints for visual inspection, not novel-view ground truth',approved=False))

def main():
    ROOT.mkdir(parents=True,exist_ok=True)
    status=dict(state='running',stage='finishing',started=datetime.now(timezone.utc).isoformat(),source=str(SOURCE),
        iterations=4000,stored_budget=400000,scope='All-observation finishing, not held-out validation',promoted=False)
    with closing(FileLock(ROOT/'controller.lock')),closing(FileLock(SESSIONS_ROOT/'.gpu.lock')):
        export=ROOT/'export';export.mkdir(exist_ok=True)
        atomic_json(ROOT/'status.json',status)
        try:
            original=SOURCE/'export/scene.4dgs';before=hashlib.sha256(original.read_bytes()).hexdigest()
            context=render_context(SOURCE);pre=unpack(SELECTED,json.loads((SELECTED/'observations.json').read_text()))
            count=len(context['cameras']);paths=pre['frame_paths'][:count];masks=[pre['masks'][i] for i in range(count)]
            rows,fps,duration=load_model(original);rows[:,1]+=context['floor']
            cameras=[(v.numpy(),k.numpy()) for v,k in context['cameras']]
            refined,summary=refit(rows,paths,masks,cameras,list(range(count)),fps,export/'finish',
                FinishConfig(version=3,iterations=4000,scale_limit=1.),lambda p,m:print(m,flush=True))
            refined[:,1]-=context['floor'];manifest=save_model(export/'scene.4dgs',refined,fps,duration)
            shutil.copy2(original,export/'source_before_finish.4dgs')
            torch.save(context,export/'render_context.pt')
            report=json.loads((SOURCE/'export/training_report.json').read_text())
            report.update(quality_variant='fidelity-edge-temporal-refinement-v1',production_refinement=summary,
                          diagnostic_phase='all_observations_fit',parent_model_sha256=before)
            atomic_json(export/'training_report.json',report);atomic_json(export/'manifest.json',manifest)
            status['stage']='evaluation';atomic_json(ROOT/'status.json',status)
            metrics=evaluate(export,SELECTED,ROOT/'evaluation')
            status['stage']='angle_review';atomic_json(ROOT/'status.json',status)
            views([('baseline',original),('candidate',export/'scene.4dgs')])
            if hashlib.sha256(original.read_bytes()).hexdigest()!=before:raise RuntimeError('Original changed')
            status.update(state='awaiting_quality_review',metrics=metrics['all_frames'],original_unchanged=True)
        except Exception as exc:status.update(state='failed',error=str(exc));raise
        finally:atomic_json(ROOT/'status.json',status)

if __name__=='__main__':main()
