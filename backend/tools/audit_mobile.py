"""Measure lossy Pico budgets in the same estimated source cameras as Fidelity.

Not a headset performance benchmark or independent novel-view assessment.
"""
import argparse
import json
import sys
from contextlib import closing
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from PIL import Image
from app.jobs import FileLock
from app.paths import SESSIONS_ROOT
from app.pipeline.fidelity_preprocess import unpack
from app.workers.spacetime_model import load_model,SpacetimeModel
from app.workers.gsplat_runtime import get_rasterization
from app.workers.smplx_photometric import _load_target
from app.workers.spacetime_refine import image_diagnostics
from app.unity_export import mobile_lod,BUDGETS
from app.workers.fidelity_delivery import render_context


def audit(session,output):
    output.mkdir(parents=True,exist_ok=False)
    context=render_context(session)
    pre=unpack(session/'selected',json.loads((session/'selected/observations.json').read_text()))
    source,fps,duration=load_model(session/'export/scene.4dgs')
    # Undo only the exported global floor offset to reuse training cameras.
    floor=context['floor']
    reports={};rasterize=get_rasterization()
    profiles=[('full',len(source)),*BUDGETS.items()]
    profiles += [(f'{p}-refit',b) for p,b in BUDGETS.items() if (session/'export'/f'{p}.4dgs').is_file()]
    for profile,budget in profiles:
        rows=(load_model(session/'export'/f'{profile[:-6]}.4dgs')[0] if profile.endswith('-refit') else
              source.copy() if profile=='full' else mobile_lod(source,budget,duration)[0])
        rows[:,1]+=floor;scene=SpacetimeModel(rows,'cuda');scores=[]
        with torch.no_grad():
            for i in context['held_ids']:
                rgb,alpha,_,(h,w),(cx,cy),(sx,sy)=_load_target(pre['frame_paths'][i],pre['masks'][i],2048,precise_alpha=True)
                view,k=context['cameras'][i];k=k.numpy().copy();k[0,2]-=cx;k[1,2]-=cy;k[0]*=sx;k[1]*=sy
                image,pa=scene.render(rasterize,i/fps,view.cuda(),torch.as_tensor(k,device='cuda'),w,h)
                a=torch.as_tensor(alpha[None,...,None],device='cuda');target=torch.as_tensor(rgb[None],device='cuda')
                mse=((image-target).square()*a).sum()/(3*a.sum().clamp_min(1))
                score=dict(frame=i,alpha_iou=float(((pa>.5)&(a>.5)).sum()/((pa>.5)|(a>.5)).sum().clamp_min(1)),
                    psnr=float(-10*torch.log10(mse.clamp_min(1e-10))),**image_diagnostics(pa,a))
                scores.append(score)
                if i==14:
                    tile=torch.cat([(target+1-a)[0].clamp(0,1),(image+1-pa)[0].clamp(0,1)],dim=1)
                    Image.fromarray((tile.cpu().numpy()*255).astype(np.uint8)).save(output/f'{profile}-frame14.png')
        reports[profile]=dict(points=len(rows),diagnostic_scope='Original checkpoint-selection indices; post-finishing models have FIT these frames. Not held-out validation.',frames=scores,mean={k:float(np.mean([s[k] for s in scores])) for k in scores[0] if k!='frame'})
        del scene;torch.cuda.empty_cache()
    (output/'mobile-audit.json').write_text(json.dumps(reports,indent=2))
    print(json.dumps({k:v['mean'] for k,v in reports.items()},indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--session',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    with closing(FileLock(SESSIONS_ROOT/'.gpu.lock')):audit(args.session,args.output)
