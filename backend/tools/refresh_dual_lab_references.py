"""Fresh matched source-camera pixels from frozen models; no fitting or source writes."""
import argparse
from contextlib import closing
import hashlib, json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from PIL import Image
from app.jobs import FileLock
from app.paths import SESSIONS_ROOT, session_dir
from app.pipeline.fidelity_preprocess import unpack, save_sequential
from app.workers.fidelity_delivery import render_context
from app.workers.spacetime_model import load_model, SpacetimeModel
from app.workers.gsplat_runtime import get_rasterization
from tools.prepare_dual_lab import WORK, CAPTURES

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--slot',choices=['primary','opposite'],required=True);parser.add_argument('--alpha-only',action='store_true');a=parser.parse_args()
    slot,sid,_=CAPTURES[0 if a.slot=='primary' else 1]
    session=session_dir(sid);source=session/'export/scene.4dgs';digest=hashlib.sha256(source.read_bytes()).hexdigest()
    manifest=json.loads((WORK/'LabCaptures'/slot/'manifest.json').read_text())
    if digest!=manifest['model_sha256']:raise ValueError('Source changed after staging')
    gate=WORK/('source-gate-'+a.slot+'-fresh');gate.mkdir(exist_ok=a.alpha_only)
    if a.alpha_only and json.loads((gate/'cameras.json').read_text())['model_sha256']!=digest:raise ValueError('Reference identity mismatch')
    with closing(FileLock(SESSIONS_ROOT/'.gpu.lock')):
        context=render_context(session);selected=session/'selected'
        pre=unpack(selected,json.loads((selected/'observations.json').read_text()))
        rows,fps,duration=load_model(source);rows[:,1]+=context['floor']
        model=SpacetimeModel(rows,'cuda');rasterize=get_rasterization();entries=[]
        frames=(0,1,2,14,323,329,350,354) if a.slot=='primary' else (0,1,2,14,20,39,41,47)
        with torch.no_grad():
            for frame in frames:
                rgb=np.asarray(Image.open(pre['frame_paths'][frame]).convert('RGB'),np.float32)/255
                alpha=pre['masks'][frame];h,w=alpha.shape;view,k=context['cameras'][frame]
                rendered,coverage=model.render(rasterize,frame/fps,view.cuda(),k.cuda(),w,h,sh_degree=1)
                save_sequential(Image.fromarray(np.uint16(np.rint(coverage[0,...,0].clamp(0,1).cpu().numpy()*65535))),gate/f'master-alpha-{frame}.png')
                if a.alpha_only:
                    print(f'Fresh {slot} alpha {frame}',flush=True)
                    continue
                pixels=rendered[0].clamp(0,1).cpu().numpy()
                save_sequential(Image.fromarray(np.uint8(pixels*255)),gate/f'master-{frame}.png')
                save_sequential(Image.fromarray(np.uint8(rgb*alpha[...,None]*255)),gate/f'target-{frame}.png')
                save_sequential(Image.fromarray(np.uint16(np.rint(alpha*65535))),gate/f'alpha-{frame}.png')
                uv=np.diag([1,-1,-1,1])@view.numpy()@np.diag([1,1,-1,1])
                entries.append(dict(frame=frame,time=frame/fps,width=w,height=h,view=uv.flatten().tolist(),fx=float(k[0,0]),fy=float(k[1,1]),cx=float(k[0,2]),cy=float(k[1,2])))
                print(f'Fresh {slot} reference {frame}',flush=True)
        if not a.alpha_only:(gate/'cameras.json').write_text(json.dumps(dict(model=str(source),floor=context['floor'],frames=entries,model_sha256=digest,scope='Fresh source-camera gsplat render; not headset or novel-view proof')))
    records=[]
    for name,capture_id,_ in CAPTURES:
        manifest_path=WORK/'LabCaptures'/name/'manifest.json';m=json.loads(manifest_path.read_text())
        if name=='Opposite':
            m.update(profile='pico-active-128k',active_budget=131072);manifest_path.write_text(json.dumps(m,indent=2))
        records.append(dict(slot=name,session=capture_id,sha256=m['model_sha256'],stored=m['export_points'],active_budget=m['active_budget']))
    (WORK/'captures.json').write_text(json.dumps(dict(captures=records,layout='Opposed inward-facing; midpoint viewer; 2 metres per side',headset_validated=False),indent=2))

if __name__=='__main__':main()
