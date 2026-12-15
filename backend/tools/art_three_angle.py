"""Three independent Fidelity layers: artistic placement, NOT calibrated fusion."""
import asyncio
from contextlib import closing
from datetime import datetime,timezone
import json
from pathlib import Path
import subprocess
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from scipy.spatial.transform import Rotation
from app import db
from app.jobs import FileLock
from app.paths import SESSIONS_ROOT,allocate_fidelity_workspace,session_dir
from app.workers.spacetime_model import load_model,save_model

WORK=Path('D:/Volumetric4D/experiments/art-three-angle-6430618a4983')
INPUT=Path('D:/Volumetric4D/multicam/6430618a4983')
SID='a3c064306183'
LAYERS=[('0e9a29aa29d4.mp4',0.,(.60,.55),-40),
        ('fd9ea7dfc18e.mp4',.188125,(.5,.55),40),
        ('1921c6382bae.mov',-.324875,(.42,.54),0)]

def record(value):
    tmp=WORK/'status.tmp';tmp.write_text(json.dumps(value,indent=2));tmp.replace(WORK/'status.json')

async def update(**kwargs):
    conn=await db.get_db()
    try:await db.update_session(conn,SID,**kwargs)
    finally:await conn.close()

def layer(index):
    from app.pipeline.fidelity_preprocess import run_selected
    from app.workers.spacetime_train import fidelity_candidate_config,train_native_4d
    filename,offset,point,yaw=LAYERS[index];folder=WORK/f'camera-{index+1}';folder.mkdir(exist_ok=True)
    with closing(FileLock(SESSIONS_ROOT/'.gpu.lock')):
        progress=lambda p,m:print(f'{p:.3f} {m}',flush=True)
        pre=run_selected(INPUT/filename,folder,25+offset,2.,dict(x=point[0],y=point[1]),True,progress)
        cfg=fidelity_candidate_config(400000,iterations=16000)
        train_native_4d(pre['frame_paths'],pre['masks'],pre['poses'],folder/'export',pre['fps'],cfg,progress)

def transform(rows,yaw):
    result=rows.copy();rotation=Rotation.from_euler('y',yaw,degrees=True)
    # One constant layer origin; do not erase movement by per-frame centering.
    center=np.median(result[:,:3],axis=0);center[1]=0
    result[:,:3]=rotation.apply(result[:,:3]-center)
    result[:,3:6]=rotation.apply(result[:,3:6])
    result[:,6:10]=(rotation*Rotation.from_quat(result[:,6:10])).as_quat()
    result[:,16:25]=0 # no inconsistent view-dependent colors in this collage
    return result

async def main():
    WORK.mkdir(parents=True,exist_ok=True)
    with closing(FileLock(WORK/'controller.lock')):
        conn=await db.get_db()
        try:
            existing=await db.get_session(conn,SID)
            if existing and existing['status']=='complete':print('Already published');return
            if not existing:
                allocate_fidelity_workspace(SID)
                await db.create_session(conn,SID,'Three angles · ART composite (uncalibrated)',datetime.now(timezone.utc).isoformat(),'upload')
                await db.update_session(conn,SID,meta=dict(reconstruction_mode='native4d_fidelity',art_experiment=True,
                    calibrated=False,source_take='6430618a4983',reference_range=[25,27],
                    description='Three independently reconstructed layers with artistic yaw; not joint multi-view reconstruction'))
        finally:await conn.close()
        status=dict(state='running',session=SID,calibrated=False,layer_count=3,iterations_per_layer=16000)
        try:
            for index in range(3):
                status['layer']=index+1;record(status)
                await update(status='processing',current_stage='reconstruct',progress_pct=index/3,
                             progress_message=f'Art composite: reconstructing angle {index+1}/3')
                export=WORK/f'camera-{index+1}/export'
                if not (export/'training_report.json').exists():
                    with (WORK/f'camera-{index+1}.log').open('a') as log:
                        subprocess.run([sys.executable,__file__,'--layer',str(index)],stdout=log,stderr=subprocess.STDOUT,check=True)
            parts=[];identities=[];durations=[];rates=[]
            for index,(_,offset,point,yaw) in enumerate(LAYERS):
                rows,fps,duration=load_model(WORK/f'camera-{index+1}/export/scene.4dgs')
                parts.append(transform(rows,yaw));durations.append(duration);rates.append(fps)
                identities.append(dict(camera=index+1,artistic_yaw_degrees=yaw,offset_seconds=offset,points=len(rows)))
            if len(set(rates))!=1:raise ValueError('Layer frame rates differ')
            export=session_dir(SID)/'export';export.mkdir(exist_ok=True)
            manifest=save_model(export/'scene.4dgs',np.concatenate(parts),rates[0],min(durations))
            (export/'manifest.json').write_text(json.dumps(manifest,indent=2))
            (export/'training_report.json').write_text(json.dumps(dict(representation='native_4d_conditional_gaussians',
                quality_variant='artistic-three-layer-composite',calibrated=False,layers=identities,
                limitations=['Approximate yaw, not recovered camera poses','No joint geometric fusion','Ghosting and intersecting layers expected']),indent=2))
            await update(status='complete',current_stage='done',progress_pct=1.,export_path=str(export/'scene.4dgs'),
                         progress_message='Art composite ready — approximate placement, not calibrated reconstruction')
            status.update(state='complete',url=f'http://127.0.0.1:5173/sessions/{SID}/view');record(status)
        except Exception as exc:
            status.update(state='failed',error=str(exc));record(status)
            await update(status='error',error_message=str(exc));raise

if __name__=='__main__':
    if '--layer' in sys.argv:layer(int(sys.argv[-1]))
    else:asyncio.run(main())
