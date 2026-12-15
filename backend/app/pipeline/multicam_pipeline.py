"""Queue-owned, resumable multi-camera path. Caller holds the shared GPU lock."""
import asyncio
import hashlib
import json
import math
import traceback
from pathlib import Path

from app.paths import session_dir, SESSIONS_ROOT
from app.pipeline.orchestrator import _emit, _update
from app.ws_hub import hub


def prepare(snapshot,work,progress):
    from app.pipeline.fidelity_preprocess import run_selected
    cameras=snapshot['cameras'];settings=snapshot['settings'];views={}
    rates=[c.get('fps') for c in cameras]
    if any(r is None or not math.isfinite(r) or r<1 for r in rates):
        raise ValueError('Every source needs a measurable frame rate; remux incomplete recordings first')
    fps=min(30.,*rates)
    for j,camera in enumerate(cameras):
        path=Path(camera['path']);digest=hashlib.sha256()
        with path.open('rb') as stream:
            for chunk in iter(lambda:stream.read(4*1024**2),b''):digest.update(chunk)
        if digest.hexdigest()!=camera['sha256']:raise ValueError('Original camera file changed; refusing to reuse calibration or checkpoint')
        key=camera['id']
        def update(pct,message):progress(.02+.2*(j+pct/.4)/len(cameras),f'Camera {j+1}/{len(cameras)} · {message}')
        views[key]=run_selected(path,work/'views'/key,settings['start_seconds']+settings['sync_marks'][key],
            settings['duration_seconds'],snapshot['subjects'][key],True,update,target_fps=fps)
    return views,fps


async def run_multicam(session):
    work=session_dir(session['id'],SESSIONS_ROOT);loop=asyncio.get_running_loop()
    try:
        from app.camera_calibration import fingerprint
        from app.workers.multiview_train import MultiConfig,train_multiview
        snapshot=json.loads((work/'multicam-input.json').read_text(encoding='utf-8'))
        identity=json.loads(session['meta_json'])['multicam_identity']
        if fingerprint(snapshot)!=identity:raise ValueError('Frozen multi-camera job inputs changed')
        def progress(pct,message):
            asyncio.run_coroutine_threadsafe(_emit(session['id'],'reconstruct',pct,message),loop).result()
        views,fps=await asyncio.to_thread(prepare,snapshot,work,progress)
        await asyncio.to_thread(train_multiview,views,snapshot['settings']['calibration']['cameras'],work/'export',fps,identity,
            MultiConfig(max_points=snapshot['point_budget']),progress)
        export=work/'export'/'scene.4dgs'
        await _update(session['id'],status='complete',current_stage='done',progress_pct=1.,export_path=str(export))
        await hub.broadcast(session['id'],dict(type='status',status='complete',export_path=str(export)))
    except Exception as exc:
        await _update(session['id'],status='error',error_message=f'{exc}\n{traceback.format_exc()}')
        await hub.broadcast(session['id'],dict(type='status',status='error',message=str(exc)))
