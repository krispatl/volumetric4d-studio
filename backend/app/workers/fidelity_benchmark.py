"""Aggregate R5 capacity experiments without promoting an untested release."""
import json
from app import db
from app.paths import FIDELITY_WORK_ROOT,SESSIONS_ROOT,session_dir


async def update_benchmark(source):
    conn=await db.get_db()
    try:sessions=await db.list_sessions(conn)
    finally:await conn.close()
    candidates=[]
    for session in sessions:
        meta=json.loads(session['meta_json'])
        if meta.get('rebuild_from')!=source or not meta.get('fidelity_candidate'):continue
        entry=dict(id=session['id'],status=session['status'],configuration=meta['fidelity_candidate'],
                   start_seconds=meta.get('start_seconds'),duration_seconds=meta.get('duration_seconds'))
        folder=session_dir(session['id'],SESSIONS_ROOT)/'export'
        if (folder/'training_report.json').is_file():
            report=json.loads((folder/'training_report.json').read_text())
            entry.update(stored_points=report['point_count'],peak_training_cuda_mib=report['peak_cuda_allocated_mib'],
                         checkpoint_selection=report['final_validation'],production_fit=report.get('fitted_observations'),
                         active_export=report.get('active_export'),iterations=report['iterations'])
        candidates.append(entry)
    complete=[c for c in candidates if c['status']=='complete' and c.get('checkpoint_selection')]
    best=min(complete,key=lambda c:c['checkpoint_selection']['loss'])['id'] if complete else None
    receipt=dict(source=source,candidates=candidates,lowest_checkpoint_loss_candidate=best,
                 production_promoted=False,selection_scope='Source-view checkpoint loss only; not unseen-view evidence.',
                 release_gates_pending=['Full-clip temporal and crop review','Matched-camera mobile loss <=1dB',
                                       'Both-eye motion/near-plane/artifact review','10-minute worn-headset 72Hz CPU/GPU/compositor measurement'])
    output=FIDELITY_WORK_ROOT.parent/'benchmarks';output.mkdir(parents=True,exist_ok=True)
    temporary=output/f'{source}.tmp';temporary.write_text(json.dumps(receipt,indent=2),encoding='utf-8')
    temporary.replace(output/f'{source}.json')
    return receipt
