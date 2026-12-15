"""Isolated queued R5 cleanup, sharing the ordinary worker's GPU lock."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import traceback

from app import db
from app.paths import FIDELITY_WORK_ROOT, SESSIONS_ROOT, session_dir
from app.pipeline.orchestrator import _update, _emit
from app.ws_hub import hub


def validate_inputs(parent, settings):
    if not re.fullmatch(r'[0-9a-f]{12}', settings.get('source', '')):
        raise ValueError('Invalid cleanup source')
    if not parent or parent['status'] != 'complete':
        raise ValueError('Cleanup waits for a completed parent. Retry after its baseline finishes.')
    selected = Path(settings['selected']).resolve()
    experiments = (FIDELITY_WORK_ROOT.parent / 'experiments').resolve()
    if not selected.is_relative_to(experiments):
        raise ValueError('Cleanup observations must be in the dedicated experiment workspace')
    receipt = selected / 'observations.json'
    if hashlib.sha256(receipt.read_bytes()).hexdigest() != settings['observations_sha256']:
        raise ValueError('Cleanup observation identity changed; original capture is retained')
    data = json.loads(receipt.read_text())
    if data.get('cleanup', {}).get('version') != 1:
        raise ValueError('Not a cleanup observation set')
    return selected, data


def deliver(parent, work, selected, data, progress):
    from app.workers.fidelity_delivery import copy_immutable, atomic_json, finish_capture
    destination = work / 'selected'
    destination.mkdir(parents=True, exist_ok=True)
    if not (destination / 'observations.json').is_file():
        def copy(name):
            if Path(name).name != name:
                raise ValueError('Invalid observation filename')
            original, target = selected / name, destination / name
            if original.stat().st_size != data['files'][name]:
                raise ValueError('Incomplete cleanup observations')
            if not target.exists():
                copy_immutable(original, target)
            if target.stat().st_size != original.stat().st_size:
                raise ValueError('Incomplete copied observation; preserve and inspect the derivative')
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(copy, data['frames'] + data['masks']))
        atomic_json(destination / 'observations.json', data)
    elif json.loads((destination / 'observations.json').read_text())['identity'] != data['identity']:
        raise ValueError('Derivative targets differ; refusing to overwrite them')
    # Compare BOTH models against the same cleaned targets. Comparing old-matte
    # baseline metrics to new-matte cleanup metrics would reward changing truth.
    from tools.evaluate_r5 import evaluate
    import time
    audits = sorted(work.glob('baseline-audit*/metrics.json'))
    if audits:
        baseline_path = audits[-1]
        baseline = json.loads(baseline_path.read_text())
    else:
        progress(.02, 'Auditing parent against identical cleanup targets')
        baseline_folder = work / f'baseline-audit-{time.time_ns()}'
        baseline = evaluate(parent / 'export', destination, baseline_folder)
        baseline_path = baseline_folder / 'metrics.json'
    report = finish_capture(parent, work, progress, active_export=True, finish_version=3)
    cleanup_audit=json.loads(Path(report['production_audit']['path']).read_text())
    atomic_json(work / 'export/cleanup_comparison.json', dict(
        baseline_path=str(baseline_path), baseline_metrics=baseline['all_frames'],
        cleanup_path=report['production_audit']['path'], cleanup_metrics=report['production_audit']['metrics'],
        baseline_regional=baseline.get('regional',{}),cleanup_regional=cleanup_audit.get('regional',{}),
        target_identity=data['identity'], production_promoted=False,
        scope='Both models against identical estimated cleaned source targets; manual and headset review remain required'))
    return report


async def run_polish(session, settings):
    sid = session['id']
    try:
        conn = await db.get_db()
        try: parent = await db.get_session(conn, settings.get('source', ''))
        finally: await conn.close()
        selected, data = validate_inputs(parent, settings)
        source = session_dir(parent['id'], SESSIONS_ROOT)
        work = session_dir(sid, SESSIONS_ROOT)
        if source.resolve() == work.resolve():
            raise ValueError('Cleanup must not overwrite the original')
        loop = asyncio.get_running_loop()
        def progress(pct, message):
            asyncio.run_coroutine_threadsafe(_emit(sid, 'reconstruct', pct, 'R5 cleanup: ' + message), loop).result()
        await _emit(sid, 'reconstruct', .01, 'Copying immutable cleanup targets; baseline model retained')
        await asyncio.to_thread(deliver, source, work, selected, data, progress)
        await _update(sid, status='complete', current_stage='done', progress_pct=1.,
                      export_path=str(work / 'export/scene.4dgs'), error_message=None)
        await hub.broadcast(sid, dict(type='status', status='complete'))
    except Exception as exc:
        await _update(sid, status='error', error_message=f'{exc}\n{traceback.format_exc()}')
        await hub.broadcast(sid, dict(type='status', status='error', message=str(exc)))
