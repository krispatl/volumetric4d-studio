"""Bounded, one-shot R5 comparison and Lab delivery. Never promotes Preview.

Waits for explicitly supplied cleanup sessions, compares each to its preserved
parent on IDENTICAL targets, then stages a metric-selected experimental APK.
Human crop/stereo/comfort review and the worn-headset gate remain outstanding.
"""
import argparse
import asyncio
from contextlib import closing
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import zipfile
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app import db
from app.jobs import FileLock
from app.paths import BACKEND_ROOT, SESSIONS_ROOT, session_dir
from app.workers.fidelity_delivery import atomic_json

CLASSIC_SHA='5234D4ACEC0A7DAB659E96D2660227764413B42FAD71FFAA7A7A69924022A9C1'
ADB=Path('C:/Program Files/Unity/Hub/Editor/6000.3.9f1/Editor/Data/PlaybackEngines/AndroidPlayer/SDK/platform-tools/adb.exe')
SERIAL=os.environ.get('PICO_SERIAL') or 'CONFIGURE_PICO_SERIAL'


def no_regression(base, candidate):
    # These are source diagnostics, not a stereo/novel-view approval.
    return (candidate['psnr_db']>=base['psnr_db']-.1 and candidate['ssim']>=base['ssim']-.005
        and candidate['alpha_spill_per_foreground_pixel']<=base['alpha_spill_per_foreground_pixel']*1.05+.0001
        and candidate['boundary_f1_2px']>=base['boundary_f1_2px']-.005
        and candidate['gradient_l1']<=base['gradient_l1']*1.05+.00001
        and candidate.get('flow_residual_mae',1)<=base.get('flow_residual_mae',0)*1.10+.0001)


def regional_no_regression(base,candidate):
    # Whole-body averages must not hide a worse cuff or shoe. The crop detector
    # is shared by both audits; missing/mismatched observations fail closed.
    required={'face','cuff_left','cuff_right','foot_left','foot_right'}
    if not required.issubset(base) or not required.issubset(candidate):return False
    for name in required:
        before,after=base[name],candidate[name]
        if (before['observations']<30 or after['observations']!=before['observations'] or
            after['psnr_db']<before['psnr_db']-.25 or after['ssim']<before['ssim']-.01 or
            after['alpha_spill_per_foreground_pixel']>before['alpha_spill_per_foreground_pixel']*1.1+.001 or
            after['boundary_f1_2px']<before['boundary_f1_2px']-.01 or
            after['gradient_l1']>before['gradient_l1']*1.1+.0001):return False
    return True


def compare(sessions):
    candidates=[];identities=set()
    for session in sessions:
        work=session_dir(session['id']);meta=json.loads(session['meta_json'])
        parent=meta['fidelity_polish']['source']
        comparison=json.loads((work/'export/cleanup_comparison.json').read_text())
        identities.add(comparison['target_identity'])
        before,after=comparison['baseline_metrics'],comparison['cleanup_metrics']
        regional_before=comparison.get('baseline_regional',{});regional_after=comparison.get('cleanup_regional',{})
        for sid,metrics,variant,eligible in ((parent,before,'baseline',True),
                (session['id'],after,'cleanup-v1',no_regression(before,after) and regional_no_regression(regional_before,regional_after))):
            report=json.loads((session_dir(sid)/'export/training_report.json').read_text())
            model_hash=hashlib.sha256((session_dir(sid)/'export/scene.4dgs').read_bytes()).hexdigest()
            audit_path=comparison['baseline_path'] if variant=='baseline' else comparison['cleanup_path']
            if json.loads(Path(audit_path).read_text())['master_sha256']!=model_hash:
                raise ValueError('Model changed after its matched-target comparison')
            candidates.append(dict(id=sid,variant=variant,metrics=metrics,eligible=eligible,
                regional=regional_before if variant=='baseline' else regional_after,
                stored_points=report['point_count'],requested_budget=meta['fidelity_candidate']['point_budget'],
                checkpoint_selection={k:v for k,v in report['final_validation'].items() if k!='frames'},
                model_sha256=model_hash))
    if len(sessions)!=3 or len(identities)!=1 or {c['requested_budget'] for c in candidates}!={400000,800000,1200000}:
        raise ValueError('Need all three capacities and identical cleanup targets; no partial winner')
    eligible=[c for c in candidates if c['eligible']]
    best=max(eligible,key=lambda c:(c['metrics']['psnr_db'],c['metrics']['ssim'],-c['stored_points']))
    return dict(candidates=candidates,selected=best['id'],selection_scope='Highest matched-source PSNR among non-regressing candidates; not an absolute or perceptual best claim',
                target_identity=identities.pop(),production_promoted=False,manual_visual_review_pending=True,headset_validated=False)


async def snapshot(ids):
    conn=await db.get_db()
    try:return [await db.get_session(conn,sid) for sid in ids],await db.list_sessions(conn)
    finally:await conn.close()


def command(args, log, env=None):
    with log.open('w',encoding='utf-8') as output:
        result=subprocess.run([str(a) for a in args],stdout=output,stderr=subprocess.STDOUT,env=env,
                              creationflags=subprocess.CREATE_NO_WINDOW if sys.platform=='win32' else 0)
    if result.returncode:raise RuntimeError(f'Command failed ({result.returncode}); see {log}')


def build(selection,work,install=False):
    repo=BACKEND_ROOT.parent
    scratch=work/'Temp';scratch.mkdir(exist_ok=True)
    build_env=dict(os.environ,TEMP=str(scratch),TMP=str(scratch))
    if hashlib.sha256((repo/'frontend/src/viewer/spacetimePlayer.ts').read_bytes()).hexdigest().upper()!=CLASSIC_SHA:
        raise ValueError('Classic preservation check failed; investigate before staging')
    sid=selection['selected'];source=session_dir(sid)
    from tools.unity_image_gate import prepare,score
    from app.unity_export import unity_bundle
    project=work/'UnityProject'
    if project.exists():raise ValueError('Use a fresh Lab delivery workspace; rollback evidence is retained')
    template=repo/'unity/ValidationProject'
    # Fresh build/cache goes on D:. Do not move/delete the existing Unity project.
    shutil.copytree(template/'Assets',project/'Assets',ignore=shutil.ignore_patterns('Capture','Generated','Generated.meta'))
    shutil.copytree(template/'ProjectSettings',project/'ProjectSettings')
    (project/'Packages').mkdir(parents=True)
    manifest=json.loads((template/'Packages/manifest.json').read_text())
    package=work/'PackageSnapshot'
    shutil.copytree(repo/'unity/Packages/art.krisp.volumetric4d',package)
    manifest['dependencies']['art.krisp.volumetric4d']='file:'+package.as_posix()
    atomic_json(project/'Packages/manifest.json',manifest)
    capture=dict(id=sid,name=f'R5 Lab candidate {sid}',source_session_id='7dd24cb0006e',start_seconds=5,duration_seconds=12)
    payload=unity_bundle(source/'export/scene.4dgs','pico-active-64k',capture=capture)
    (work/'capture.zip').write_bytes(payload)
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        for name in archive.namelist():
            parts=Path(name).parts
            if len(parts)==2 and parts[0]=='Capture':
                destination=project/'Assets'/name;destination.parent.mkdir(exist_ok=True)
                destination.write_bytes(archive.read(name))
    gate=work/'source-gate';prepare(source,gate)
    script=repo/'unity/Build-Pico.ps1'
    shell=shutil.which('pwsh') or shutil.which('powershell')
    for mode in ('CompileCheck','RenderCheck','SourceViewCheck'):
        args=[shell,'-NoProfile','-File',script,'-ProjectPath',project,'-Mode',mode,'-Candidate']
        if mode=='SourceViewCheck':args+=['-ImageGate',gate]
        command(args,work/f'{mode}.log',env=build_env)
    renders=sorted(gate.glob('render-*'))
    if not renders:raise RuntimeError('Unity did not produce source-camera pixels')
    score(gate,renders[-1]);result=json.loads((renders[-1]/'image-gate.json').read_text())
    if not result['profiles']['65536']['passed_all_frames']:
        raise RuntimeError('Source-view export lost more than 1 dB; Lab install blocked')
    apk=work/'FidelityLab-R5-candidate.apk'
    command([shell,'-NoProfile','-File',script,'-ProjectPath',project,'-Mode','BuildAndroid','-Candidate','-ApkOutput',apk],work/'BuildAndroid.log',env=build_env)
    receipt=dict(selection=selection,apk=str(apk),apk_sha256=hashlib.sha256(apk.read_bytes()).hexdigest(),
        package='art.krisp.volumetric4d.candidate',version='1.2.1',installed=False,source_view_gate=str(renders[-1]/'image-gate.json'),
        original_preview_untouched=True,headset_validated=False,production_promoted=False)
    atomic_json(work/'delivery.json',receipt)
    if install:
        # The existing reference APK is already preserved in builds/. Only the
        # separate candidate package is replaced; never launch/wake the headset.
        try:
            command([ADB,'-s',SERIAL,'install','-r',apk],work/'install.log')
            receipt['installed']=True
            command([ADB,'-s',SERIAL,'shell','dumpsys','package','art.krisp.volumetric4d.candidate'],work/'installed-package.txt')
        except RuntimeError as exc:
            receipt['install_error']=str(exc)
    atomic_json(work/'delivery.json',receipt)
    return receipt


def main():
    p=argparse.ArgumentParser();p.add_argument('--sessions',nargs=3,required=True);p.add_argument('--work',type=Path,required=True)
    p.add_argument('--timeout-hours',type=float,default=8);p.add_argument('--install',action='store_true');a=p.parse_args()
    a.work.mkdir(parents=True,exist_ok=False);deadline=time.monotonic()+a.timeout_hours*3600
    def status(phase,**fields):
        atomic_json(a.work/'status.json',dict(phase=phase,utc=datetime.now(timezone.utc).isoformat(),**fields))
        print(phase,fields,flush=True)
    try:
        previous=None
        while time.monotonic()<deadline:
            sessions,all_sessions=asyncio.run(snapshot(a.sessions))
            if any(s is None or s['status'] in ('error','cancelled','interrupted') for s in sessions):
                raise RuntimeError('A cleanup candidate did not complete; preserve evidence and inspect Studio')
            states={s['id']:s['status'] for s in sessions}
            if states!=previous:status('waiting_for_candidates',sessions=states);previous=states
            if all(s['status']=='complete' for s in sessions) and not any(s['status'] in ('processing','queued') for s in all_sessions):
                try:lock=FileLock(SESSIONS_ROOT/'.gpu.lock')
                except RuntimeError:time.sleep(15);continue
                with closing(lock):
                    selection=compare(sessions);atomic_json(a.work/'comparison.json',selection)
                    status('building_metric_selected_lab_candidate',selected=selection['selected'])
                    receipt=build(selection,a.work,install=a.install)
                    status('candidate_ready_for_human_review',selected=selection['selected'],installed=receipt['installed'],
                           headset_validated=False,production_promoted=False)
                return
            time.sleep(30)
        raise TimeoutError('Candidate wait timed out; reconstruction jobs were not interrupted')
    except Exception as exc:
        status('blocked',error=str(exc));raise


if __name__=='__main__':main()
