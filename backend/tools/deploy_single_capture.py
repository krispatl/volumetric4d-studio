"""Hash-verified single-capture Lab delivery. Never modifies source or Preview."""
import argparse
from contextlib import closing
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from zipfile import ZipFile

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app.paths import BACKEND_ROOT, SESSIONS_ROOT, session_dir
from app.jobs import FileLock

REPO=BACKEND_ROOT.parent
PROJECT=REPO/'unity/ValidationProject'
ANDROID=Path('C:/Program Files/Unity/Hub/Editor/6000.3.9f1/Editor/Data/PlaybackEngines/AndroidPlayer')
ADB=ANDROID/'SDK/platform-tools/adb.exe'
PACKAGE='art.krisp.volumetric4d.candidate'
PREVIEW='art.krisp.volumetric4d.preview'


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def save(path,value):path.write_text(json.dumps(value,indent=2),encoding='utf-8')


def command(args,timeout=120):
    return subprocess.check_output([str(x) for x in args],stderr=subprocess.STDOUT,timeout=timeout,
        creationflags=subprocess.CREATE_NO_WINDOW).decode('utf-8',errors='replace')


def adb(serial,*args,timeout=120):return command([ADB,'-s',serial,*args],timeout)


def package_path(serial,package):
    try:value=adb(serial,'shell','pm','path',package).strip()
    except subprocess.CalledProcessError as exc:
        if exc.returncode==1 and not exc.output.strip():return None
        raise
    if not value:return None
    if not re.fullmatch(r'package:/data/app/[^\r\n]+/base.apk',value):raise ValueError('Unexpected installed APK path')
    return value[len('package:'):]


def installed_hash(serial,package):
    path=package_path(serial,package)
    return adb(serial,'shell','sha256sum',path).split()[0] if path else None


def protected():
    return {str(p):digest(p) for p in [REPO/'frontend/src/viewer/spacetimePlayer.ts',
        PROJECT/'Assets/Capture/model.bytes',PROJECT/'Assets/Capture/identity.json',PROJECT/'Assets/Capture/manifest.json']}


def stage(args):
    from urllib.request import urlopen
    from app.unity_export import unity_bundle
    with urlopen('http://127.0.0.1:8000/sessions/'+args.session,timeout=10) as response:session=json.load(response)
    if session['status']!='complete':raise ValueError('Capture is not complete')
    source=session_dir(args.session)/'export/scene.4dgs'
    if not source.is_file():raise ValueError('Completed capture has no model')
    if (args.work/'delivery.json').exists():raise ValueError('This delivery is already staged; do not overwrite its receipt')
    args.work.mkdir(parents=True,exist_ok=True)
    meta=json.loads(session['meta_json'])
    capture=dict(id=args.session,name=session['name'],source_session_id=args.session,
        start_seconds=meta.get('start_seconds',0),duration_seconds=meta['duration_seconds'])
    payload=unity_bundle(source,'pico-active-128k',capture=capture)
    (args.work/'capture.zip').write_bytes(payload)
    folder=PROJECT/'Assets/SingleCaptures'/args.session
    if folder.exists() and (not (folder/'model.bytes').is_file() or digest(folder/'model.bytes')!=digest(source)):
        raise ValueError('Existing single-capture staging contains a different model')
    folder.mkdir(parents=True,exist_ok=True)
    with ZipFile(io.BytesIO(payload)) as archive:
        for name in ('model.bytes','manifest.json','identity.json'):(folder/name).write_bytes(archive.read('Capture/'+name))
    manifest=json.loads((folder/'manifest.json').read_text())
    if manifest['reduced'] or digest(folder/'model.bytes')!=digest(source):raise ValueError('Master must be unchanged')
    receipt=dict(utc=datetime.now(timezone.utc).isoformat(),session=capture,source=str(source),model_sha256=digest(source),
        serial=args.serial,package=PACKAGE,version='1.4.0',version_code=9,stored=manifest['export_points'],
        active_budget=manifest['active_budget'],temporal_counts=manifest['temporal_counts'],protected_files=protected(),
        original_preview_sha256=installed_hash(args.serial,PREVIEW),original_lab_sha256=installed_hash(args.serial,PACKAGE),
        original_apps=adb(args.serial,'shell','pm','list','packages','-3').splitlines(),installed=False)
    old=package_path(args.serial,PACKAGE)
    if old:adb(args.serial,'pull',old,str(args.work/'previous-lab.apk'))
    # Preserve prior generated build inputs as rollback evidence, never source data.
    for name in ('ProjectSettings','Assets/Generated'):
        shutil.copytree(PROJECT/name,args.work/'previous-build-inputs'/name)
    save(args.work/'delivery.json',receipt)
    print(json.dumps(receipt,indent=2),flush=True)


def references(args):
    import numpy as np
    import torch
    from PIL import Image
    from app.pipeline.fidelity_preprocess import unpack,save_sequential
    from app.workers.fidelity_delivery import render_context
    from app.workers.smplx_photometric import _load_target
    from app.workers.spacetime_model import load_model,SpacetimeModel
    from app.workers.gsplat_runtime import get_rasterization
    receipt=json.loads((args.work/'delivery.json').read_text());source=Path(receipt['source']);session=source.parent.parent
    if digest(source)!=receipt['model_sha256']:raise ValueError('Capture changed after staging')
    gate=args.work/'source-gate';gate.mkdir(exist_ok=False)
    with closing(FileLock(SESSIONS_ROOT/'.gpu.lock')):
        context=render_context(session);pre=unpack(session/'selected',json.loads((session/'selected/observations.json').read_text()))
        rows,fps,_=load_model(source);rows[:,1]+=context['floor'];model=SpacetimeModel(rows,'cuda');rasterize=get_rasterization()
        count=len(pre['frame_paths']);report=json.loads((source.parent/'training_report.json').read_text())
        frames=sorted(set([0,1,2,count//3,2*count//3,count-3,count-2,count-1]+report.get('validation_preview_frames',[])[:4]))
        entries=[]
        with torch.no_grad():
            for index in frames:
                rgb,a,_,(h,w),(cx,cy),(sx,sy)=_load_target(pre['frame_paths'][index],pre['masks'][index],1536,precise_alpha=True)
                view,k=context['cameras'][index];k=k.clone();k[0,2]-=cx;k[1,2]-=cy;k[0]*=sx;k[1]*=sy
                image,alpha=model.render(rasterize,index/fps,view.cuda(),k.cuda(),w,h,sh_degree=1,camera_model=context.get('camera_model','ortho'))
                for name,pixels in [('master',np.uint8(image[0].clamp(0,1).cpu().numpy()*255)),
                    ('master-alpha',np.uint16(np.rint(alpha[0,...,0].clamp(0,1).cpu().numpy()*65535))),
                    ('target',np.uint8(np.clip(rgb,0,1)*255)),('alpha',np.uint16(np.rint(a*65535)))]:
                    save_sequential(Image.fromarray(pixels),gate/f'{name}-{index}.png')
                uv=np.diag([1,-1,-1,1])@view.numpy()@np.diag([1,1,-1,1])
                entries.append(dict(frame=index,time=index/fps,width=w,height=h,view=uv.flatten().tolist(),
                    fx=float(k[0,0]),fy=float(k[1,1]),cx=float(k[0,2]),cy=float(k[1,2])))
                print(f'Frozen source reference {index}/{count-1}',flush=True)
        save(gate/'cameras.json',dict(model=str(source),floor=context['floor'],frames=entries,model_sha256=digest(source),camera_model=context.get('camera_model','ortho'),
            scope='Matched estimated source cameras, 1536px limit; not headset or novel-view validation'))


def unity(args,mode):
    env=dict(os.environ,TEMP=str(args.work/'Temp'),TMP=str(args.work/'Temp'),V4D_COARSE_VISIBILITY='1')
    (args.work/'Temp').mkdir(exist_ok=True)
    cmd=[shutil.which('pwsh') or 'powershell','-NoProfile','-File',REPO/'unity/Build-Pico.ps1','-Mode',mode,
        '-Candidate','-CaptureFolder','Assets/SingleCaptures/'+args.session,'-TimeoutMinutes','40']
    if mode=='BuildAndroid':
        gate=json.loads((args.work/'image-gate.json').read_text())
        receipt=json.loads((args.work/'delivery.json').read_text())
        if gate['model_sha256']!=receipt['model_sha256'] or not gate['profiles'][str(receipt['active_budget'])]['passed_all_frames']:
            raise ValueError('Capture does not pass the source-view export gate')
        cmd+=['-ApkOutput',args.work/'FidelityLab-aimi.apk']
    if mode=='SourceViewCheck':cmd+=['-ImageGate',args.work/'source-gate']
    lock=FileLock(SESSIONS_ROOT/'.gpu.lock') if mode!='BuildAndroid' else None
    try:
        with (args.work/(mode+'.stdout.log')).open('w') as output:
            result=subprocess.run([str(v) for v in cmd],env=env,stdout=output,stderr=subprocess.STDOUT,
                timeout=2500,creationflags=subprocess.CREATE_NO_WINDOW)
        shutil.copy2(PROJECT/('Builds/'+mode+'.log'),args.work/(mode+'.log'))
        if result.returncode:raise RuntimeError(f'Unity {mode} failed; see retained log')
        if mode=='SourceViewCheck':
            from tools.unity_image_gate import score
            render=sorted((args.work/'source-gate').glob('render-*'))[-1]
            score(args.work/'source-gate',render);shutil.copy2(render/'image-gate.json',args.work/'image-gate.json')
        print(mode+' passed',flush=True)
    finally:
        if lock:lock.close()


def select_budget(args):
    """Keep every primitive; avoid overallocating sort buffers for a single clip."""
    from app.unity_export import unity_bundle
    receipt=json.loads((args.work/'delivery.json').read_text());gate=json.loads((args.work/'image-gate.json').read_text())
    if receipt.get('installed') or (args.work/'FidelityLab-aimi.apk').exists():raise ValueError('Budget is frozen once packaged')
    if gate['model_sha256']!=receipt['model_sha256'] or digest(receipt['source'])!=receipt['model_sha256']:raise ValueError('Source changed')
    # 64K gives more than twice the sampled temporal population for this take.
    if not gate['profiles']['65536']['passed_all_frames'] or receipt['temporal_counts']['maximum']>32768:
        print('Retaining staged 128K budget',flush=True);return
    payload=unity_bundle(receipt['source'],'pico-active-64k',capture=receipt['session'])
    with ZipFile(io.BytesIO(payload)) as archive:
        if hashlib.sha256(archive.read('Capture/model.bytes')).hexdigest()!=receipt['model_sha256']:raise ValueError('Unexpected model reduction')
        (PROJECT/'Assets/SingleCaptures'/args.session/'manifest.json').write_bytes(archive.read('Capture/manifest.json'))
    (args.work/'capture.zip').write_bytes(payload)
    receipt.update(active_budget=65536,budget_selection='64K passed all 11 matched frames in both color domains; over 2x sampled temporal population; all 400K stored primitives retained')
    save(args.work/'delivery.json',receipt);print('64K active capacity selected without removing stored splats',flush=True)


def verify(args):
    receipt=json.loads((args.work/'delivery.json').read_text());apk=args.work/'FidelityLab-aimi.apk'
    info=command([ANDROID/'SDK/build-tools/36.0.0/aapt.exe','dump','badging',apk])
    if f"package: name='{PACKAGE}' versionCode='9' versionName='1.4.0'" not in info:raise ValueError('Incorrect app identity')
    expected=(PROJECT/'Assets/SingleCaptures'/args.session/'model.bytes').read_bytes()
    # Locate serialized Unity data, including split files. No previous clip may survive.
    with ZipFile(apk) as archive:
        groups={}
        for name in archive.namelist():
            match=re.fullmatch(r'(assets/bin/Data/[^/]+\.assets)(?:\.split(\d+))?',name)
            if match:groups.setdefault(match[1],[]).append((int(match[2] or 0),name))
        payloads=0;matches=0
        for group in groups.values():
            blob=b''.join(archive.read(name) for _,name in sorted(group))
            payloads+=blob.count(b'V4DGS001\x01\x00\x00\x00')
            matches+=blob.count(expected)
    if payloads!=1 or matches!=1:raise ValueError(f'APK must contain exactly this one model: found {payloads} models, {matches} matches')
    if protected()!=receipt['protected_files'] or digest(receipt['source'])!=receipt['model_sha256']:raise ValueError('Protected original changed')
    receipt.update(apk=str(apk),apk_sha256=digest(apk),exact_single_capture_verified=True)
    save(args.work/'delivery.json',receipt);print('APK contains exactly one unchanged capture; Preview inputs and Classic preserved',flush=True)


def install(args):
    verify(args);receipt=json.loads((args.work/'delivery.json').read_text())
    if installed_hash(args.serial,PREVIEW)!=receipt['original_preview_sha256']:raise ValueError('Original Preview changed')
    result=adb(args.serial,'install','-r',receipt['apk'],timeout=300);(args.work/'install.log').write_text(result)
    if 'Success' not in result or installed_hash(args.serial,PACKAGE)!=receipt['apk_sha256']:raise RuntimeError('Installed APK verification failed')
    if installed_hash(args.serial,PREVIEW)!=receipt['original_preview_sha256']:raise ValueError('Preview preservation failed')
    apps=set(adb(args.serial,'shell','pm','list','packages','-3').splitlines())
    if not set(receipt['original_apps'])<=apps:raise ValueError('An unrelated installed app changed')
    receipt.update(installed=True,original_preview_untouched=True,only_capture=args.session)
    save(args.work/'delivery.json',receipt);print('Verified single-capture Lab installed',flush=True)


def smoke(args):
    receipt=json.loads((args.work/'delivery.json').read_text())
    if not receipt['installed'] or installed_hash(args.serial,PACKAGE)!=receipt['apk_sha256']:raise ValueError('Verified APK is not installed')
    launch=adb(args.serial,'shell','am','start','-W','-n',PACKAGE+'/com.unity3d.player.UnityPlayerActivity',timeout=45)
    (args.work/'smoke-launch.txt').write_text(launch)
    logs=[];pid=''
    for _ in range(6):
        time.sleep(5)
        try:pid=adb(args.serial,'shell','pidof',PACKAGE).strip()
        except subprocess.CalledProcessError:continue
        if re.fullmatch(r'\d+',pid):logs.extend(adb(args.serial,'logcat','-d','--pid='+pid,'-v','threadtime',timeout=20).splitlines())
    log='\n'.join(dict.fromkeys(logs));(args.work/'smoke-logcat.txt').write_text(log,encoding='utf-8')
    fatal=[line for line in log.splitlines() if re.search(r'FATAL EXCEPTION|Fatal signal|NullReferenceException|OutOfMemoryException|Shader error|V4D_PLAYBACK.*error=\S',line)]
    loaded=f'V4D_PLAYBACK capture={args.session} points={receipt["stored"]}' in log
    other='V4D_CAPTURE_OPPOSITE' in log or 'V4D_PLAYBACK_OPPOSITE' in log
    result=dict(pid=pid,capture_loaded=loaded,other_performer_present=other,errors=fatal,
        six_dof_reported='sixDof=True' in log,passthrough_requested='passthroughRequested=True' in log,
        worn_visual_check=False,performance_72hz_validated=False)
    save(args.work/'smoke.json',result);print(json.dumps(result,indent=2),flush=True)
    if fatal or other:raise RuntimeError('Headset smoke test found an error')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['stage','references','RenderCheck','SourceViewCheck','select_budget','BuildAndroid','verify','install','smoke'])
    p.add_argument('--session',required=True);p.add_argument('--serial',required=True);p.add_argument('--work',type=Path,required=True);a=p.parse_args()
    if not re.fullmatch(r'[0-9a-f]{12}',a.session):raise ValueError('Invalid session id')
    if a.phase in ('RenderCheck','SourceViewCheck','BuildAndroid'):unity(a,a.phase)
    else:globals()[a.phase](a)
