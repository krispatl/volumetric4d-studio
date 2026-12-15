"""Explicit, rollback-preserving aimi/R5 pair delivery for the connected Pico."""
import argparse
import json
import re
import shutil
import sys
import os
import subprocess
import time
from pathlib import Path
from zipfile import ZipFile
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools import deploy_single_capture as base

WORK=Path('D:/Volumetric4D/experiments/aimi-r5-pair-20261022')
AIMI=Path('C:/Users/kris/Documents/Codex/2026-10-22/fidelity-aimi')
OLD=Path('D:/Volumetric4D/experiments/r5-dual-lab-20261018')
SERIAL=os.environ.get('PICO_SERIAL') or 'CONFIGURE_PICO_SERIAL'
IDS=('06c2188bc5cd','ba5cce38b579')
APK=WORK/'FidelityLab-aimi-R5.apk'
def read():return json.loads((WORK/'delivery.json').read_text())
def save(r):base.save(WORK/'delivery.json',r)
def stage():
    if (WORK/'delivery.json').exists():raise ValueError('Immutable existing delivery')
    WORK.mkdir(parents=True,exist_ok=True)
    r=dict(protected_files=base.protected(),preview_sha256=base.installed_hash(SERIAL,base.PREVIEW),
        previous_lab_sha256=base.installed_hash(SERIAL,base.PACKAGE),
        original_apps=base.adb(SERIAL,'shell','pm','list','packages','-3').splitlines(),captures=[],installed=False)
    old=base.package_path(SERIAL,base.PACKAGE)
    if old:base.adb(SERIAL,'pull',old,str(WORK/'previous-lab.apk'))
    for sid,folder,gate_path in [(IDS[0],base.PROJECT/'Assets/SingleCaptures'/IDS[0],AIMI/'image-gate.json'),
                               (IDS[1],OLD/'LabCaptures/Primary',OLD/'gate-primary.json')]:
        manifest=json.loads((folder/'manifest.json').read_text());gate=json.loads(gate_path.read_text())
        source=base.session_dir(sid)/'export/scene.4dgs'
        sha=base.digest(source)
        if sha!=manifest['model_sha256'] or sha!=gate['model_sha256'] or base.digest(folder/'model.bytes')!=sha:raise ValueError('Model identity mismatch')
        if manifest['reduced'] or not gate['profiles'][str(manifest['active_budget'])]['passed_all_frames']:raise ValueError('Quality gate failed')
        dest=base.PROJECT/'Assets/SingleCaptures'/sid
        if dest!=folder:
            if dest.exists():raise ValueError('Do not overwrite existing capture staging')
            dest.mkdir(parents=True)
            for name in ('model.bytes','identity.json','manifest.json'):shutil.copy2(folder/name,dest/name)
        shutil.copy2(gate_path,WORK/(sid+'-prior-image-gate.json'))
        r['captures'].append(dict(id=sid,source=str(source),sha256=sha,stored=manifest['export_points'],budget=manifest['active_budget']))
    r['runtime_hashes']={str(p):base.digest(p) for p in [base.PROJECT/'Assets/HeadsetPlayback.cs',*sorted((base.REPO/'unity/Packages/art.krisp.volumetric4d/Runtime').rglob('*'))] if p.is_file()}
    save(r);print(json.dumps(r['captures']),flush=True)

def unity(mode):
    r=read()
    if base.protected()!=r['protected_files']:raise ValueError('Protected source changed')
    if mode=='BuildAndroid' and not r.get('RenderCheck'):raise ValueError('Pair rendering test required')
    env=dict(os.environ,TEMP=str(WORK/'Temp'),TMP=str(WORK/'Temp'),V4D_COARSE_VISIBILITY='1')
    (WORK/'Temp').mkdir(exist_ok=True)
    cmd=['powershell','-NoProfile','-File',str(base.REPO/'unity/Build-Pico.ps1'),'-Mode',mode,'-Candidate',
         '-CaptureFolder','Assets/SingleCaptures/'+IDS[0],'-OppositeCaptureFolder','Assets/SingleCaptures/'+IDS[1]]
    if mode=='BuildAndroid':cmd+=['-ApkOutput',str(APK)]
    lock=base.FileLock(base.SESSIONS_ROOT/'.gpu.lock') if mode=='RenderCheck' else None
    try:
        with (WORK/(mode+'.stdout.log')).open('w') as out:
            result=subprocess.run(cmd,env=env,stdout=out,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW,timeout=2800)
        shutil.copy2(base.PROJECT/('Builds/'+mode+'.log'),WORK/(mode+'.log'))
        if result.returncode:raise RuntimeError(mode+' failed; log retained')
        r[mode]=True;save(r);print(mode+' passed',flush=True)
    finally:
        if lock:lock.close()

def verify_payloads(apk,models):
    counts=[0]*len(models);total=0
    with ZipFile(apk) as archive:
        groups={}
        for name in archive.namelist():
            m=re.fullmatch(r'(assets/bin/Data/[^/]+\.assets)(?:\.split(\d+))?',name)
            if m:groups.setdefault(m[1],[]).append((int(m[2] or 0),name))
        for group in groups.values():
            blob=b''.join(archive.read(n) for _,n in sorted(group))
            total+=blob.count(b'V4DGS001\x01\x00\x00\x00')
            for i,model in enumerate(models):counts[i]+=blob.count(model)
    if total!=2 or counts!=[1,1]:raise ValueError(f'Expected exactly two requested models, found {total}, matches {counts}')

def verify():
    r=read();info=base.command([base.ANDROID/'SDK/build-tools/36.0.0/aapt.exe','dump','badging',APK])
    if f"package: name='{base.PACKAGE}' versionCode='10' versionName='1.4.1'" not in info:raise ValueError('Wrong app identity')
    models=[]
    for c in r['captures']:
        p=base.PROJECT/'Assets/SingleCaptures'/c['id']/'model.bytes'
        if base.digest(p)!=c['sha256'] or base.digest(c['source'])!=c['sha256']:raise ValueError('Model changed')
        models.append(p.read_bytes())
    verify_payloads(APK,models)
    if base.protected()!=r['protected_files']:raise ValueError('Protected originals changed')
    if any(base.digest(p)!=sha for p,sha in r['runtime_hashes'].items()):raise ValueError('Renderer changed since quality evidence')
    r.update(apk=str(APK),apk_sha256=base.digest(APK),exact_pair_verified=True);save(r)
    print('Exact two full models verified; Classic and Preview preserved',flush=True)

def install():
    verify();r=read()
    if base.installed_hash(SERIAL,base.PREVIEW)!=r['preview_sha256']:raise ValueError('Preview changed')
    result=base.adb(SERIAL,'install','-r',str(APK),timeout=300)
    (WORK/'install.log').write_text(result)
    if 'Success' not in result or base.installed_hash(SERIAL,base.PACKAGE)!=r['apk_sha256']:raise ValueError('Install not verified')
    if base.installed_hash(SERIAL,base.PREVIEW)!=r['preview_sha256']:raise ValueError('Preview changed')
    if not set(r['original_apps'])<=set(base.adb(SERIAL,'shell','pm','list','packages','-3').splitlines()):raise ValueError('An unrelated app removed')
    r['installed']=True;save(r);print('Pico pair installation verified',flush=True)

def smoke():
    r=read()
    if not r['installed'] or base.installed_hash(SERIAL,base.PACKAGE)!=r['apk_sha256']:raise ValueError('Candidate not installed')
    result=base.adb(SERIAL,'shell','am','start','-W','-n',base.PACKAGE+'/com.unity3d.player.UnityPlayerActivity',timeout=45)
    (WORK/'launch.txt').write_text(result)
    time.sleep(25)
    pid=base.adb(SERIAL,'shell','pidof',base.PACKAGE).strip()
    if not re.fullmatch(r'\d+',pid):raise ValueError('App is not running')
    log=base.adb(SERIAL,'logcat','-d','--pid='+pid,'-v','threadtime')
    (WORK/'smoke-logcat.txt').write_text(log,encoding='utf-8')
    errors=[line for line in log.splitlines() if re.search(r'FATAL EXCEPTION|Fatal signal|NullReferenceException|OutOfMemoryException|V4D_PLAYBACK.*error=\S',line)]
    state=base.adb(SERIAL,'shell','dumpsys','power');(WORK/'power.txt').write_text(state)
    evidence=dict(pid=pid,primary_loaded=f'V4D_PLAYBACK capture={IDS[0]} points=400000' in log,
        opposite_loaded=f'V4D_PLAYBACK_OPPOSITE capture={IDS[1]} points=1200000' in log,
        errors=errors,awake='mWakefulness=Awake' in state,worn_visual_check=False,performance_72hz_validated=False)
    base.save(WORK/'smoke.json',evidence);print(json.dumps(evidence,indent=2),flush=True)
    if errors:raise ValueError('Headset runtime error')

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['stage','RenderCheck','BuildAndroid','verify','install','smoke']);a=parser.parse_args()
    if a.phase in ('RenderCheck','BuildAndroid'):unity(a.phase)
    else:globals()[a.phase]()
