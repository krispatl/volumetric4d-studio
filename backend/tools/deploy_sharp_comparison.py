"""Separate, explicit SHARP/Fidelity headset experiment; never replace Preview/Lab.

Stages only completed matched research outputs. RenderCheck and image-gate review
are required before building; installation is a separate explicit command.
"""
import argparse
from contextlib import closing
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from zipfile import ZipFile
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools import deploy_single_capture as base
from tools.deploy_aimi_r5 import verify_payloads

SOURCE=Path('D:/Volumetric4D/experiments/sharp-aimi-20261022')
REPAIR='--depth-repair' in sys.argv
WORK=SOURCE/('headset-comparison-depth-v1' if REPAIR else 'headset-comparison')
PACKAGE='art.krisp.volumetric4d.sharplab'
SERIAL=os.environ.get('PICO_SERIAL') or 'CONFIGURE_PICO_SERIAL'
APK=WORK/'FidelityLab-SHARP-AB.apk'


def read():return json.loads((WORK/'delivery.json').read_text())
def save(value):base.save(WORK/'delivery.json',value)


def references():
    import numpy as np
    import torch
    from PIL import Image
    from app.pipeline.fidelity_preprocess import unpack
    from app.workers.fidelity_delivery import render_context
    from app.workers.smplx_photometric import _load_target
    from app.workers.spacetime_model import load_model,SpacetimeModel
    from app.workers.gsplat_runtime import get_rasterization
    receipt=read();selected=base.SESSIONS_ROOT/'06c2188bc5cd/selected'
    pre=unpack(selected,json.loads((selected/'observations.json').read_text()))
    with closing(base.FileLock(base.SESSIONS_ROOT/'.gpu.lock')):
        for capture in receipt['captures']:
            source=Path(capture['source']);folder=WORK/(capture['provider']+'-source-gate')
            if (folder/'cameras.json').exists():continue
            if base.digest(source)!=capture['sha256']:raise ValueError('Master changed')
            folder.mkdir(exist_ok=True)
            context=render_context(source.parent.parent);rows,fps,_=load_model(source)
            rows[:,1]+=context['floor'];scene=SpacetimeModel(rows,'cuda');rasterize=get_rasterization();entries=[]
            with torch.no_grad():
                for index in (0,4,9,14,19,24,29,34,39,44,49,54,59):
                    rgb,a,_,(h,w),(cx,cy),(sx,sy)=_load_target(pre['frame_paths'][index],pre['masks'][index],1536,precise_alpha=True)
                    view,k=context['cameras'][index];k=k.clone();k[0,2]-=cx;k[1,2]-=cy;k[0]*=sx;k[1]*=sy
                    im,alpha=scene.render(rasterize,index/fps,view.cuda(),k.cuda(),w,h,sh_degree=0,camera_model=context.get('camera_model','ortho'))
                    for name,pixels in [('master',np.uint8(im[0].clamp(0,1).cpu().numpy()*255)),
                        ('master-alpha',np.uint16(np.rint(alpha[0,...,0].clamp(0,1).cpu().numpy()*65535))),
                        ('target',np.uint8(np.clip(rgb,0,1)*255)),('alpha',np.uint16(np.rint(a*65535)))]:
                        Image.fromarray(pixels).save(folder/f'{name}-{index}.png')
                    uv=np.diag([1,-1,-1,1])@view.numpy()@np.diag([1,1,-1,1])
                    entries.append(dict(frame=index,time=index/fps,width=w,height=h,view=uv.flatten().tolist(),
                        fx=float(k[0,0]),fy=float(k[1,1]),cx=float(k[0,2]),cy=float(k[1,2])))
            base.save(folder/'cameras.json',dict(model=str(source),model_sha256=capture['sha256'],floor=context['floor'],
                camera_model=context.get('camera_model','ortho'),frames=entries))
            del scene;torch.cuda.empty_cache()


def image_gates():
    from tools.unity_image_gate import score
    for capture in read()['captures']:
        folder=WORK/(capture['provider']+'-source-gate')
        with closing(base.FileLock(base.SESSIONS_ROOT/'.gpu.lock')), (WORK/(capture['provider']+'-unity.log')).open('w') as log:
            result=subprocess.run(['powershell','-NoProfile','-File',str(base.REPO/'unity/Build-Pico.ps1'),
                '-Mode','SourceViewCheck','-ImageGate',str(folder)],stdout=log,stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW)
        if result.returncode:raise RuntimeError('Unity source-view check failed')
        renders=sorted(folder.glob('render-*'))[-1];score(folder,renders)
        shutil.copy2(renders/'image-gate.json',WORK/(capture['provider']+'-image-gate.json'))


def stage():
    status=json.loads((SOURCE/'research-status.json').read_text())
    if status['state']!=('repair_awaiting_visual_review' if REPAIR else 'awaiting_manual_quality_review'):
        raise ValueError('Both 16000-step reconstructions and evaluations must finish first; no smoke-test substitution')
    if (WORK/'delivery.json').exists():raise ValueError('Existing staging retained; do not overwrite')
    from app.unity_export import unity_bundle
    WORK.mkdir(parents=True,exist_ok=True)
    receipt=dict(package=PACKAGE,layout='Fidelity left / SHARP right',research_only=True,
        captures=[],protected_files=base.protected(),installed=False,
        existing_apps={p:base.installed_hash(SERIAL,p) for p in (base.PREVIEW,base.PACKAGE)},
        worn_stereo_validated=False,performance_72hz_validated=False)
    for provider,label in [('body','Fidelity'),('sharp','SHARP - Experimental')]:
        source=SOURCE/('sharp-depth-v1-16000' if REPAIR and provider=='sharp' else f'{provider}-16000')/'export/scene.4dgs'
        sha=base.digest(source);sid=sha[:12]
        folder=base.PROJECT/'Assets/SingleCaptures'/sid
        if folder.exists() and base.digest(folder/'model.bytes')!=sha:raise ValueError('Staged identity conflict')
        capture=dict(id=sid,name='aimi - '+label,source_session_id='06c2188bc5cd',start_seconds=2,duration_seconds=2)
        with ZipFile(io.BytesIO(unity_bundle(source,'pico-active-128k',capture=capture))) as archive:
            if not folder.exists():
                folder.mkdir(parents=True)
                for name in ('model.bytes','manifest.json','identity.json'):(folder/name).write_bytes(archive.read('Capture/'+name))
        if base.digest(folder/'model.bytes')!=sha:raise ValueError('Staging changed the master model')
        receipt['captures'].append(dict(provider=provider,id=sid,source=str(source),sha256=sha,folder=str(folder)))
    save(receipt)


def unity(mode):
    receipt=read()
    if mode=='BuildAndroid' and (WORK/'visual-blocker.json').exists():raise ValueError('Visual headset-position gate failed; repair and revalidate before packaging')
    if base.protected()!=receipt['protected_files']:raise ValueError('Protected originals changed')
    if mode=='BuildAndroid':
        if REPAIR and receipt.get('visual_review_sha256')!=receipt['captures'][1]['sha256']:
            raise ValueError('Repaired SHARP requires explicit matched headset-view visual approval')
        if not receipt.get('RenderCheck'):raise ValueError('Run both-capture GPU RenderCheck first')
        for capture in receipt['captures']:
            gate=json.loads((WORK/(capture['provider']+'-image-gate.json')).read_text())
            if gate['model_sha256']!=capture['sha256'] or not gate['profiles']['131072']['passed_all_frames']:
                raise ValueError('Matched Unity 1 dB image gate has not passed for both models')
    command=['powershell','-NoProfile','-File',str(base.REPO/'unity/Build-Pico.ps1'),'-Mode',mode,
        '-Candidate','-SharpComparison','-CaptureFolder','Assets/SingleCaptures/'+receipt['captures'][0]['id'],
        '-OppositeCaptureFolder','Assets/SingleCaptures/'+receipt['captures'][1]['id']]
    project=base.PROJECT
    if mode=='BuildAndroid':
        project=WORK/'UnityProject'
        if not (project/'clone-complete.json').exists():
            project.mkdir(exist_ok=True)
            for name in ('Assets','Packages','ProjectSettings'):
                shutil.copytree(base.PROJECT/name,project/name,dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns('Generated','Generated.meta') if name=='Assets' else None)
            shutil.copytree(base.REPO/'unity/Packages/art.krisp.volumetric4d',WORK/'Packages/art.krisp.volumetric4d',dirs_exist_ok=True)
            base.save(project/'clone-complete.json',dict(source=str(base.PROJECT),scope='Isolated comparison build; original generated scene/settings untouched'))
        command+=['-ApkOutput',str(APK),'-ProjectPath',str(project)]
    lock=base.FileLock(base.SESSIONS_ROOT/'.gpu.lock') if mode=='RenderCheck' else None
    try:
        with (WORK/(mode+'.stdout.log')).open('w') as log:
            result=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
        shutil.copy2(project/('Builds/'+mode+'.log'),WORK/(mode+'.log'))
        if result.returncode:raise RuntimeError(mode+' failed; inspect retained log')
        receipt[mode]=True;save(receipt)
    finally:
        if lock:lock.close()


def verify():
    receipt=read()
    info=base.command([base.ANDROID/'SDK/build-tools/36.0.0/aapt.exe','dump','badging',APK])
    if f"package: name='{PACKAGE}' versionCode='1' versionName='1.0.0'" not in info:raise ValueError('Wrong comparison app identity')
    models=[]
    for capture in receipt['captures']:
        path=Path(capture['folder'])/'model.bytes'
        if base.digest(path)!=capture['sha256']:raise ValueError('Staged master changed')
        models.append(path.read_bytes())
    verify_payloads(APK,models)
    receipt.update(apk=str(APK),apk_sha256=base.digest(APK),exact_pair_verified=True);save(receipt)


def install():
    if (WORK/'visual-blocker.json').exists():raise ValueError('Visual headset-position gate failed; installation blocked')
    verify();receipt=read()
    if not receipt.get('BuildAndroid'):raise ValueError('Build gates incomplete')
    for package,sha in receipt['existing_apps'].items():
        if base.installed_hash(SERIAL,package)!=sha:raise ValueError('Existing app changed since staging')
    result=base.adb(SERIAL,'install','-r',str(APK),timeout=300)
    (WORK/'install.log').write_text(result)
    if 'Success' not in result or base.installed_hash(SERIAL,PACKAGE)!=receipt['apk_sha256']:raise ValueError('Comparison installation not verified')
    for package,sha in receipt['existing_apps'].items():
        if base.installed_hash(SERIAL,package)!=sha:raise ValueError('Protected headset app changed')
    receipt['installed']=True;save(receipt)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--depth-repair',action='store_true');parser.add_argument('phase',choices=['stage','references','image_gates','RenderCheck','BuildAndroid','verify','install']);args=parser.parse_args()
    if args.phase in ('RenderCheck','BuildAndroid'):unity(args.phase)
    else:globals()[args.phase]()
