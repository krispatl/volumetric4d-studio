"""Resumable delivery phase for Fidelity; originals and Classic remain immutable."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

import numpy as np
import torch
from PIL import Image

from app.pipeline.fidelity_preprocess import unpack,require_space,save_sequential
from app.workers.fidelity_finish import refit,FinishConfig
from app.workers.fidelity_training import validation_preview_indices,write_checkpoint
from app.workers.spacetime_model import load_model,save_model,SpacetimeModel
from app.workers.smplx_photometric import _load_target
from app.unity_export import mobile_lod,BUDGETS


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_json(path,value):
    temporary=path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(value,indent=2),encoding='utf-8');temporary.replace(path)


def render_context(session):
    file=session/'export/render_context.pt'
    if file.is_file():return torch.load(file,map_location='cpu',weights_only=True)
    checkpoint=torch.load(session/'export/fidelity_checkpoint.pt',map_location='cpu',weights_only=True)
    p=checkpoint['prepared']
    report=json.loads((session/'export/training_report.json').read_text())
    return dict(version=1,cameras=p['cameras'],floor=float(np.quantile(p['samples'].numpy()[...,1],.01)),
                train_ids=p['train_ids'],held_ids=p['held_ids'],camera_model=report.get('projection_model','ortho'))


def copy_immutable(source,destination):
    # Cached observations are immutable and only ever replaced atomically by
    # Studio. NTFS hard links avoid duplicating 4K PNGs; fall back across volumes.
    try:os.link(source,destination)
    except OSError:copy_atomic(source,destination)


def copy_atomic(source,destination):
    temporary=destination.with_suffix(destination.suffix+'.tmp')
    shutil.copy2(source,temporary);temporary.replace(destination)


def finish_capture(source,work,progress=lambda p,m:None,desktop_steps=4000,mobile_steps=2000,source_metadata=None,active_export=False,finish_version=None):
    if finish_version is not None and (finish_version!=3 or not active_export or Path(source).resolve()==Path(work).resolve()):
        raise ValueError('Cleanup finishing requires a separate R5 derivative')
    started=time.monotonic()
    source=Path(source);work=Path(work);output=work/'export';output.mkdir(parents=True,exist_ok=True)
    require_space(work,512*1024**2)
    base=output/'source_before_finish.4dgs'
    if not base.exists():
        copy_atomic(source/'export/scene.4dgs',base)
    if not (output/'source_training_report.json').is_file():
        atomic_json(output/'source_training_report.json',json.loads((source/'export/training_report.json').read_text(encoding='utf-8')))
    report=json.loads((output/'source_training_report.json').read_text(encoding='utf-8'))
    if not report.get('training_config',{}).get('fidelity'):
        raise ValueError('Finishing requires a completed Fidelity capture')
    context=render_context(source)
    write_checkpoint(output/'render_context.pt',context)
    if source.resolve()!=work.resolve() and not (work/'selected/observations.json').is_file():
        # Copy metadata last: an interrupted clone cannot look complete.
        (work/'selected').mkdir(exist_ok=True)
        for entry in (source/'selected').iterdir():
            if entry.is_file() and entry.name!='observations.json' and not (work/'selected'/entry.name).exists():
                copy_immutable(entry,work/'selected'/entry.name)
        atomic_json(work/'selected/observations.json',json.loads((source/'selected/observations.json').read_text()))
    if source.resolve()!=work.resolve() and source_metadata is not None:
        atomic_json(output/'refinement_source.json',source_metadata)
        from app.pipeline.recover_selected import recover_selected
        recover_selected(source,work,progress)
    pre=unpack(work/'selected',json.loads((work/'selected/observations.json').read_text()))
    rows,fps,duration=load_model(base);floor=context['floor'];rows[:,1]+=floor
    cameras=[(v.numpy(),k.numpy()) for v,k in context['cameras']]
    indices=sorted(context['train_ids']+context['held_ids'])
    progress(.05,'Preparing all-observation finishing; original capture retained')
    refined,summary=refit(rows,pre['frame_paths'],pre['masks'],cameras,indices,fps,output/'finish-desktop',
        FinishConfig(version=finish_version or (2 if active_export else 1),iterations=desktop_steps,scale_limit=1. if active_export else .85,camera_model=context.get('camera_model','ortho')),lambda p,m:progress(.05+.5*p,m))
    exported=refined.copy();exported[:,1]-=floor
    manifest=save_model(output/'scene.4dgs',exported,fps,duration)
    source_hash=digest(output/'scene.4dgs')
    mobile_reports={}
    for n,(profile,budget) in enumerate([] if active_export else BUDGETS.items()):
        seed,selection=mobile_lod(refined,budget,duration,coverage=True)
        compact,recovery=refit(seed,pre['frame_paths'],pre['masks'],cameras,indices,fps,output/profile,
            FinishConfig(iterations=mobile_steps,mobile=True,scale_limit=1.4,camera_model=context.get('camera_model','ortho')),
            lambda p,m,n=n,profile=profile:progress(.55+.2*n+.2*p,f'{profile}: {m}'))
        compact[:,1]-=floor;save_model(output/f'{profile}.4dgs',compact,fps,duration)
        receipt=dict(original_sha256=source_hash,model_sha256=digest(output/f'{profile}.4dgs'),
            reduction_method='coverage_plus_source_refit_v1',points=len(compact),selection=selection,
            optimization=recovery)
        atomic_json(output/f'{profile}.json',receipt);mobile_reports[profile]=receipt
    report['base_training_config']=report['training_config'].copy()
    report['training_config']={**report['training_config'],'fidelity_revision':5 if active_export else 4}
    if active_export:
        from app.unity_export import temporal_counts
        report['active_export'] = dict(stored_points=len(exported), temporal_counts=temporal_counts(exported,duration),
                                      whole_clip_pruning=False, headset_validated=False)
    report['production_refinement']=summary
    if finish_version==3:
        report['quality_variant']='r5-cleanup-v1'
        report['parent_model_sha256']=digest(base)
        report['cleanup_observations']=json.loads((work/'selected/observations.json').read_text()).get('cleanup')
    report['fitted_observations']=summary['after']
    report['diagnostic_phase']='all_observations_fit'
    report['mobile_exports']=mobile_reports
    report['matte_core_recovery_version']=json.loads((work/'selected/observations.json').read_text()).get('matte_core_recovery_version',0)
    report['finishing_seconds_this_run']=time.monotonic()-started
    report['validation_scope']=report.get('validation_scope','Checkpoint-selection validation.')+' Final exported model is subsequently fit to ALL valid observations; final_validation describes the PRE-finishing checkpoint only.'
    report['validation_preview_frames']=validation_preview_indices(summary['after']['frames'])
    report['validation_preview_resolution_max_side']=2048
    report['validation_preview_layout']='target_master_black'
    report['validation_preview_model_sha256']=source_hash
    report['export_bytes']=manifest['byte_length']
    atomic_json(output/'training_report.json',report);atomic_json(output/'manifest.json',manifest)
    from app.workers.gsplat_runtime import get_rasterization
    rasterize=get_rasterization();scene=SpacetimeModel(refined,'cuda')
    with torch.no_grad():
        for i in report['validation_preview_frames']:
            rgb,a,_,(h,w),(cx,cy),(sx,sy)=_load_target(pre['frame_paths'][i],pre['masks'][i],2048,precise_alpha=True)
            view,k=cameras[i];k=k.copy();k[0,2]-=cx;k[1,2]-=cy;k[0]*=sx;k[1]*=sy
            im,pa=scene.render(rasterize,i/fps,torch.as_tensor(view,device='cuda'),torch.as_tensor(k,device='cuda'),w,h,sh_degree=0,camera_model=context.get('camera_model','ortho'))
            target=torch.as_tensor(rgb[None],device='cuda');alpha=torch.as_tensor(a[None,...,None],device='cuda')
            white=torch.cat([(target+1-alpha)[0].clamp(0,1),(im+1-pa)[0].clamp(0,1)],dim=1)
            save_sequential(Image.fromarray((white.cpu().numpy()*255).astype(np.uint8)),output/f'validation_white_{i:04d}.png')
            black=torch.cat([target[0].clamp(0,1),im[0].clamp(0,1)],dim=1)
            save_sequential(Image.fromarray((black.cpu().numpy()*255).astype(np.uint8)),output/f'validation_{i:04d}.png')
    if active_export:
        del scene
        torch.cuda.empty_cache()
        from tools.evaluate_r5 import evaluate
        audit_dir=output/f'audit-{source_hash[:12]}'
        audit_file=audit_dir/'metrics.json'
        if not audit_file.exists():
            # Interrupted evidence is retained; a fresh suffix never overwrites it.
            if audit_dir.exists():audit_dir=output/f'audit-{source_hash[:12]}-{time.time_ns()}'
            progress(.98,'Auditing native-resolution image boundaries and source-flow temporal error')
            audit=evaluate(output,work/'selected',audit_dir)
        else:audit=json.loads(audit_file.read_text())
        report['production_audit']=dict(path=str(audit_dir/'metrics.json'),metrics=audit['all_frames'],
            scope=audit['scope'],master_sha256=audit['master_sha256'],release_approved=False)
        atomic_json(output/'training_report.json',report)
    progress(1,'Fidelity finishing and fitted Pico exports complete')
    return report
