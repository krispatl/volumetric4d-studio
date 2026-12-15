"""Portable Unity package plus deterministic, time-stratified mobile LOD.

Native exports are immutable. Mobile reduction is lossy, never a quality upgrade.
"""
import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
from app.workers.spacetime_model import load_model, HEADER, MAGIC, STRIDE

PACKAGE_ROOT = Path(__file__).resolve().parents[2]/'unity'/'Packages'/'art.krisp.volumetric4d'
BUDGETS = {'pico-balanced':32768,'pico-quality':65536}
ACTIVE_BUDGETS = {'pico-active-32k':32768, 'pico-active-64k':65536, 'pico-active-128k':131072}


def temporal_counts(rows, duration, threshold=1/255, samples=121):
    counts = []
    for t in np.linspace(0, duration, samples):
        alpha = rows[:,25]*np.exp(-.5*((t-rows[:,26])/rows[:,27])**2)
        counts.append(int(np.count_nonzero(alpha >= threshold)))
    return dict(threshold=threshold, minimum=min(counts), median=float(np.median(counts)), maximum=max(counts),
                scope='Temporal support only; not projected visibility or headset measurement')


def coverage_representatives(positions, weights, quota):
    """One strong representative per occupied spatial cell before filling.

    Preserves thin limb regions that pure optical-mass ranking discards. The
    subsequent source refit is still necessary; this is not an error guarantee.
    """
    ranking=np.argsort(-weights,kind='stable')
    if len(positions)<=quota:return np.arange(len(positions))
    minimum=positions.min(0);extent=float(np.ptp(positions,axis=0).max())
    if extent<1e-8:return ranking[:quota]
    low=extent/4096;high=extent*2
    def representatives(size):
        cells=np.floor((positions-minimum)/size).astype(np.int64)
        _,inverse=np.unique(cells,axis=0,return_inverse=True)
        # First occurrence in descending mass order wins deterministic ties.
        _,first=np.unique(inverse[ranking],return_index=True)
        return ranking[first]
    chosen=representatives(high)
    for _ in range(18):
        middle=(low+high)/2;candidate=representatives(middle)
        if len(candidate)>quota:low=middle
        else:high=middle;chosen=candidate
    used=np.zeros(len(positions),bool);used[chosen]=True
    return np.concatenate([chosen,ranking[~used[ranking]][:quota-len(chosen)]])


def mobile_lod(rows, budget, duration, *, coverage=False):
    if budget not in BUDGETS.values():
        raise ValueError('Unsupported mobile point budget')
    if len(rows)<=budget:
        return rows.copy(), {'reduced':False,'opacity_compensation_max':1.}
    # Quotas preserve each occupied temporal bin, not merely globally bright
    # splats. Sort stable ties by source ID for reproducible builds.
    bins = np.clip((rows[:,26]/max(duration,1e-6)*64).astype(int),0,63)
    unique,counts = np.unique(bins,return_counts=True)
    # Reserve one for each occupied bin first; flooring then forcing a minimum
    # can exceed the budget when most bins contain only a single primitive.
    capacity=counts-1
    allocation=capacity*((budget-len(unique))/capacity.sum())
    quotas=1+np.floor(allocation).astype(int)
    while quotas.sum()<budget:
        for j in np.argsort(-(1+allocation-quotas),kind='stable'):
            if quotas[j]<counts[j]: quotas[j]+=1
            if quotas.sum()==budget: break
    axes = np.sort(rows[:,10:13],axis=1)
    area = axes[:,-1]*axes[:,-2]
    weight = -np.log1p(-np.clip(rows[:,25],0,.995))*area
    chosen=[]; gains=[]
    for bucket,quota in zip(unique,quotas):
        ids=np.flatnonzero(bins==bucket)
        if coverage:
            time=(bucket+.5)*duration/64
            positions=rows[ids,:3]+rows[ids,3:6]*(time-rows[ids,26,None])
            ranking=coverage_representatives(positions,weight[ids],quota)
        else:
            ranking=np.argsort(-weight[ids],kind='stable')[:quota]
        keep=ids[ranking]
        chosen.extend(keep.tolist())
        # Bounded optical-depth compensation retains coverage after pruning.
        # This is approximate; no source-view equivalence is promised.
        gain=min(3.,float(weight[ids].sum()/max(weight[keep].sum(),1e-12)))
        gains.extend([gain]*len(keep))
    selected=rows[np.asarray(chosen)].copy()
    selected[:,25]=1-np.power(1-selected[:,25],np.asarray(gains))
    return selected,{'reduced':True,'opacity_compensation_max':max(gains),
                     'selection_method':'spatial_temporal_coverage' if coverage else 'temporal_optical_mass'}


def unity_bundle(path, profile='pico-quality', *, capture=None):
    if profile not in {*BUDGETS, *ACTIVE_BUDGETS}:
        raise ValueError('Choose a supported legacy or active Pico profile')
    path=Path(path)
    rows,fps,duration=load_model(path)
    source_hash=hashlib.sha256(path.read_bytes()).hexdigest()
    optimized=path.parent/f'{profile}.4dgs';provenance=path.parent/f'{profile}.json'
    if profile in ACTIVE_BUDGETS:
        selected = rows
        receipt = dict(reduction_method='full_master_active_culling_v1', reduced=False,
                       active_budget=ACTIVE_BUDGETS[profile], stored_points=len(rows),
                       temporal_counts=temporal_counts(rows,duration),
                       overflow_policy='Fail visibly; never discard arbitrary primitives')
    elif optimized.exists() or provenance.exists():
        if not optimized.is_file() or not provenance.is_file():
            raise ValueError('Pico recovery is incomplete; retry the Fidelity finishing job')
        receipt=json.loads(provenance.read_text(encoding='utf-8'))
        if (not isinstance(receipt,dict) or receipt.get('original_sha256')!=source_hash or
            receipt.get('model_sha256')!=hashlib.sha256(optimized.read_bytes()).hexdigest() or
            receipt.get('reduction_method')!='coverage_plus_source_refit_v1' or
            not isinstance(receipt.get('selection'),dict) or not isinstance(receipt.get('optimization'),dict)):
            raise ValueError('Pico recovery does not match this capture; retry finishing')
        selected,mobile_fps,mobile_duration=load_model(optimized)
        if (len(selected)>BUDGETS[profile] or len(selected)!=receipt.get('points') or
            mobile_fps!=fps or mobile_duration!=duration):
            raise ValueError('Invalid Pico recovery dimensions')
        receipt={k:receipt[k] for k in ('reduction_method','selection','optimization')}
    else:
        selected,receipt=mobile_lod(rows,BUDGETS[profile],duration)
        receipt['reduction_method']='temporal_optical_mass_pruning'
    model=HEADER.pack(MAGIC,1,len(selected),1,STRIDE,fps,duration)+selected.astype('<f4').tobytes()
    manifest=dict(format='volumetric4d.unity-bundle.v1',profile=profile,
        original_points=len(rows),export_points=len(selected),fps=fps,duration_seconds=duration,
        original_sha256=source_hash,
        model_sha256=hashlib.sha256(model).hexdigest(),byte_length=len(model),
        source_coordinates='right-handed, Y up, +Z towards capture camera',
        unity_conversion='Reflect Z for positions, velocities, covariance and view directions in shader',
        estimated_scale=True,representation='continuous-time conditional Gaussians',
        headset_tested=False,limitations=['Lossy mobile reduction','Unseen surfaces are estimated',
          'Per-eye center-depth ordering is not per-pixel transparency sorting',
          'Opaque scene depth supported; no global ordering against other transparent objects'],**receipt)
    report_path = path.parent/'training_report.json'
    report = json.loads(report_path.read_text(encoding='utf-8')) if report_path.is_file() else {}
    config = report.get('training_config',{})
    if config.get('initialization_provider')=='sharp':
        manifest.update(initialization_provider='sharp',research_only=True,camera_model=report.get('camera_model'),
            initialization_provenance=report.get('sharp_initialization',{}))
    if profile in ACTIVE_BUDGETS:
        manifest.update(format='volumetric4d.unity-bundle.v2', geometry_provider=config.get('geometry_provider','smplx'),
            quality_revision=config.get('fidelity_revision',0),
            limitations=['Unseen surfaces are estimated','Per-eye center-depth ordering is not per-pixel transparency sorting',
                         'Active-budget overflow requires a larger verified profile; no silent quality reduction',
                         'No global ordering against other transparent objects'])
        if report.get('camera_model')=='calibrated_pinhole':
            # Unity's existing manifest reader expects an integer revision.
            # MV1 is a different fitting path, never monocular R1 or SMPL-X.
            manifest.update(quality_revision=1,fidelity_mode='MV1',
                geometry_provider='calibrated_silhouette_hull',camera_model='calibrated_pinhole',
                scale_source='measured_board_metres; calibration and floor placement remain estimates')
    if capture is not None:
        manifest['capture']={k:capture[k] for k in ('id','name','source_session_id','start_seconds','duration_seconds') if k in capture}
    output=io.BytesIO()
    with zipfile.ZipFile(output,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
        archive.writestr('Capture/model.bytes',model)
        archive.writestr('Capture/manifest.json',json.dumps(manifest,indent=2))
        if capture is not None:archive.writestr('Capture/identity.json',json.dumps(manifest['capture'],indent=2))
        for file in sorted(PACKAGE_ROOT.rglob('*')):
            if file.is_file() and file.suffix in {'.cs','.shader','.compute','.json','.md','.asmdef'}:
                archive.write(file,'UnityPackage/art.krisp.volumetric4d/'+file.relative_to(PACKAGE_ROOT).as_posix())
        archive.writestr('START-HERE.txt',
            '1. Extract this ZIP. In Unity 6 Package Manager choose Add package from disk; select UnityPackage/art.krisp.volumetric4d/package.json.\n'
            '2. Copy Capture/model.bytes into Assets. Use GameObject > Volumetric4D > Player; assign model.bytes to Model.\n'
            f'   Set Active Budget to {ACTIVE_BUDGETS.get(profile,65536)} BEFORE loading. The active budget is separate from stored point count.\n'
            '3. Set up your PICO XR Origin and Android ARM64/Vulkan using the official PICO SDK. Read package README.md.\n'
            '   In URP, add FidelityRendererFeature to your Universal Renderer asset. It preserves source RGB while compositing linear premultiplied MR transparency.\n'
            '4. Play, pause or scrub using VolumetricPlayer. Build for PICO 4 Ultra. Profile on the headset before shipping.\n'
            'This package is local/offline. It does not include licensed SMPL-X assets, source video, or PICO SDK.\n')
    return output.getvalue()
