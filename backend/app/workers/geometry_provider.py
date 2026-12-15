"""Mesh-provider boundary. External SAM never shares a live trainer CUDA model."""
from dataclasses import dataclass
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image

SAM_HOME = Path('C:/Users/kris/Documents/Codex/2026-10-12/https-github-com-facebookresearch-sam-3d')


@dataclass(frozen=True)
class MeshObservation:
    vertices: np.ndarray
    joints: np.ndarray


def sam_runtime():
    paths = dict(python=os.environ.get('V4D_SAM_PYTHON', str(SAM_HOME/'work/gpu-shared/Scripts/python.exe')),
                 repo=os.environ.get('V4D_SAM_REPO', str(SAM_HOME/'outputs/KrispyKleenMotionStudio/vendor/sam-3d-body')),
                 checkpoint=os.environ.get('V4D_SAM_CHECKPOINT', 'D:/JeruMotionRuntime/models/sam/model.ckpt'),
                 mhr=os.environ.get('V4D_SAM_MHR', 'D:/JeruMotionRuntime/models/sam/assets/mhr_model.pt'))
    for name, path in paths.items():
        if not Path(path).exists():
            raise RuntimeError(f'SAM runtime {name} is missing: {path}. No silent provider fallback.')
    return paths


def prepare_sam_observations(paths, masks, poses, train_ids, held_ids, config, progress):
    from app.workers.smplx_photometric import OrthographicCamera
    from app.workers.spacetime_train import _blend_fit
    runtime = sam_runtime()
    output = Path(config.geometry_cache)
    if not config.geometry_cache:
        raise ValueError('SAM needs a dedicated geometry cache directory')
    output.mkdir(parents=True, exist_ok=True)
    frames = []
    for index in train_ids:
        with Image.open(paths[index]) as image:
            w, h = image.size
        ys, xs = np.nonzero(masks[index] > .15)
        if not len(xs):
            raise ValueError(f'No selected subject in SAM frame {index}')
        pad = .05 * max(xs.max()-xs.min(), ys.max()-ys.min())
        frames.append(dict(index=index, path=str(paths[index].resolve()),
                           bbox=[max(0,float(xs.min()-pad)), max(0,float(ys.min()-pad)),
                                 min(w,float(xs.max()+pad+1)), min(h,float(ys.max()+pad+1))]))
    assets={name:[Path(runtime[name]).stat().st_size,Path(runtime[name]).stat().st_mtime_ns]
            for name in ('checkpoint','mhr')}
    adapter_hash=hashlib.sha256(Path(__file__).with_name('sam_geometry_worker.py').read_bytes()).hexdigest()
    signature = [runtime, assets, adapter_hash, frames, [(p.stat().st_size, p.stat().st_mtime_ns) for p in paths]]
    identity = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
    receipt_path = output/'receipt.json'
    cached = json.loads(receipt_path.read_text()) if receipt_path.is_file() else {}
    cache_files_present=((output/'geometry.npz').is_file() if cached.get('version')==2 else
                         all((output/f'frame_{i:04d}.npz').is_file() for i in train_ids))
    if cached.get('identity') != identity or not cache_files_present:
        request = output/'request.json'
        request.write_text(json.dumps(dict(**runtime, output=str(output), frames=frames, identity=identity,
                                           asset_fingerprints=assets,adapter_sha256=adapter_hash)), encoding='utf-8')
        # Caller owns Studio's shared GPU lock. No trainer parameters have been
        # allocated yet. A subprocess frees all SAM CUDA memory when it exits.
        import torch
        torch.cuda.empty_cache()
        with (output/'worker.log').open('ab') as log:
            subprocess.run([runtime['python'], '-u', str(Path(__file__).with_name('sam_geometry_worker.py')),
                            '--request', str(request)], stdout=log, stderr=log, check=True,
                           creationflags=0x08000000 if os.name == 'nt' else 0)
    receipt=json.loads(receipt_path.read_text())
    if receipt.get('identity')!=identity:
        raise ValueError('SAM worker did not publish a matching geometry receipt')
    with ExitStack() as resources:
        if receipt.get('version')==2:
            archive=resources.enter_context(np.load(output/'geometry.npz',allow_pickle=False))
            if archive['indices'].tolist()!=list(train_ids):raise ValueError('SAM archive indices differ from training split')
            vertices,joints,translations=archive['vertices'],archive['joints'],archive['translations']
            data=[dict(vertices=v,joints=j,translation=t,focal=archive['focal'],faces=archive['faces'])
                  for v,j,t in zip(vertices,joints,translations,strict=True)]
        elif receipt.get('version')==1:
            data=[resources.enter_context(np.load(output/f'frame_{i:04d}.npz',allow_pickle=False)) for i in train_ids]
        else:
            raise ValueError('Unsupported SAM geometry cache version')
        for d in data:
            if not all(np.isfinite(d[key]).all() for key in ('vertices','joints','translation','focal')):
                raise ValueError('Non-finite SAM geometry cache')
            if d['joints'].shape[0]<11 or d['translation'][2]<=.1 or float(d['focal'])<=0:
                raise ValueError('Invalid MHR joints or camera in geometry cache')
        scale = float(np.median([float(d['focal'])/d['translation'][2] for d in data]))
        with Image.open(paths[0]) as image:
            center = np.asarray(image.size, np.float32)/2
        faces = data[0]['faces'].copy()
        fitted = []
        for d in data:
            def capture(points):
                # MHR is Y-up; its camera representation flips Y/Z. Bake its
                # perspective projection into our shared orthographic gauge.
                cam = points*np.array([1,-1,-1]) + d['translation']
                if (cam[:,2] <= .01).any():
                    raise ValueError('SAM mesh crosses its estimated camera plane')
                xy = float(d['focal'])*cam[:,:2]/cam[:,2,None]/scale
                z = points[:,2] - d['joints'][[9,10],2].mean()
                return np.column_stack([xy[:,0], -xy[:,1], z]).astype(np.float32)
            fitted.append(MeshObservation(capture(d['vertices']), capture(d['joints'])))
        view = np.eye(4, dtype=np.float32); view[:3,:3] = np.diag([1,-1,-1])
        view[2,3] = 1 + max(float(f.vertices[:,2].max()) for f in fitted)
        k = np.array([[scale,0,center[0]],[0,scale,center[1]],[0,0,1]], np.float32)
        camera = OrthographicCamera(view, k, 0.)
        all_fits = []
        for i in range(len(paths)):
            hi = min(int(np.searchsorted(train_ids,i)),len(train_ids)-1)
            lo = max(0,hi-1) if train_ids[hi] > i else hi
            t = float(np.clip((i-train_ids[lo])/max(1,train_ids[hi]-train_ids[lo]),0,1))
            all_fits.append(_blend_fit(fitted[lo], fitted[hi], t))
        progress(.25, 'SAM MHR initialization ready; held-out frames interpolated')
        return faces, all_fits, [camera]*len(paths), train_ids, held_ids
