"""Isolated SHARP process: original RGB in, explicit linear-color geometry out.

Executed by the installed SHARP interpreter, never imported into Studio's CUDA
process. The caller must hold Studio's shared GPU lock for this process lifetime.
No downloads, environment changes, automatic precision or resolution reduction.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def run(request_path):
    request=json.loads(Path(request_path).read_text(encoding='utf-8'))
    root=Path(request['sharp_root']);checkpoint=Path(request['checkpoint'])
    if not checkpoint.is_file():raise FileNotFoundError('Local SHARP checkpoint required; no automatic download')
    sys.path.insert(0,str(root/'src'))
    import numpy as np
    import torch
    from PIL import Image
    from sharp.models import create_predictor,PredictorParams
    from sharp.cli.predict import predict_image
    if not torch.cuda.is_available():raise RuntimeError('SHARP CUDA unavailable; no silent CPU fallback')
    model_hash=digest(checkpoint)
    revision=subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True).strip()
    # Include local source contents, not only a possibly dirty Git revision.
    code_hash=hashlib.sha256(b''.join(p.relative_to(root).as_posix().encode()+p.read_bytes()
        for p in sorted((root/'src/sharp').rglob('*.py')))).hexdigest()
    torch.cuda.reset_peak_memory_stats()
    model=None
    for frame in request['frames']:
        image_path=Path(frame['image']);output=Path(frame['output']);output.parent.mkdir(parents=True,exist_ok=True)
        identity=dict(version=1,source_sha256=digest(image_path),checkpoint_sha256=model_hash,
            sharp_revision=revision,sharp_source_sha256=code_hash,focal_px=float(frame['focal_px']),
            color_space='linearRGB',coordinates='OpenCV',quaternion_order='wxyz',research_only=True,
            precision='float32',internal_resolution=[1536,1536])
        receipt=output.with_suffix('.json')
        if output.exists():
            old=json.loads(receipt.read_text())
            if any(old.get(k)!=v for k,v in identity.items()) or digest(output)!=old['output_sha256']:
                raise ValueError('SHARP cache identity mismatch; use a new research workspace')
            print('SHARP cached '+str(frame['index']),flush=True);continue
        if model is None:
            print('Loading local SHARP weights without duplicate checkpoint buffers',flush=True)
            # Shape-only construction avoids allocating and initializing a second
            # 2.8GB copy of weights on this 32GB host. Only the composer's scalar
            # constants need real CPU tensors during construction.
            from sharp.models import composer
            original_constants=composer._get_scale_activation_constant
            def cpu_constants(*args):
                with torch.device('cpu'):return original_constants(*args)
            composer._get_scale_activation_constant=cpu_constants
            try:
                with torch.device('meta'):model=create_predictor(PredictorParams())
            finally:composer._get_scale_activation_constant=original_constants
            state=torch.load(checkpoint,map_location='cpu',weights_only=True,mmap=True)
            model.load_state_dict(state,assign=True);del state
            import gc
            gc.collect()
            model.eval().cuda()
        started=time.monotonic()
        with Image.open(image_path) as im:rgb=np.array(im.convert('RGB'))
        with torch.inference_mode():gaussians=predict_image(model,rgb,identity['focal_px'],torch.device('cuda'))
        arrays={name:getattr(gaussians,name).detach().cpu().numpy()[0] for name in
            ('mean_vectors','singular_values','quaternions','colors','opacities')}
        if not all(np.isfinite(a).all() for a in arrays.values()):raise ValueError('Non-finite SHARP output')
        temporary=output.with_suffix('.tmp')
        with temporary.open('wb') as f:np.savez(f,**arrays)
        temporary.replace(output)
        identity.update(index=frame['index'],image_size=[rgb.shape[1],rgb.shape[0]],
            count=len(arrays['mean_vectors']),seconds=time.monotonic()-started,
            peak_cuda_allocated_mib=torch.cuda.max_memory_allocated()/2**20,output_sha256=digest(output))
        temp_receipt=receipt.with_suffix('.json.tmp');temp_receipt.write_text(json.dumps(identity,indent=2));temp_receipt.replace(receipt)
        del gaussians,arrays
        print('SHARP complete '+str(frame['index']),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('request');a=p.parse_args();run(a.request)
