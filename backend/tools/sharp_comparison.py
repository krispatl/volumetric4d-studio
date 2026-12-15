"""Matched two-second aimi research comparison. Never installs or promotes assets."""
import argparse
from contextlib import closing
from dataclasses import replace
import json
import os
import shutil
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app.paths import SESSIONS_ROOT
from app.jobs import FileLock
from app.pipeline.fidelity_preprocess import unpack
from app.workers.spacetime_train import fidelity_candidate_config,train_native_4d

WORK=Path('D:/Volumetric4D/experiments/sharp-aimi-20261022')

def main():
    p=argparse.ArgumentParser();p.add_argument('--provider',choices=['body','sharp'],required=True)
    p.add_argument('--iterations',type=int,default=16000)
    p.add_argument('--depth-repair',action='store_true')
    p.add_argument('--camera-repair',action='store_true');a=p.parse_args()
    if a.camera_repair:a.depth_repair=True
    if a.depth_repair and a.provider!='sharp':raise ValueError('Depth repair is SHARP-only')
    source=SESSIONS_ROOT/'06c2188bc5cd';pre=unpack(source/'selected',json.loads((source/'selected/observations.json').read_text()))
    count=round(pre['fps']*2);paths=pre['frame_paths'][:count];masks=[pre['masks'][i] for i in range(count)];poses=pre['poses'][:count]
    revision='-camera-v2' if a.camera_repair else ('-depth-v1' if a.depth_repair else '')
    output=WORK/(a.provider+revision+'-'+str(a.iterations))/'export';output.mkdir(parents=True,exist_ok=True)
    cfg=fidelity_candidate_config(400000,iterations=a.iterations,initialization_provider=a.provider,
        sharp_cache=str(WORK/('sequence-camera-v2' if a.camera_repair else ('sequence-depth-v1' if a.depth_repair else 'sequence-v2'))),source_video=str(source/'raw.mp4'),source_start=2.)
    if a.provider=='sharp':
        gate=json.loads((WORK/'conversion-check.json').read_text())
        if not gate['passed']:raise RuntimeError('SHARP conversion gate has not passed')
        cache=Path(cfg.sharp_cache);cache.mkdir(parents=True,exist_ok=True)
        if a.depth_repair:
            (cache/'enable-subject-depth-v1.json').write_text(json.dumps(dict(revision='outer-fence-v1')))
        if a.camera_repair:
            (cache/'camera-prior.json').write_text(json.dumps(dict(focal_px=1280.,calibrated=False,
                reason='Explicit max-image-dimension prior; orthographic body fits cannot identify focal length')))
        # Reuse only individually checksummed geometry, never an old sequence
        # identity. The inference worker revalidates each frame before use.
        for pattern in ('geometry-*.npz','geometry-*.json','original-*.png'):
            for old in (WORK/('sequence-v2' if a.depth_repair else 'sequence')).glob(pattern):
                if a.camera_repair and pattern!='original-*.png':continue
                target=cache/old.name
                if not target.exists():shutil.copy2(old,target)
    # Short runs are integration smoke tests, never quality comparisons.
    if a.iterations<16000:cfg=replace(cfg,checkpoint_every=max(1,a.iterations),refine_start=min(400,max(1,a.iterations//2)))
    def progress(pct,message):print(f'{pct:.4f} {message}',flush=True)
    with closing(FileLock(SESSIONS_ROOT/'.gpu.lock')):
        result=train_native_4d(paths,masks,poses,output,pre['fps'],cfg,progress)
    print(json.dumps(dict(provider=a.provider,iterations=a.iterations,output=str(output),
        final_validation=result['final_validation'],quality_comparison=a.iterations==16000)),flush=True)

if __name__=='__main__':main()
