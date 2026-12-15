"""Explicit, resumable finishing experiment. Reads the source; never overwrites it."""
import argparse
import json
import sys
from pathlib import Path
from contextlib import closing
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from app.jobs import FileLock
from app.paths import SESSIONS_ROOT
from app.pipeline.fidelity_preprocess import unpack
from app.workers.fidelity_finish import refit,FinishConfig
from app.workers.spacetime_model import load_model,save_model


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--source-session',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--steps',type=int,default=4000)
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    if args.output.exists() and not args.resume:raise ValueError('Choose a fresh output or explicitly resume it')
    with closing(FileLock(SESSIONS_ROOT/'.gpu.lock')):
        source=args.source_session
        ckpt=torch.load(source/'export/fidelity_checkpoint.pt',map_location='cpu',weights_only=True)
        pre=unpack(source/'selected',json.loads((source/'selected/observations.json').read_text()))
        rows,fps,duration=load_model(source/'export/scene.4dgs')
        floor=float(np.quantile(ckpt['prepared']['samples'].numpy()[...,1],.01));rows[:,1]+=floor
        cameras=[(v.numpy(),k.numpy()) for v,k in ckpt['prepared']['cameras']]
        indices=sorted(ckpt['prepared']['train_ids']+ckpt['prepared']['held_ids'])
        def progress(p,m):print(f'{p:.3f} {m}',flush=True)
        result,report=refit(rows,pre['frame_paths'],pre['masks'],cameras,indices,fps,
                            args.output,FinishConfig(iterations=args.steps),progress)
        result[:,1]-=floor;save_model(args.output/'scene.4dgs',result,fps,duration)
        print(json.dumps({k:report['after'][k] for k in report['after'] if k!='frames'}),flush=True)


if __name__=='__main__':main()
