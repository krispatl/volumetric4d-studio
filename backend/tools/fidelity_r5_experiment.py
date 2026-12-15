"""Reproducible equal-budget pilot. No original sessions or mocap assets change."""
import argparse
from contextlib import closing
from dataclasses import replace
import json
from pathlib import Path
import sqlite3
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app.paths import DB_PATH, SESSIONS_ROOT
from app.jobs import FileLock


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--source',default='7dd24cb0006e')
    parser.add_argument('--output',type=Path,default=Path('D:/Volumetric4D/experiments/r5'))
    parser.add_argument('--phase',choices=['prepare','sam','smplx','compare'],required=True)
    parser.add_argument('--steps',type=int,default=2000)
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    with closing(FileLock(SESSIONS_ROOT/'.gpu.lock')):
        with sqlite3.connect(f'file:{DB_PATH.as_posix()}?mode=ro',uri=True) as conn:
            conn.row_factory=sqlite3.Row
            source=dict(conn.execute('SELECT * FROM sessions WHERE id=?',(args.source,)).fetchone())
        meta=json.loads(source['meta_json'])
        pilot=args.output/'pilot';pilot.mkdir(exist_ok=True)
        from app.pipeline.fidelity_preprocess import run_selected,unpack
        def progress(p,m):print(f'{p:.3f} {m}',flush=True)
        if args.phase=='prepare':
            # Difficult late motion, inside the approved 5–17 second source trim.
            run_selected(Path(source['video_path']),pilot,12.,2.,meta['subject_point'],True,progress)
            return
        if args.phase=='compare':
            reports={provider:json.loads((args.output/provider/'training_report.json').read_text()) for provider in ('sam','smplx')}
            a,b=[reports[p]['final_validation'] for p in ('sam','smplx')]
            accepted=a['alpha_iou']>=b['alpha_iou'] and a['alpha_spill_per_foreground_pixel']<=b['alpha_spill_per_foreground_pixel'] and a['masked_psnr_db']>=b['masked_psnr_db']-.2
            motion={p:json.loads((args.output/f'audit-{p}/metrics.json').read_text())['all_frames'] for p in ('sam','smplx')}
            temporal_pass=motion['sam']['flow_residual_mae']<=motion['smplx']['flow_residual_mae']
            receipt=dict(selected_provider='sam3d_body' if accepted and temporal_pass else 'smplx',sam_passed_image_gate=accepted,
                sam_passed_temporal_gate=temporal_pass,full_frame_metrics=motion,
                scope='Equal 400K budget, same 60 source frames; checkpoint-selection diagnostics, not novel-view ground truth',
                reports=reports,manual_temporal_review_required=True,production_promoted=False)
            (args.output/'provider_comparison.json').write_text(json.dumps(receipt,indent=2))
            print(json.dumps({k:v for k,v in receipt.items() if k!='reports'},indent=2));return
        pre=unpack(pilot/'selected',json.loads((pilot/'selected/observations.json').read_text()))
        from app.workers.spacetime_train import train_native_4d,fidelity_candidate_config
        provider='sam3d_body' if args.phase=='sam' else 'smplx'
        config=fidelity_candidate_config(400000,provider,str(args.output/'geometry'),args.steps)
        # Isolate the geometry-provider experiment from production ROI sampling.
        config=replace(config,refine_start=200,refine_every=200,detail_focus=False,detail_gradient_weight=0.)
        report=train_native_4d(pre['frame_paths'],pre['masks'],pre['poses'],args.output/args.phase,pre['fps'],config,progress)
        print(json.dumps(dict(provider=provider,points=report['point_count'],validation=report['final_validation']),indent=2))


if __name__=='__main__':main()
