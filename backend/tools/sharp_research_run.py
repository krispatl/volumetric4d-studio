"""Sequential matched research jobs. No automatic promotion, deployment or download."""
from datetime import datetime,timezone
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
WORK=Path('D:/Volumetric4D/experiments/sharp-aimi-20261022')


def save(name,value):
    target=WORK/name;temporary=target.with_suffix('.tmp')
    temporary.write_text(json.dumps(value,indent=2));temporary.replace(target)


def main():
    # This controller deliberately never imports torch: SHARP and training must
    # not compete with a second controller CUDA context or model allocation.
    status=dict(started=datetime.now(timezone.utc).isoformat(),state='running',
        budgets=400000,iterations=16000,source='06c2188bc5cd',source_range=[2,4],
        recommended_mode='ordinary Fidelity',promotion='manual quality gates required',completed=[])
    save('research-status.json',status)
    try:
        for provider in ('body','sharp'):
            for stage in ('train','evaluate'):
                status.update(provider=provider,stage=stage);save('research-status.json',status)
                output=WORK/f'{provider}-16000'
                if stage=='train':
                    command=[sys.executable,str(ROOT/'tools/sharp_comparison.py'),'--provider',provider]
                else:
                    metrics=output/'evaluation/metrics.json'
                    if metrics.is_file():continue
                    # A new folder on retry preserves partial evaluation crops.
                    evaluation=output/'evaluation'
                    if evaluation.exists():evaluation=output/('evaluation-'+datetime.now().strftime('%Y%m%d-%H%M%S'))
                    command=[sys.executable,str(ROOT/'tools/evaluate_r5.py'),'--export',str(output/'export'),
                        '--selected',str(ROOT/'sessions/06c2188bc5cd/selected'),'--output',str(evaluation)]
                    status[provider+'_metrics']=str(evaluation/'metrics.json')
                with (WORK/f'{provider}-{stage}.log').open('a') as log:
                    result=subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
                if result.returncode:raise RuntimeError(f'{provider} {stage} failed ({result.returncode}); checkpoints and log retained')
                status['completed'].append(provider+' '+stage);save('research-status.json',status)
        metrics={p:json.loads(Path(status.get(p+'_metrics',WORK/f'{p}-16000/evaluation/metrics.json')).read_text()) for p in ('body','sharp')}
        save('comparison.json',dict(scope='Matched source-view diagnostics, not novel-view validation',
            source_range=[2,4],budget=400000,iterations=16000,
            results={p:{k:m[k] for k in ('all_frames','held_index_group','regional','master_sha256','post_all_frame_fit')} for p,m in metrics.items()},
            promotion='Not promoted. Manual matched face, hand, cuff, skirt and foot inspection still required.',
            mobile_image_gate='not run',worn_headset_gate='not run'))
        status.update(state='awaiting_manual_quality_review',finished=datetime.now(timezone.utc).isoformat())
    except Exception as exc:
        status.update(state='failed',error=str(exc));raise
    finally:save('research-status.json',status)


if __name__=='__main__':main()
