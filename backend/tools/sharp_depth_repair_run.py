"""Isolated full-budget repair; retains original comparison and blocks deployment."""
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
from contextlib import closing
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app.jobs import FileLock

ROOT=Path(__file__).resolve().parents[1]
WORK=Path('D:/Volumetric4D/experiments/sharp-aimi-20261022')
CAMERA='--camera-repair' in sys.argv
REVISION='camera-v2' if CAMERA else 'depth-v1'

def main():
    with closing(FileLock(WORK/'depth-repair-controller.lock')):
        status=json.loads((WORK/'research-status.json').read_text())
        status.update(state='repair_running',repair_output=str(WORK/f'sharp-{REVISION}-16000'),
                      repair_revision=REVISION,repair_started=datetime.now(timezone.utc).isoformat())
        def save():
            temp=WORK/'research-status.repair.tmp'
            temp.write_text(json.dumps(status,indent=2));temp.replace(WORK/'research-status.json')
        save()
        try:
            for stage,args in (
                ('train',['tools/sharp_comparison.py','--provider','sharp','--camera-repair' if CAMERA else '--depth-repair']),
                ('evaluate',['tools/evaluate_r5.py','--export',str(WORK/f'sharp-{REVISION}-16000/export'),
                 '--selected',str(ROOT/'sessions/06c2188bc5cd/selected'),
                 '--output',str(WORK/f'sharp-{REVISION}-16000/evaluation')])):
                status['repair_stage']=stage;save()
                with (WORK/f'sharp-{REVISION}-{stage}.log').open('a') as log:
                    subprocess.run([sys.executable,*args],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
            status.update(state='repair_awaiting_visual_review')
        except Exception as exc:
            status.update(state='repair_failed',repair_error=str(exc));raise
        finally:save()

if __name__=='__main__':main()
