"""Bounded verification/build steps under the shared GPU lock where required."""
import argparse
from contextlib import closing, nullcontext
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from datetime import datetime, timezone
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.jobs import FileLock
from app.paths import BACKEND_ROOT, SESSIONS_ROOT
from tools.unity_image_gate import score

WORK = Path('D:/Volumetric4D/experiments/r5-dual-lab-20261018')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['RenderCheck', 'SourceViewCheck', 'BuildAndroid'])
    parser.add_argument('--slot', choices=['primary', 'opposite'])
    parser.add_argument('--fresh', action='store_true')
    args = parser.parse_args()
    if args.mode == 'SourceViewCheck' and not args.slot:
        parser.error('SourceViewCheck requires --slot')
    project = BACKEND_ROOT.parent / 'unity/ValidationProject'
    name = args.mode + ('-' + args.slot if args.slot else '')
    (WORK/'status.json').write_text(json.dumps(dict(phase='running',step=name,utc=datetime.now(timezone.utc).isoformat(),installed=False),indent=2))
    command = [shutil.which('pwsh') or 'powershell', '-NoProfile', '-File',
               str(BACKEND_ROOT.parent / 'unity/Build-Pico.ps1'), '-Mode', args.mode,
               '-Candidate', '-DualCapture', '-TimeoutMinutes', '45']
    if args.slot:
        command += ['-ImageGate', str(WORK / ('source-gate-' + args.slot + ('-fresh' if args.fresh else '')))]
    if args.mode == 'BuildAndroid':
        for slot in ('primary', 'opposite'):
            receipt = json.loads((WORK / ('gate-' + slot + '.json')).read_text())
            manifest = json.loads((WORK / 'LabCaptures' / slot.capitalize() / 'manifest.json').read_text())
            if not receipt.get('alpha_aware_color_comparison') or receipt.get('model_sha256')!=manifest['model_sha256']:
                raise RuntimeError('Missing hash-matched MR color evidence: ' + slot)
            if not receipt['profiles'][str(manifest['active_budget'])]['passed_all_frames']:
                raise RuntimeError('Source view quality gate failed: ' + slot)
        if not (project / 'Builds/dual-render-check.txt').exists():
            raise RuntimeError('Two-piece GPU test has not passed')
        command += ['-ApkOutput', str(WORK / 'FidelityLab-R5-Dual.apk')]
    env = dict(os.environ, TEMP=str(WORK / 'Temp'), TMP=str(WORK / 'Temp'))
    lock = closing(FileLock(SESSIONS_ROOT / '.gpu.lock')) if args.mode != 'BuildAndroid' else nullcontext()
    with lock, (WORK / (name + '.stdout.log')).open('w') as log:
        result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=env,
                                timeout=2800, creationflags=subprocess.CREATE_NO_WINDOW)
    shutil.copy2(project / ('Builds/' + args.mode + '.log'), WORK / (name + '.log'))
    if result.returncode:
        (WORK/'status.json').write_text(json.dumps(dict(phase='step_failed',step=name,utc=datetime.now(timezone.utc).isoformat(),installed=False,returncode=result.returncode),indent=2))
        raise RuntimeError(f'{name} failed; see {WORK / (name + ".log")}')
    if args.mode == 'SourceViewCheck':
        gate = WORK / ('source-gate-' + args.slot + ('-fresh' if args.fresh else ''))
        renders = sorted(gate.glob('render-*'))[-1]
        score(gate, renders)
        shutil.copy2(renders / 'image-gate.json', WORK / ('gate-' + args.slot + '.json'))
        receipt=json.loads((renders/'image-gate.json').read_text())
        manifest=json.loads((WORK/'LabCaptures'/args.slot.capitalize()/'manifest.json').read_text())
        if not receipt['profiles'][str(manifest['active_budget'])]['passed_all_frames']:
            (WORK/'status.json').write_text(json.dumps(dict(phase='quality_gate_failed',step=name,installed=False),indent=2))
            raise RuntimeError(name+' did not pass both 1 dB gates')
    (WORK/'status.json').write_text(json.dumps(dict(phase='step_complete',step=name,utc=datetime.now(timezone.utc).isoformat(),installed=False),indent=2))
    print(name + ' completed', flush=True)


if __name__ == '__main__':
    main()
