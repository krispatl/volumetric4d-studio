"""Audit actual XR telemetry, never substitute Unity Update FPS for headset timing.

The report deliberately cannot approve visual/stereo quality. A human must still
review both eyes, motion, edges, placement, near approaches and sleep/recovery.
"""
import argparse
import json
from datetime import datetime
from pathlib import Path


def audit(records, *, worn_confirmed=False):
    groups={}
    for row in records:
        groups.setdefault((row.get('capture'),row.get('build'),row.get('budget')),[]).append(row)
    results=[]
    for (capture,build,budget),rows in groups.items():
        rows.sort(key=lambda r:r.get('utc',''))
        reasons=[];contiguous=longest=0.;last=None;max_cpu=max_gpu=max_compositor=0.
        for row in rows:
            stamp=datetime.fromisoformat(row['utc'].replace('Z','+00:00')) if row.get('utc') else None
            interval=row.get('interval_s',0);ready=row.get('ready_s',0)
            cpu=row.get('cpu_p99_ms');gpu=row.get('xr_app_gpu_p99_ms');comp=row.get('xr_compositor_gpu_p99_ms')
            hz=row.get('refresh_hz');drops=row.get('xr_dropped_reports')
            if not all(isinstance(v,(int,float)) and v>0 for v in (cpu,gpu,comp,hz)):
                reasons.append('Missing actual CPU / XR app GPU / compositor GPU / refresh measurements')
            else:
                max_cpu=max(max_cpu,cpu);max_gpu=max(max_gpu,gpu);max_compositor=max(max_compositor,comp)
                if hz<71.5:reasons.append('Observed refresh below 72 Hz target')
                if cpu>1000/72 or gpu>1000/72:reasons.append('CPU or app GPU p99 exceeds 72 Hz frame budget')
            if not drops or any(not isinstance(v,int) or v<0 for v in drops):
                reasons.append('Missing XR dropped-frame reports')
            elif any(drops):
                reasons.append('Nonzero dropped-frame reports require provider-counter interpretation and review')
            if row.get('cpu_schedule_gaps',0):reasons.append('CPU scheduling gaps observed; investigate separately from compositor drops')
            coverage=interval>0 and ready>=interval*.98 and row.get('six_dof') is True
            presence=row.get('presence_s')
            if presence is not None and presence<interval*.98:coverage=False
            if last is not None and (stamp is None or (stamp-last).total_seconds()>interval+2):contiguous=0
            contiguous=contiguous+ready if coverage else 0
            longest=max(longest,contiguous);last=stamp
        if longest<600:reasons.append('No continuous ten-minute tracked run at this capture/build/budget')
        if not worn_confirmed:reasons.append('Operator has not confirmed a genuinely worn-headset run')
        if not capture or not build:reasons.append('Capture/build identity missing')
        results.append(dict(capture=capture,build=build,active_budget=budget,
            longest_ready_seconds=longest,max_bucket_cpu_p99_ms=max_cpu or None,
            max_bucket_xr_app_gpu_p99_ms=max_gpu or None,max_bucket_compositor_gpu_p99_ms=max_compositor or None,
            timing_gate_passed=not reasons,reasons=sorted(set(reasons)),visual_stereo_gate='manual review required'))
    return dict(profiles=results,release_approved=False,
                scope='Timing evidence only. Missing measurements are unavailable, not zero; Update FPS is not used.')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('telemetry',type=Path)
    parser.add_argument('--worn-confirmed',action='store_true');parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():raise ValueError('Choose a new evidence path')
    rows=[json.loads(line) for line in args.telemetry.read_text().splitlines() if line.strip()]
    report=audit(rows,worn_confirmed=args.worn_confirmed)
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
