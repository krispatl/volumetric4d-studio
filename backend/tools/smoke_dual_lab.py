"""Launch only the installed Lab and collect a bounded, unworn startup smoke test."""
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from datetime import datetime, timezone
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools.install_dual_lab import WORK, PACKAGE, PREVIEW, PREVIEW_SHA, adb, installed_sha

def main():
    delivery=json.loads((WORK/'delivery.json').read_text())
    if not delivery['installed'] or installed_sha(PACKAGE)!=delivery['apk_sha256']:
        raise RuntimeError('The verified Lab APK is not installed')
    launch=adb('shell','am','start','-W','-n',PACKAGE+'/com.unity3d.player.UnityPlayerActivity',timeout=60)
    (WORK/'smoke-launch.txt').write_text(launch)
    log='';pid='';recorded_pid=''
    for _ in range(6):
        time.sleep(5)
        try:
            pid=adb('shell','pidof',PACKAGE).strip()
        except subprocess.CalledProcessError:
            pid=''
        if not re.fullmatch(r'\d+',pid):continue
        if pid!=recorded_pid:log='';recorded_pid=pid
        # Keep early startup evidence even when the device's shared log ring
        # rolls over while waiting for the ten-second playback heartbeat.
        snapshot=adb('logcat','-d','--pid='+pid,'-v','threadtime',timeout=30)
        log='\n'.join(dict.fromkeys([*log.splitlines(),*snapshot.splitlines()]))
        if re.search(r'V4D_PLAYBACK capture=ba5cce38b579 points=1200000',log) and re.search(r'V4D_PLAYBACK_OPPOSITE capture=f141f1fe3152 points=400000',log):
            break
    (WORK/'smoke-logcat.txt').write_text(log,encoding='utf-8')
    loaded=bool(re.search(r'V4D_PLAYBACK capture=ba5cce38b579 points=1200000',log) and re.search(r'V4D_PLAYBACK_OPPOSITE capture=f141f1fe3152 points=400000',log))
    fatal=[line for line in log.splitlines() if re.search(r'FATAL EXCEPTION|NullReferenceException|OutOfMemoryException|Fatal signal|Shader error|V4D.*error=\S',line)]
    partitions=[dict(points=int(points),largest_bytes=int(size),device_limit=int(limit))
                for points,size,limit in re.findall(r'V4D_GPU_PARTITIONS points=(\d+) largestBytes=(\d+) deviceLimit=(\d+)',log)]
    partitioned=all(any(p['points']==count and 0<p['largest_bytes']<=p['device_limit'] for p in partitions)
                    for count in (1200000,400000))
    if loaded and tuple(map(int,delivery['version'].split('.'))) >= (1,3,1) and not partitioned:
        fatal.append('Missing on-device confirmation of both bounded GPU allocations')
    preview_ok=installed_sha(PREVIEW)==PREVIEW_SHA
    receipt=dict(utc=datetime.now(timezone.utc).isoformat(),package=PACKAGE,pid=pid,
                 two_models_loaded=loaded,detected_runtime_errors=fatal,original_preview_untouched=preview_ok,
                 gpu_partitions=partitions,both_gpu_allocations_within_device_limit=partitioned,
                 six_dof_reported='sixDof=True' in log,passthrough_requested='passthroughRequested=True' in log,
                 worn_test_passed=False,stereo_comfort_validated=False,performance_72hz_validated=False)
    (WORK/'smoke.json').write_text(json.dumps(receipt,indent=2))
    delivery['startup_smoke']=receipt
    (WORK/'delivery.json').write_text(json.dumps(delivery,indent=2))
    phase=('installed_runtime_error' if fatal or not preview_ok else 'ready_for_worn_review' if loaded
           else 'installed_gpu_limit_verified_waiting_for_worn_review' if partitioned
           else 'installed_waiting_for_awake_headset')
    (WORK/'status.json').write_text(json.dumps(dict(phase=phase,installed=True,version=delivery['version'],headset_validated=False),indent=2))
    print(json.dumps(receipt,indent=2),flush=True)
    if fatal or not preview_ok:raise RuntimeError('On-device smoke check needs attention')

if __name__=='__main__':main()
