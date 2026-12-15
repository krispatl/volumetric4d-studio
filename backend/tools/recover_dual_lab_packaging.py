"""Finish the verified Unity-generated Android project on D: after disk exhaustion."""
import hashlib
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from datetime import datetime, timezone
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.paths import BACKEND_ROOT
from tools.prepare_dual_lab import WORK

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--cached',action='store_true',help='Resume only the already-generated packaging tasks on C: after Unity releases its temporary space')
    args=parser.parse_args()
    project=BACKEND_ROOT.parent/'unity/ValidationProject'
    generated=project/'Library/Bee/Android/Prj/IL2CPP/Gradle'
    android=Path('C:/Program Files/Unity/Hub/Editor/6000.3.9f1/Editor/Data/PlaybackEngines/AndroidPlayer')
    properties=(generated/'gradle.properties').read_text()
    if 'unity.applicationId=art.krisp.volumetric4d.candidate' not in properties or 'unity.versionCode=5' not in properties:
        raise RuntimeError('Not the verified dual Lab generated project')
    for slot in ('primary','opposite'):
        manifest=json.loads((WORK/'LabCaptures'/slot.capitalize()/'manifest.json').read_text())
        gate=json.loads((WORK/('gate-'+slot+'.json')).read_text())
        if not gate['alpha_aware_color_comparison'] or gate['model_sha256']!=manifest['model_sha256'] or not gate['profiles'][str(manifest['active_budget'])]['passed_all_frames']:
            raise RuntimeError('Source/physical MR gate failed: '+slot)
    if shutil.disk_usage(WORK).free < 8*1024**3:
        raise RuntimeError('D: needs 8 GiB available for packaging')
    output=WORK/'android-output'
    native=WORK/'android-native'
    for folder in (output,native,WORK/'Temp',WORK/'gradle-project-cache'):
        folder.mkdir(exist_ok=True)
    env=dict(os.environ,GRADLE_USER_HOME=str(project/'.gradle-cache'),
             V4D_ANDROID_OUTPUT_ROOT=output.as_posix(),TEMP=str(WORK/'Temp'),TMP=str(WORK/'Temp'))
    command=[str(android/'OpenJDK/bin/java.exe'),'-classpath',str(android/'Tools/gradle/lib/gradle-launcher-8.13.jar'),
             'org.gradle.launcher.GradleMain','--no-daemon','--offline','--max-workers=2',
             '--project-cache-dir',str(WORK/'gradle-project-cache'),
             '--init-script',str(BACKEND_ROOT.parent/'unity/dual-lab-packaging.init.gradle'),
             '-PunityProjectPath='+native.as_posix(),
             '-Dorg.gradle.jvmargs=-Xmx4096m -Djava.io.tmpdir='+(WORK/'Temp').as_posix(),
             ':launcher:assembleRelease']
    log_name='AndroidPackagingCached' if args.cached else 'AndroidPackagingOnD'
    if args.cached:
        if shutil.disk_usage(project).free < 1024**3:
            raise RuntimeError('Cached packaging requires at least 1 GiB free; do not start full Unity rebuild')
        command=[str(android/'OpenJDK/bin/java.exe'),'-classpath',str(android/'Tools/gradle/lib/gradle-launcher-8.13.jar'),
                 'org.gradle.launcher.GradleMain','--no-daemon','--offline','--max-workers=2',
                 '-Dorg.gradle.jvmargs=-Xmx2048m -Djava.io.tmpdir='+(WORK/'Temp').as_posix(),':launcher:assembleRelease']
    def status(phase,**extra):
        (WORK/'status.json').write_text(json.dumps(dict(phase=phase,step=log_name,utc=datetime.now(timezone.utc).isoformat(),installed=False,**extra),indent=2))
    status('running')
    with (WORK/(log_name+'.log')).open('w') as log:
        try:
            result=subprocess.run(command,cwd=generated,env=env,stdout=log,stderr=subprocess.STDOUT,
                                  timeout=1800,creationflags=subprocess.CREATE_NO_WINDOW)
        except Exception as exc:
            status('packaging_failed',error=str(exc));raise
    if result.returncode:
        status('packaging_failed',returncode=result.returncode)
        raise RuntimeError('Android packaging failed; see '+log_name+'.log')
    source=(generated/'launcher/build' if args.cached else output/'launcher')/'outputs/apk/release/launcher-release.apk'
    destination=WORK/'FidelityLab-R5-Dual.apk'
    if destination.exists():raise RuntimeError('Preserve existing APK before reusing this output name')
    shutil.copy2(source,destination)
    receipt=dict(apk=str(destination),sha256=hashlib.sha256(destination.read_bytes()).hexdigest(),
                 generated_project=str(generated),packaging_log=str(WORK/(log_name+'.log')),
                 unity_compile_completed=True,android_packaging_completed=True)
    (WORK/'packaging.json').write_text(json.dumps(receipt,indent=2))
    status('apk_built_ready_to_install',**receipt)
    print(json.dumps(receipt,indent=2),flush=True)

if __name__=='__main__':main()
