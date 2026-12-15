"""Bounded, resumable checks and deployment for the measured Pico buffer-limit fix."""
import argparse,json,os,shutil,subprocess,sys
from pathlib import Path
from contextlib import closing,nullcontext
from datetime import datetime,timezone
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app.paths import BACKEND_ROOT,SESSIONS_ROOT
from app.jobs import FileLock
from tools.unity_image_gate import score

BASE=Path('D:/Volumetric4D/experiments/r5-dual-lab-20261018')
FIX=Path('D:/Volumetric4D/experiments/r5-gpu-buffer-fix-20261018')
PROJECT=BACKEND_ROOT.parent/'unity/ValidationProject'
EXPORT=BACKEND_ROOT.parent/'unity/AndroidExportBufferFix'
ANDROID=Path('C:/Program Files/Unity/Hub/Editor/6000.3.9f1/Editor/Data/PlaybackEngines/AndroidPlayer')

def main():
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['RenderCheck','primary','opposite','Export','Package','Install','Smoke'])
    mode=parser.parse_args().mode
    FIX.mkdir(exist_ok=True);shutil.copy2(BASE/'captures.json',FIX/'captures.json')
    (FIX/'Temp').mkdir(exist_ok=True)
    def state(phase,**extra):
        (FIX/'status.json').write_text(json.dumps(dict(phase=phase,step=mode,utc=datetime.now(timezone.utc).isoformat(),**extra),indent=2))
    state('running')
    try:
        if mode=='Install':
            from tools import verify_dual_lab_apk as verify,install_dual_lab as install
            verify.WORK=FIX;verify.ASSET_ROOT=BASE;verify.main()
            install.WORK=FIX;install.ASSET_ROOT=BASE;install.VERSION='1.3.1';install.VERSION_CODE=6
            install.ROLLBACK_APK=BASE/'FidelityLab-R5-Dual.apk';install.main();return
        if mode=='Smoke':
            from tools import smoke_dual_lab as smoke
            smoke.WORK=FIX;smoke.main();return
        env=dict(os.environ,TEMP=str(FIX/'Temp'),TMP=str(FIX/'Temp'),GRADLE_USER_HOME=str(PROJECT/'.gradle-cache'))
        if mode=='Package':
            # Exported native-code trees are not under Unity's compressed cache.
            # Compress generated files before IL2CPP creates its large symbols.
            if not (os.stat(EXPORT).st_file_attributes & 0x800):
                with (FIX/'package-compression.log').open('w') as compact_log:
                    subprocess.run(['compact.exe','/C','/S:'+str(EXPORT),'/I','/Q'],
                        stdout=compact_log,stderr=subprocess.STDOUT,timeout=600,check=True,
                        creationflags=subprocess.CREATE_NO_WINDOW)
            if shutil.disk_usage(PROJECT).free<1024**3:raise RuntimeError('Need 1 GiB free before packaging')
            command=[str(ANDROID/'OpenJDK/bin/java.exe'),'-classpath',str(ANDROID/'Tools/gradle/lib/gradle-launcher-8.13.jar'),
                     'org.gradle.launcher.GradleMain','--no-daemon','--offline','--max-workers=2',
                     '-Dorg.gradle.jvmargs=-Xmx2048m -Djava.io.tmpdir='+(FIX/'Temp').as_posix(),':launcher:assembleRelease']
            cwd=EXPORT;unity_mode=None
        else:
            unity_mode='BuildAndroid' if mode=='Export' else 'SourceViewCheck' if mode in ('primary','opposite') else mode
            command=[shutil.which('pwsh') or 'powershell','-NoProfile','-File',str(BACKEND_ROOT.parent/'unity/Build-Pico.ps1'),
                     '-Mode',unity_mode,'-Candidate','-DualCapture','-TimeoutMinutes','40']
            if mode=='Export':command+=['-AndroidExport',str(EXPORT)]
            if mode in ('primary','opposite'):command+=['-ImageGate',str(BASE/('source-gate-'+mode+'-fresh'))]
            cwd=BACKEND_ROOT
        lock=closing(FileLock(SESSIONS_ROOT/'.gpu.lock')) if mode in ('RenderCheck','primary','opposite') else nullcontext()
        with lock,(FIX/(mode+'.stdout.log')).open('w') as log:
            result=subprocess.run(command,cwd=cwd,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=2500,creationflags=subprocess.CREATE_NO_WINDOW)
        if unity_mode:shutil.copy2(PROJECT/('Builds/'+unity_mode+'.log'),FIX/(mode+'.log'))
        if result.returncode:raise RuntimeError(mode+' failed; logs retained in '+str(FIX))
        if mode in ('primary','opposite'):
            gate=BASE/('source-gate-'+mode+'-fresh');renders=sorted(gate.glob('render-*'))[-1]
            score(gate,renders);receipt=json.loads((renders/'image-gate.json').read_text())
            manifest=json.loads((BASE/'LabCaptures'/mode.capitalize()/'manifest.json').read_text())
            if receipt['model_sha256']!=manifest['model_sha256'] or not receipt['profiles'][str(manifest['active_budget'])]['passed_all_frames']:
                raise RuntimeError('Quality/identity gate failed')
            shutil.copy2(renders/'image-gate.json',FIX/('gate-'+mode+'.json'))
        if mode=='Package':
            apk=FIX/'FidelityLab-R5-Dual.apk'
            if apk.exists():raise RuntimeError('Preserve existing candidate APK before rebuilding')
            shutil.copy2(EXPORT/'launcher/build/outputs/apk/release/launcher-release.apk',apk)
        state('step_complete');print(mode+' passed',flush=True)
    except Exception as exc:
        state('failed',error=str(exc));raise

if __name__=='__main__':main()
