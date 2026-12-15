"""Preserve exact installed pair, add art composite; never modify Preview."""
from contextlib import closing
from datetime import datetime, timezone
import io,json,os,re,shutil,subprocess,sys
from pathlib import Path
from zipfile import ZipFile
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools import deploy_single_capture as b
from tools.deploy_aimi_r5 import verify_payloads
from app.unity_export import unity_bundle

WORK=Path('D:/Volumetric4D/experiments/art-trio-pico-20261024')
SERIAL=os.environ.get('PICO_SERIAL') or 'CONFIGURE_PICO_SERIAL'

def main():
    WORK.mkdir(parents=True,exist_ok=True)
    with closing(b.FileLock(WORK/'delivery.lock')):
        if (WORK/'delivery.json').exists():
            stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
            shutil.copy2(WORK/'delivery.json',WORK/f'delivery-before-{stamp}.json')
        receipt=dict(installed=False,stage='backup',serial=SERIAL)
        def save():b.save(WORK/'delivery.json',receipt)
        save()
        try:
            preview=b.installed_hash(SERIAL,b.PREVIEW);old=b.installed_hash(SERIAL,b.PACKAGE)
            receipt.update(preview_sha256=preview,previous_lab_sha256=old,protected=b.protected());save()
            rollback=WORK/'previous-lab.apk'
            if not rollback.exists():b.adb(SERIAL,'pull',b.package_path(SERIAL,b.PACKAGE),str(rollback))
            if b.digest(rollback)!=old:raise ValueError('Rollback does not match installed Lab')
            pair=[b.PROJECT/'Assets/LabCaptures'/p/'model.bytes' for p in ('Primary','Opposite')]
            verify_payloads(rollback,[p.read_bytes() for p in pair])
            receipt['original_pair_exact']=True;save()
            project=b.PROJECT
            for name in ('Assets/Generated','ProjectSettings'):
                backup=WORK/'original-build-inputs'/name
                if not backup.exists():shutil.copytree(project/name,backup)
            source=b.session_dir('a3c064306183')/'export/scene.4dgs'
            payload=unity_bundle(source,'pico-active-128k',capture=dict(id='a3c064306183',name='Three angles · ART (uncalibrated)',duration_seconds=2))
            folder=project/'Assets/SingleCaptures/a3c064306183';folder.mkdir(parents=True,exist_ok=True)
            with ZipFile(io.BytesIO(payload)) as z:
                for name in ('model.bytes','manifest.json','identity.json'):(folder/name).write_bytes(z.read('Capture/'+name))
            if b.digest(source)!=b.digest(folder/'model.bytes'):raise ValueError('Art model was changed')
            manifest=json.loads((folder/'manifest.json').read_text())
            manifest.update(active_budget=262144,profile='art-experimental-active-256k',headset_tested=False)
            b.save(folder/'manifest.json',manifest)
            env=dict(os.environ,V4D_ART_CAPTURE_FOLDER='Assets/SingleCaptures/a3c064306183')
            apk=WORK/'FidelityLab-three-pieces.apk'
            android_project=WORK/'AndroidExport'
            for mode,extra in [('RenderCheck',['-CaptureFolder','Assets/SingleCaptures/a3c064306183']),('RenderCheck',['-DualCapture']),('BuildAndroid',['-DualCapture','-AndroidExport',str(android_project)])]:
                receipt['stage']=mode;save()
                cmd=['powershell','-NoProfile','-File',str(b.REPO/'unity/Build-Pico.ps1'),'-Mode',mode,'-Candidate','-ProjectPath',str(project),*extra]
                # Android export on the external drive can exceed the generic
                # 45-minute limit while still copying generated IL2CPP sources.
                # Retain the incremental export and all validation gates.
                if mode=='BuildAndroid':cmd+=['-TimeoutMinutes','180']
                with closing(b.FileLock(b.SESSIONS_ROOT/'.gpu.lock')),(WORK/(mode+('-art' if '-CaptureFolder' in extra else '')+'.log')).open('w') as log:
                    subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
            receipt['stage']='AndroidPackaging';save()
            temp=WORK/'Temp';temp.mkdir(exist_ok=True)
            package_env=dict(env,GRADLE_USER_HOME=str(project/'.gradle-cache'),TEMP=str(temp),TMP=str(temp),
                V4D_ANDROID_OUTPUT_ROOT=(WORK/'android-output').as_posix())
            command=[b.ANDROID/'OpenJDK/bin/java.exe','-classpath',b.ANDROID/'Tools/gradle/lib/gradle-launcher-8.13.jar',
                'org.gradle.launcher.GradleMain','--no-daemon','--offline','--max-workers=2',
                '--project-cache-dir',str(WORK/'gradle-project-cache'),'--init-script',str(b.REPO/'unity/dual-lab-packaging.init.gradle'),
                '-Dorg.gradle.jvmargs=-Xmx2048m',':launcher:assembleRelease']
            with (WORK/'AndroidPackaging.log').open('w') as log:
                subprocess.run([str(x) for x in command],cwd=android_project,env=package_env,stdout=log,stderr=subprocess.STDOUT,check=True)
            shutil.copy2(WORK/'android-output/launcher/outputs/apk/release/launcher-release.apk',apk)
            models=[p.read_bytes() for p in pair]+[source.read_bytes()];counts=[0]*3;total=0
            with ZipFile(apk) as z:
                groups={}
                for name in z.namelist():
                    m=re.fullmatch(r'(assets/bin/Data/[^/]+\.assets)(?:\.split(\d+))?',name)
                    if m:groups.setdefault(m[1],[]).append((int(m[2] or 0),name))
                for group in groups.values():
                    blob=b''.join(z.read(n) for _,n in sorted(group));total+=blob.count(b'V4DGS001\x01\x00\x00\x00')
                    for i,model in enumerate(models):counts[i]+=blob.count(model)
            if counts!=[1,1,1] or total!=3:raise ValueError(f'Incorrect payloads: {counts}, total {total}')
            info=b.command([b.ANDROID/'SDK/build-tools/36.0.0/aapt.exe','dump','badging',apk])
            if "package: name='art.krisp.volumetric4d.candidate' versionCode='11' versionName='1.5.0'" not in info:raise ValueError('Wrong app identity')
            if b.installed_hash(SERIAL,b.PACKAGE)!=old or b.installed_hash(SERIAL,b.PREVIEW)!=preview:raise ValueError('Installed apps changed during build')
            if b.protected()!=receipt['protected']:raise ValueError('Protected source changed')
            receipt.update(stage='install',exact_three_payloads=True,apk_sha256=b.digest(apk));save()
            output=b.adb(SERIAL,'install','-r',str(apk),timeout=300);(WORK/'install.log').write_text(output)
            if 'Success' not in output or b.installed_hash(SERIAL,b.PACKAGE)!=b.digest(apk):raise ValueError('Installation not verified')
            if b.installed_hash(SERIAL,b.PREVIEW)!=preview:raise ValueError('Preview changed')
            launch=b.adb(SERIAL,'shell','am','start','-W','-n',b.PACKAGE+'/com.unity3d.player.UnityPlayerActivity')
            (WORK/'launch.log').write_text(launch)
            receipt.update(installed=True,stage='installed_launch_requested',worn_test=False,validated_72hz=False);save()
        except Exception as exc:receipt.update(stage='failed',error=str(exc));save();raise

if __name__=='__main__':main()
