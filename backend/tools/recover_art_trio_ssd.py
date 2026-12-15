"""Resume the tested three-piece export on SSD; retain all delivery gates."""
from contextlib import closing
from datetime import datetime, timezone
import json, os, re, shutil, subprocess
from pathlib import Path
from zipfile import ZipFile
from tools import deploy_art_trio as d

b=d.b
WORK=d.WORK
FAST=Path('C:/Users/kris/Documents/Codex/art-trio-android-ssd')

def main():
    with closing(b.FileLock(WORK/'delivery.lock')):
        receipt=json.loads((WORK/'delivery.json').read_text())
        def save(): b.save(WORK/'delivery.json',receipt)
        try:
            if receipt.get('installed'): raise ValueError('Already installed; verify instead')
            for log in ('RenderCheck-art.log','RenderCheck.log','BuildAndroid.log'):
                if 'succeeded' not in (WORK/log).read_text():
                    raise ValueError(f'Validation/export did not succeed: {log}')
            old=receipt['previous_lab_sha256']; preview=receipt['preview_sha256']
            if b.digest(WORK/'previous-lab.apk')!=old: raise ValueError('Rollback changed')
            if b.protected()!=receipt['protected']: raise ValueError('Protected files changed')
            pair=[b.PROJECT/'Assets/LabCaptures'/p/'model.bytes' for p in ('Primary','Opposite')]
            d.verify_payloads(WORK/'previous-lab.apk',[p.read_bytes() for p in pair])
            source=b.session_dir('a3c064306183')/'export/scene.4dgs'
            staged=b.PROJECT/'Assets/SingleCaptures/a3c064306183'
            if b.digest(source)!=b.digest(staged/'model.bytes'): raise ValueError('Art source changed')
            if json.loads((staged/'manifest.json').read_text())['active_budget']!=262144:
                raise ValueError('Art budget changed')
            receipt.update(stage='SSDExportCopy',recovery='ssd-packaging',ssd_project=str(FAST));save()
            FAST.mkdir(parents=True,exist_ok=True)
            # Copy only the completed export, not failed compiler intermediates.
            with (WORK/'SSD-copy.log').open('w') as log:
                result=subprocess.run(['robocopy',str(WORK/'AndroidExport'),str(FAST),'/E','/COPY:DAT','/DCOPY:T','/R:2','/W:2','/MT:4','/XD',str(WORK/'AndroidExport/unityLibrary/build'),str(WORK/'AndroidExport/launcher/build'),str(WORK/'AndroidExport/build'),'.gradle','.cxx','/NFL','/NDL'],stdout=log,stderr=subprocess.STDOUT)
            if result.returncode>=8: raise RuntimeError(f'Export copy failed: {result.returncode}')
            receipt['stage']='AndroidPackagingSSD';save()
            env=dict(os.environ,GRADLE_USER_HOME=str(b.PROJECT/'.gradle-cache'),TEMP=str(FAST/'Temp'),TMP=str(FAST/'Temp'))
            (FAST/'Temp').mkdir(exist_ok=True)
            command=[b.ANDROID/'OpenJDK/bin/java.exe','-classpath',b.ANDROID/'Tools/gradle/lib/gradle-launcher-8.13.jar',
                'org.gradle.launcher.GradleMain','--no-daemon','--offline','--max-workers=2',
                '-Dorg.gradle.jvmargs=-Xmx2048m',':launcher:assembleRelease']
            with (WORK/'AndroidPackagingSSD.log').open('w') as log:
                subprocess.run([str(x) for x in command],cwd=FAST,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
            apk=WORK/'FidelityLab-three-pieces.apk'
            shutil.copy2(FAST/'launcher/build/outputs/apk/release/launcher-release.apk',apk)
            receipt['stage']='VerifyThreePayloads';save()
            models=[p.read_bytes() for p in pair]+[source.read_bytes()]
            counts=[0]*3;total=0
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
            if b.protected()!=receipt['protected']:raise ValueError('Protected files changed')
            if b.installed_hash(d.SERIAL,b.PACKAGE)!=old or b.installed_hash(d.SERIAL,b.PREVIEW)!=preview:raise ValueError('Installed apps changed')
            receipt.update(stage='install',exact_three_payloads=True,apk_sha256=b.digest(apk));save()
            output=b.adb(d.SERIAL,'install','-r',str(apk),timeout=300);(WORK/'install.log').write_text(output)
            if 'Success' not in output or b.installed_hash(d.SERIAL,b.PACKAGE)!=b.digest(apk):raise ValueError('Installation not verified')
            if b.installed_hash(d.SERIAL,b.PREVIEW)!=preview:raise ValueError('Preview changed')
            launch=b.adb(d.SERIAL,'shell','am','start','-W','-n',b.PACKAGE+'/com.unity3d.player.UnityPlayerActivity')
            (WORK/'launch.log').write_text(launch)
            receipt.update(installed=True,stage='installed_launch_requested',worn_test=False,validated_72hz=False);save()
        except Exception as exc:
            receipt.update(stage='failed',error=str(exc));save();raise

if __name__=='__main__':main()
