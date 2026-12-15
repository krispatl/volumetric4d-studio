"""Install only the verified dual-capture Lab APK; preserve Preview and rollback."""
import hashlib,json,os,re,subprocess,sys
from datetime import datetime,timezone
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools.prepare_dual_lab import WORK

SDK=Path('C:/Program Files/Unity/Hub/Editor/6000.3.9f1/Editor/Data/PlaybackEngines/AndroidPlayer/SDK')
ADB=SDK/'platform-tools/adb.exe';SERIAL=os.environ.get('PICO_SERIAL') or 'CONFIGURE_PICO_SERIAL'
PACKAGE='art.krisp.volumetric4d.candidate'
PREVIEW='art.krisp.volumetric4d.preview'
PREVIEW_SHA='2e9940eae081b10f61b6ee6e7f558f4808a53cb7d18ff7839f0733f704da052e'
VERSION='1.3.0';VERSION_CODE=5;ASSET_ROOT=WORK
ROLLBACK_APK=Path('D:/Volumetric4D/builds/FidelityLab-r5-source-color-R2-reference.apk')

def command(args,timeout=180):
    return subprocess.check_output([str(x) for x in args],stderr=subprocess.STDOUT,timeout=timeout,
        creationflags=subprocess.CREATE_NO_WINDOW).decode('utf-8',errors='replace')

def adb(*args,timeout=180):return command([ADB,'-s',SERIAL,*args],timeout)

def installed_sha(package):
    value=adb('shell','pm','path',package).strip()
    if not re.fullmatch(r'package:/data/app/[^\r\n]+/base.apk',value):raise ValueError('Unexpected APK path')
    return adb('shell','sha256sum',value[len('package:'):]).split()[0]

def main():
    apk=WORK/'FidelityLab-R5-Dual.apk'
    info=command([SDK/'build-tools/36.0.0/aapt.exe','dump','badging',apk])
    if f"package: name='{PACKAGE}' versionCode='{VERSION_CODE}' versionName='{VERSION}'" not in info:
        raise ValueError('Wrong package/version; Preview must never be installed by this tool')
    captures=json.loads((WORK/'captures.json').read_text())
    for piece in captures['captures']:
        gate=json.loads((WORK/('gate-'+piece['slot'].lower()+'.json')).read_text())
        model=ASSET_ROOT/'LabCaptures'/piece['slot']/'model.bytes'
        if hashlib.sha256(model.read_bytes()).hexdigest()!=piece['sha256'] or gate['model_sha256']!=piece['sha256']:
            raise ValueError('Capture/test identity mismatch')
        if not gate['alpha_aware_color_comparison'] or not gate['profiles'][str(piece['active_budget'])]['passed_all_frames']:
            raise ValueError('Quality gates failed')
    if installed_sha(PREVIEW)!=PREVIEW_SHA:raise ValueError('Original Preview changed since the preservation check')
    receipt=dict(utc=datetime.now(timezone.utc).isoformat(),package=PACKAGE,version=VERSION,version_code=VERSION_CODE,
        apk=str(apk),apk_sha256=hashlib.sha256(apk.read_bytes()).hexdigest(),captures=captures['captures'],
        installed=False,headset_worn_test_passed=False,production_promoted=False,
        original_preview_sha256=PREVIEW_SHA,rollback_apk=str(ROLLBACK_APK))
    (WORK/'delivery.json').write_text(json.dumps(receipt,indent=2))
    install=adb('install','-r',str(apk),timeout=300)
    (WORK/'install.log').write_text(install)
    if 'Success' not in install:raise RuntimeError('Installation did not report success')
    package=adb('shell','dumpsys','package',PACKAGE)
    (WORK/'installed-package.txt').write_text(package)
    if f'versionName={VERSION}' not in package or f'versionCode={VERSION_CODE} ' not in package:
        raise RuntimeError('Installed version does not match build')
    if installed_sha(PACKAGE)!=receipt['apk_sha256']:raise RuntimeError('Installed APK hash mismatch')
    if installed_sha(PREVIEW)!=PREVIEW_SHA:raise RuntimeError('Preview preservation check failed')
    receipt.update(installed=True,original_preview_untouched=True)
    (WORK/'delivery.json').write_text(json.dumps(receipt,indent=2))
    (WORK/'status.json').write_text(json.dumps(dict(phase='installed_ready_for_smoke_test',package=PACKAGE,version=VERSION,installed=True,headset_validated=False),indent=2))
    print(json.dumps(receipt,indent=2),flush=True)

if __name__=='__main__':main()
