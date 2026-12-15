"""Isolated coarse-visibility candidate. Never replace Preview or previous APKs."""
import os,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools import run_buffer_fix as flow
flow.FIX=Path('D:/Volumetric4D/experiments/r5-visibility-20261019')
flow.EXPORT=flow.BACKEND_ROOT.parent/'unity/AndroidExportVisibility'
os.environ['V4D_COARSE_VISIBILITY']='1'

if __name__=='__main__':
    if len(sys.argv)==2 and sys.argv[1]=='Install':
        from tools import verify_dual_lab_apk as verify,install_dual_lab as install
        verify.WORK=flow.FIX;verify.ASSET_ROOT=flow.BASE;verify.main()
        install.WORK=flow.FIX;install.ASSET_ROOT=flow.BASE
        install.VERSION='1.3.3';install.VERSION_CODE=8
        install.ROLLBACK_APK=Path('D:/Volumetric4D/experiments/r5-72hz-20261018/FidelityLab-R5-Dual.apk')
        install.main()
    else:
        if len(sys.argv)==2 and sys.argv[1]=='Package' and (flow.FIX/'FidelityLab-R5-Dual.apk').exists():
            raise RuntimeError('Existing APK is immutable; choose a fresh candidate workspace')
        flow.main()
