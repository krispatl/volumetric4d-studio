"""Isolated v1.3.2 Lab checks; existing captures and v1.3.1 APK stay intact."""
import json,shutil,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools import run_buffer_fix as flow

flow.FIX=Path('D:/Volumetric4D/experiments/r5-72hz-20261018')
flow.EXPORT=flow.BACKEND_ROOT.parent/'unity/AndroidExportPerformance'

def main():
    if len(sys.argv)==2 and sys.argv[1]=='Install':
        from tools import verify_dual_lab_apk as verify,install_dual_lab as install
        verify.WORK=flow.FIX;verify.ASSET_ROOT=flow.BASE;verify.main()
        install.WORK=flow.FIX;install.ASSET_ROOT=flow.BASE
        install.VERSION='1.3.2';install.VERSION_CODE=7
        install.ROLLBACK_APK=Path('D:/Volumetric4D/experiments/r5-gpu-buffer-fix-20261018/FidelityLab-R5-Dual.apk')
        install.main()
    else:
        if len(sys.argv)==2 and sys.argv[1]=='Package' and (flow.FIX/'FidelityLab-R5-Dual.apk').exists():
            raise RuntimeError('Existing performance APK is immutable; choose a new candidate workspace')
        flow.main()

if __name__=='__main__':main()
