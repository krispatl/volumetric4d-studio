"""One original-RGB, full-resolution feasibility probe under the shared GPU lock."""
from contextlib import closing
import json
import os
from pathlib import Path
import subprocess
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app.jobs import FileLock
from app.paths import BACKEND_ROOT,SESSIONS_ROOT

def main():
    work=Path('D:/Volumetric4D/experiments/sharp-aimi-20261022')
    work.mkdir(parents=True,exist_ok=True)
    import cv2
    from PIL import Image
    source=SESSIONS_ROOT/'06c2188bc5cd/raw.mp4'
    image=work/'original-0000.png'
    if not image.exists():
        cap=cv2.VideoCapture(str(source));cap.set(cv2.CAP_PROP_POS_MSEC,2000)
        ok,frame=cap.read();cap.release()
        if not ok:raise RuntimeError('Could not decode original video')
        Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)).save(image)
    with Image.open(image) as im:width,height=im.size
    # Explicit probe prior only, not the final sequence focal-length estimator.
    request=dict(sharp_root='C:/Users/kris/Desktop/Sharptd/ml-sharp',
        checkpoint='C:/Users/kris/.cache/torch/hub/checkpoints/sharp_2572gikvuh.pt',
        frames=[dict(index=0,image=str(image),output=str(work/'probe-0000.npz'),focal_px=float(max(width,height)))])
    path=work/'probe-request.json';path.write_text(json.dumps(request,indent=2))
    env=dict(os.environ,TEMP=str(work/'Temp'),TMP=str(work/'Temp'))
    (work/'Temp').mkdir(exist_ok=True)
    with closing(FileLock(SESSIONS_ROOT/'.gpu.lock')),(work/'probe.log').open('w') as log:
        result=subprocess.run(['C:/Users/kris/miniconda3/envs/sharp/python.exe',
            str(BACKEND_ROOT/'app/workers/sharp_inference.py'),str(path)],env=env,stdout=log,stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW,timeout=900)
    print('SHARP probe exit',result.returncode,flush=True)
    if result.returncode:raise RuntimeError('Full-resolution SHARP probe failed; see '+str(work/'probe.log'))

if __name__=='__main__':main()
