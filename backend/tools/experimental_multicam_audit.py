"""Read-only media analysis for an uncalibrated take; never marks calibration passed."""
import json
from pathlib import Path
import subprocess
import sys
import cv2
import imageio_ffmpeg
import numpy as np
from scipy.signal import correlate,correlation_lags

ROOT=Path('D:/Volumetric4D/multicam/6430618a4983')
WORK=Path('D:/Volumetric4D/experiments/multicam-6430618a4983')
FILES=['0e9a29aa29d4.mp4','fd9ea7dfc18e.mp4','1921c6382bae.mov']

def audio(path):
    p=subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-v','error','-i',str(path),'-vn','-ac','1','-ar','8000','-f','f32le','pipe:1'],capture_output=True,check=True)
    a=np.frombuffer(p.stdout,np.float32).copy()
    if len(a)<8000 or not np.isfinite(a).all():raise ValueError('No usable audio')
    return a

def lag(reference,other):
    # Waveform correlation rather than matching similar recurring music beats.
    a=reference-reference.mean();b=other-other.mean()
    c=correlate(b,a,method='fft');lags=correlation_lags(len(b),len(a))
    valid=np.abs(lags)<8000*10;c=np.where(valid,c,-np.inf)
    index=int(np.argmax(c));offset=int(lags[index])
    x=max(0,-offset);y=max(0,offset);n=min(len(a)-x,len(b)-y)
    score=float(np.dot(a[x:x+n],b[y:y+n])/(np.linalg.norm(a[x:x+n])*np.linalg.norm(b[y:y+n])+1e-12))
    return offset/8000,score

def frame(path,seconds):
    cap=cv2.VideoCapture(str(path));cap.set(cv2.CAP_PROP_POS_MSEC,seconds*1000);ok,im=cap.read();cap.release()
    if not ok:raise ValueError('Frame unavailable')
    ratio=min(1.,960/max(im.shape[:2]));return cv2.resize(im,None,fx=ratio,fy=ratio)

def features(im):
    gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    # Initial diagnostics only: subject matches still require explicit rejection
    # and camera motion/planarity checks before camera recovery.
    return cv2.SIFT_create(nfeatures=5000).detectAndCompute(gray,None)

def matches(a,b):
    ka,da=features(a);kb,db=features(b)
    if da is None or db is None:return dict(matches=0,inliers=0)
    pairs=cv2.BFMatcher().knnMatch(da,db,k=2)
    good=[m for pair in pairs if len(pair)==2 for m,n in [pair] if m.distance<.7*n.distance]
    if len(good)<12:return dict(matches=len(good),inliers=0)
    x=np.float32([ka[m.queryIdx].pt for m in good]);y=np.float32([kb[m.trainIdx].pt for m in good])
    f,mask=cv2.findFundamentalMat(x,y,cv2.USAC_MAGSAC,1.5,.999,10000)
    h,hm=cv2.findHomography(x,y,cv2.USAC_MAGSAC,2.)
    return dict(matches=len(good),inliers=int(mask.sum()) if mask is not None else 0,
        homography_inliers=int(hm.sum()) if hm is not None else 0,
        fundamental=f.tolist() if f is not None else None,
        points_a=x.tolist(),points_b=y.tolist(),inlier_mask=mask.flatten().tolist() if mask is not None else [])

def main():
    WORK.mkdir(parents=True,exist_ok=True)
    audios=[audio(ROOT/name) for name in FILES];offsets=[0.];sync=[]
    for a in audios[1:]:
        offset,score=lag(audios[0],a);offsets.append(offset)
        # Independently correlate beginning and ending sections to expose drift.
        windows=[]
        for start in (5,40):
            i=int(start*8000);j=int((start+offset)*8000);n=15*8000
            residual,confidence=lag(audios[0][i:i+n],a[max(0,j):max(0,j)+n])
            windows.append(dict(reference_seconds=start,residual_seconds=residual,correlation=confidence))
        sync.append(dict(offset_seconds=offset,correlation=score,windows=windows))
    result=dict(experimental=True,calibrated=False,files=FILES,offset_convention='camera time = reference time + offset',
        offsets_seconds=offsets,audio_sync=sync,visual_checks=[])
    for t in (10,25,40):
        images=[frame(ROOT/name,t+off) for name,off in zip(FILES,offsets)]
        for i,im in enumerate(images):cv2.imwrite(str(WORK/f'camera-{i+1}-{t}s.jpg'),im)
        for i,j in ((0,1),(0,2),(1,2)):
            result['visual_checks'].append(dict(time=t,pair=[i,j],**matches(images[i],images[j])))
    (WORK/'audit.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(dict(offsets=offsets,sync=sync,visual=[{k:v for k,v in r.items() if k in ('time','pair','matches','inliers','homography_inliers')} for r in result['visual_checks']]),indent=2))

if __name__=='__main__':main()
