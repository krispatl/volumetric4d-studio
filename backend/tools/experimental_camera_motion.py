"""Measure image motion and retain background-track evidence; no calibration claims."""
import json
from pathlib import Path
import cv2
import numpy as np
from experimental_multicam_audit import ROOT,WORK,FILES,frame,features

def main():
    offsets=json.loads((WORK/'audit.json').read_text())['offsets_seconds'];results=[]
    for name,offset in zip(FILES,offsets):
        for t in (10,25,40):
            a=frame(ROOT/name,t+offset);b=frame(ROOT/name,t+offset+2)
            ka,da=features(a);kb,db=features(b)
            good=[m for pair in cv2.BFMatcher().knnMatch(da,db,k=2) if len(pair)==2 for m,n in [pair] if m.distance<.65*n.distance]
            x=np.float32([ka[m.queryIdx].pt for m in good]);y=np.float32([kb[m.trainIdx].pt for m in good])
            h,mask=cv2.findHomography(x,y,cv2.USAC_MAGSAC,1.5)
            if h is None:continue
            inliers=mask.ravel().astype(bool)
            # Show inlier positions so a human can distinguish room from person.
            canvas=cv2.hconcat([a,b])
            for p,q in zip(x[inliers][::4],y[inliers][::4]):
                cv2.line(canvas,tuple(p.astype(int)),tuple((q+[a.shape[1],0]).astype(int)),(0,255,0),1)
            cv2.imwrite(str(WORK/f'motion-{Path(name).stem}-{t}.jpg'),canvas)
            results.append(dict(camera=name,time=t,inliers=int(inliers.sum()),
                median_inlier_motion_px=float(np.median(np.linalg.norm(y[inliers]-x[inliers],axis=1))),
                image_size=[a.shape[1],a.shape[0]],homography=h.tolist()))
    (WORK/'camera-motion.json').write_text(json.dumps(results,indent=2));print(json.dumps(results,indent=2))

if __name__=='__main__':main()
