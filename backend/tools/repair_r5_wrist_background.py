"""Camera-registered background exclusion around wrists, from neighboring RGB.

Pilot first; --apply preserves masks/receipt in a rollback ZIP before changing
ONLY the unpublished experiment targets. Never accepts a baseline job directory.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import hashlib
import io
import json
from pathlib import Path
import sys
import zipfile
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2
import imageio_ffmpeg
import numpy as np
from PIL import Image
from app.paths import FIDELITY_WORK_ROOT
from app.pipeline.fidelity_preprocess import save_sequential
from app.workers.fidelity_delivery import atomic_json


def reject(current,neighbors,masks,alpha,pose,background_region=None):
    h,w=alpha.shape;lm=np.asarray(pose.get('landmarks_image',[]),np.float32)
    roi=np.zeros((h,w),np.uint8)
    if lm.shape!=(33,4):return alpha.copy(),0
    yy,_=np.nonzero(alpha>.5);radius=max(12,round((yy.max()-yy.min()+1)*.075)) if len(yy) else 12
    if background_region is not None and len(yy):
        # The reviewed room rectangle already bounds deletion. Include the
        # whole adjoining shelf edge, not just the wrist's immediate circle;
        # a truncated exclusion leaves a disconnected colored background chip.
        radius=max(radius,round((yy.max()-yy.min()+1)*.12))
    for j in (15,16):
        if np.isfinite(lm[j]).all() and lm[j,3]>.6:
            cv2.circle(roi,tuple(np.rint(lm[j,:2]*[w,h]).astype(int)),radius,1,-1)
    if background_region is not None:
        x0,y0,x1,y1=background_region
        if not 0<=x0<x1<=1 or not 0<=y0<y1<=1:raise ValueError('Invalid normalized background region')
        room=np.zeros_like(roi);room[int(y0*h):int(np.ceil(y1*h)),int(x0*w):int(np.ceil(x1*w))]=1
        roi*=room
    if not np.any(roi&(alpha>.8)):return alpha.copy(),0
    gray=cv2.cvtColor(current,cv2.COLOR_RGB2GRAY);rgb=current.astype(np.float32)/255
    votes=np.zeros((h,w),np.uint8)
    orb=cv2.ORB_create(nfeatures=2500)
    current_points,current_descriptors=orb.detectAndCompute(gray,(alpha<.025).astype(np.uint8)*255)
    for other,mask in zip(neighbors,masks):
        other_gray=cv2.cvtColor(other,cv2.COLOR_RGB2GRAY)
        evidence=np.zeros((h,w),bool)
        # Do NOT use local optical flow to prove background: it can follow a
        # blurred finger into another frame's missing matte and erase the hand.
        # Only room-camera registration may supply exclusion evidence.
        points,descriptors=orb.detectAndCompute(other_gray,(mask<.025).astype(np.uint8)*255)
        if descriptors is not None and current_descriptors is not None and len(descriptors)>=30 and len(current_descriptors)>=30:
            pairs=cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(descriptors,current_descriptors,k=2)
            matches=[pair[0] for pair in pairs if len(pair)==2 and pair[0].distance<.7*pair[1].distance]
            if len(matches)>=30:
                src=np.float32([points[m.queryIdx].pt for m in matches]);dst=np.float32([current_points[m.trainIdx].pt for m in matches])
                matrix,inliers=cv2.findHomography(src,dst,cv2.RANSAC,2.)
                if matrix is not None and np.isfinite(matrix).all() and inliers.sum()>=30 and inliers.mean()>.55:
                    aligned=cv2.warpPerspective(other.astype(np.float32)/255,matrix,(w,h))
                    safe_background=cv2.erode((mask<.025).astype(np.uint8),np.ones((5,5),np.uint8))
                    aligned_clear=cv2.warpPerspective(safe_background.astype(np.float32),matrix,(w,h))>.99
                    inside=cv2.warpPerspective(np.ones_like(mask),matrix,(w,h))>.99
                    agreement=np.max(np.abs(rgb-aligned),axis=-1)<.06
                    evidence=inside&aligned_clear&agreement
        votes+=evidence.astype(np.uint8)
    confident=(votes>=2)&(roi>0)&(alpha>.8)&(rgb.mean(-1)>.25)
    # Turn sparse verified background pixels into a coherent edge-aligned
    # exclusion, rather than leaving a perforated card that would become
    # colored speckles. GrabCut only operates in the small wrist neighborhoods.
    exclusion=confident.astype(np.uint8)
    for wrist,index in ((15,19),(16,20)):
        if lm[wrist,3]<=.6:continue
        center=np.rint(lm[wrist,:2]*[w,h]).astype(int)
        x0,y0=np.maximum(0,center-radius);x1,y1=np.minimum([w,h],center+radius+1)
        if x1<=x0 or y1<=y0:continue
        known=confident[y0:y1,x0:x1];a=alpha[y0:y1,x0:x1]
        if known.sum()<20:continue
        labels=np.full(a.shape,cv2.GC_PR_BGD,np.uint8);labels[a>.1]=cv2.GC_PR_FGD
        labels[a<.01]=cv2.GC_BGD;labels[known]=cv2.GC_BGD
        gy,gx=np.mgrid[y0:y1,x0:x1]
        direction=lm[index,:2]*[w,h]-center
        length=np.linalg.norm(direction)
        if length<2:continue
        proximal=((gx-center[0])*direction[0]+(gy-center[1])*direction[1])/length < -.2*radius
        sure=cv2.erode((a>.95).astype(np.uint8),np.ones((5,5),np.uint8)).astype(bool)&proximal&~known
        labels[sure]=cv2.GC_FGD
        try:
            cv2.grabCut(current[y0:y1,x0:x1].copy(),labels,None,np.zeros((1,65)),np.zeros((1,65)),3,cv2.GC_INIT_WITH_MASK)
        except cv2.error:continue
        rejected=((labels==cv2.GC_BGD)|(labels==cv2.GC_PR_BGD))&(a>.01)&(roi[y0:y1,x0:x1]>0)
        count,components=cv2.connectedComponents(rejected.astype(np.uint8),8)
        labels_with_evidence=np.unique(components[known&rejected]);labels_with_evidence=labels_with_evidence[labels_with_evidence>0]
        rejected=np.isin(components,labels_with_evidence)
        # Fail closed if the graph proposes losing a large part of the hand.
        if rejected.sum()<.35*max(1,(a>.1).sum()):
            exclusion[y0:y1,x0:x1]|=rejected.astype(np.uint8)
    # Keep the graph's boundary: eroding it leaves a one-pixel outline of the
    # rejected book/card, which trains precisely the colored edge we avoid.
    feather=cv2.GaussianBlur(exclusion.astype(np.float32),(0,0),.4)
    feather*=roi
    cleaned=alpha*(1-feather)
    return cleaned.astype(np.float32),int(((alpha-cleaned)>.25).sum())


def run(selected,video,start,output,apply=False,background_region=None,frame_range=None,base_receipt=None):
    if apply and (background_region is None or frame_range is None):
        raise ValueError('Global wrist exclusion failed blurred-finger QA. Apply requires an explicitly reviewed source-background region and time interval.')
    if not selected.resolve().is_relative_to((FIDELITY_WORK_ROOT.parent/'experiments').resolve()):
        raise ValueError('Only unpublished experiment targets may be repaired')
    if output.exists():raise ValueError('Use a fresh evidence output directory')
    output.mkdir(parents=True);data=json.loads((selected/'observations.json').read_text())
    if base_receipt is not None:
        with zipfile.ZipFile(base_receipt) as archive:original=json.loads(archive.read('observations.json'))
        if original['frames']!=data['frames'] or original.get('cleanup',{}).get('target_revision')!=2:
            raise ValueError('Rebase receipt is not the same original cleanup target set')
        atomic_json(output/'previous-published.json',data)
        data=original
    if data.get('cleanup',{}).get('target_revision')!=2:raise ValueError('Requires untouched revision-2 cleanup targets')
    cv2.setNumThreads(1)
    print('Decoding original RGB into bounded host RAM',flush=True)
    reader=imageio_ffmpeg.read_frames(str(video),pix_fmt='rgb24',input_params=['-protocol_whitelist','file,pipe','-ss',str(start)],
        output_params=['-vf',f"fps={data['fps']}",'-frames:v',str(len(data['frames']))])
    try:
        w,h=next(reader)['size'];frames=[np.frombuffer(raw,np.uint8).reshape(h,w,3) for raw in reader]
    finally:reader.close()
    if len(frames)!=len(data['frames']):raise ValueError('Incomplete decode')
    pilot=[0,10,14,30,50,165,214,323,329,350,355,357,359]
    first,last=(0,len(frames)-1) if frame_range is None else frame_range
    if not 0<=first<=last<len(frames):raise ValueError('Invalid inclusive source frame range')
    def neighbors_for(i):return [j for j in (i-45,i-30,i-12,i+12,i+30,i+45) if 0<=j<len(frames)]
    load_ids=list(range(len(frames))) if apply else sorted(set(pilot+[j for i in pilot for j in neighbors_for(i)]))
    print(f'Reading {len(load_ids)} immutable alpha observations',flush=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        encoded=dict(zip(load_ids,pool.map(lambda i:(selected/data['masks'][i]).read_bytes(),load_ids)))
    @lru_cache(maxsize=16)
    def matte(i):
        with Image.open(io.BytesIO(encoded[i])) as im:return np.asarray(im,np.float32)/65535
    if apply:
        with zipfile.ZipFile(output/'masks-before-flow.zip','w',compression=zipfile.ZIP_STORED) as archive:
            archive.writestr('observations.json',json.dumps(data))
            for i,name in enumerate(data['masks']):archive.writestr(name,encoded[i])
    ids=range(len(frames)) if apply else pilot;stats=[];new_masks=list(data['masks'])
    for i in ids:
        neighbors=neighbors_for(i)
        alpha=matte(i)
        clean,count=(reject(frames[i],[frames[j] for j in neighbors],[matte(j) for j in neighbors],alpha,data['poses'][i],background_region)
                     if first<=i<=last else (alpha.copy(),0))
        stats.append(dict(frame=i,removed_confirmed_background_pixels=count))
        if i in pilot:
            with Image.open(selected/data['frames'][i]) as im:fg=np.asarray(im,np.float32)/255
            pair=np.concatenate([frames[i]/255.,fg*alpha[...,None]+1-alpha[...,None],fg*clean[...,None]+1-clean[...,None]],1)
            save_sequential(Image.fromarray(np.uint8(pair.clip(0,1)*255)),output/f'frame-{i:04d}.png',compress_level=2)
        if apply and count:
            new_masks[i]='bounded5_'+data['masks'][i]
            path=selected/new_masks[i];temp=path.with_suffix('.png.tmp')
            # New filenames plus receipt-last publication: an interrupted pass
            # cannot partially mutate any still-published observation set.
            buffer=io.BytesIO();Image.fromarray(np.uint16(np.rint(clean*65535))).save(buffer,format='PNG',compress_level=2)
            if path.exists():
                if path.read_bytes()!=buffer.getvalue():raise ValueError('Refusing to overwrite a retained experimental mask; use a fresh target workspace')
            else:
                temp.write_bytes(buffer.getbuffer());temp.replace(path)
        if i%10==0 or not apply:print(f'Wrist background {i}: {count} pixels',flush=True)
    atomic_json(output/'report.json',dict(applied=apply,frames=stats,background_region=background_region,frame_range=[first,last],scope='Clip-specific reviewed room region AND time interval, two-neighbor RGB/alpha evidence from RANSAC camera registration, conservative wrist-local GrabCut; unbounded exclusion rejected after blurred-finger QA. Estimated alpha, not ground truth.'))
    if apply:
        data['masks']=new_masks
        data['cleanup']['target_revision']=5;data['cleanup']['flow_background_evidence']=str(output/'report.json')
        data['cleanup']['reviewed_background_region']=background_region
        data['cleanup']['reviewed_background_frames']=[first,last]
        data['identity']=hashlib.sha256((data['identity']+'bounded-camera-background-v5'+json.dumps([background_region,first,last])).encode()).hexdigest()
        data['files']={n:(selected/n).stat().st_size for n in data['frames']+data['masks']}
        atomic_json(selected/'observations.json',data)
    print('Complete',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--selected',type=Path,required=True);p.add_argument('--video',type=Path,required=True)
    p.add_argument('--start',type=float,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--apply',action='store_true')
    p.add_argument('--background-region',nargs=4,type=float,help='Reviewed normalized source-room rectangle, not a person or hand mask')
    p.add_argument('--frame-range',nargs=2,type=int,help='Reviewed inclusive frame interval; required for publication')
    p.add_argument('--base-receipt',type=Path,help='Retained ZIP containing the original revision-2 receipt; all image files remain immutable')
    a=p.parse_args();run(a.selected,a.video,a.start,a.output,a.apply,a.background_region,a.frame_range,a.base_receipt)
