"""CPU-only, original-video matte/color experiment; immutable baseline inputs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from collections import deque
import hashlib
import json
from pathlib import Path
import sys
import tempfile
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2
import imageio_ffmpeg
import numpy as np
from PIL import Image
from app.workers.subject_tracking import SubjectTracker
from app.workers.fidelity_cleanup import clean_observation
from app.pipeline.fidelity_preprocess import save_sequential, require_space


def prepare(source,video,start,output):
    if output.exists():raise ValueError('Choose a new cleanup output; baseline inputs are immutable')
    output.mkdir(parents=True)
    data=json.loads((source/'observations.json').read_text())
    # CPU-only first pass: measured room appearance from confidently unoccupied
    # pixels. This is not generated scenery or a replacement foreground.
    print('Estimating observed background plate on CPU',flush=True)
    plate_reader=imageio_ffmpeg.read_frames(str(video),pix_fmt='rgb24',
        input_params=['-protocol_whitelist','file,pipe','-ss',str(start)],
        output_params=['-vf',f"fps={data['fps']}",'-frames:v',str(len(data['frames']))])
    try:
        w,h=next(plate_reader)['size'];total=np.zeros((h,w,3),np.float32);squared=np.zeros_like(total);counts=np.zeros((h,w),np.float32)
        for i,raw in enumerate(plate_reader):
            if i>=len(data['frames']):break
            rgb=np.frombuffer(raw,np.uint8).reshape(h,w,3).astype(np.float32)/255
            with Image.open(source/data['masks'][i]) as im:a=np.asarray(im,np.float32)/65535
            clear=cv2.erode((a<.01).astype(np.uint8),np.ones((9,9),np.uint8)).astype(np.float32)
            total+=rgb*clear[...,None];squared+=rgb*rgb*clear[...,None];counts+=clear
        mean=total/np.maximum(counts[...,None],1)
        variance=np.maximum(0,squared/np.maximum(counts[...,None],1)-mean*mean)
        background=(mean,variance,counts)
    finally:plate_reader.close()
    tracker=SubjectTracker(data['subject_point']);reader=None;stats=[]
    writer=ThreadPoolExecutor(max_workers=4);pending=deque()
    cv2.setNumThreads(1)
    with tempfile.TemporaryDirectory(prefix='v4d-cleanup-cpu-') as scratch:
        try:
            reader=imageio_ffmpeg.read_frames(str(video),pix_fmt='rgb24',
                input_params=['-protocol_whitelist','file,pipe','-ss',str(start)],
                output_params=['-vf',f"fps={data['fps']}",'-frames:v',str(len(data['frames']))])
            w,h=next(reader)['size']
            if [w,h]!=data['source_size']:raise ValueError('Decoded dimensions do not match source')
            for i,raw in enumerate(reader):
                if i>=len(data['frames']):break
                if i%30==0:require_space(output,w*h*8*30)
                rgb=np.frombuffer(raw,np.uint8).reshape(h,w,3)
                current=Path(scratch)/'frame.png';Image.fromarray(rgb).save(current,compress_level=1)
                pose,instance,others=tracker.step(current,round(i*1000/data['fps']))
                with Image.open(source/data['masks'][i]) as im:alpha=np.asarray(im,np.float32)/65535
                with Image.open(source/data['frames'][i]) as im:fg=np.asarray(im,np.float32)/255
                if not pose['detected']:
                    raise ValueError(f'Cleanup tracking uncertain at frame {i}; no targets published')
                clean,color,info=clean_observation(alpha,fg,rgb/255.,instance,others,background=background,pose=pose)
                stats.append(dict(frame=i,**info))
                for image,name in [(Image.fromarray(np.uint16(np.rint(clean*65535))),data['masks'][i]),
                                   (Image.fromarray(np.uint8(np.rint(color*255))),data['frames'][i])]:
                    pending.append(writer.submit(save_sequential,image,output/name,compress_level=2))
                    if len(pending)>=8:pending.popleft().result()
                if i in (14,54,214,323,329,350,359):
                    tiles=np.concatenate([rgb/255.,fg*alpha[...,None]+1-alpha[...,None],color*clean[...,None]+1-clean[...,None]],1)
                    pending.append(writer.submit(save_sequential,Image.fromarray(np.uint8(tiles.clip(0,1)*255)),output/f'cleanup-{i:04d}.png',compress_level=2))
                if i%10==0:print(f'CPU cleanup {i+1}/{len(data["frames"])} removed={info["removed_alpha_fraction"]:.4f}',flush=True)
            for task in pending:task.result()
            if len(stats)!=len(data['frames']):raise ValueError('Incomplete source decode')
        finally:
            writer.shutdown(wait=True,cancel_futures=True)
            if reader:reader.close()
            tracker.close()
    data['cleanup']=dict(version=1,target_revision=2,source=str(source),source_receipt_sha256=hashlib.sha256((source/'observations.json').read_bytes()).hexdigest(),
                         video=str(video),start_seconds=start,frames=stats,manually_validated=False)
    data['identity']=hashlib.sha256((data['identity']+'r5-cleanup-targets-v2').encode()).hexdigest()
    data['files']={n:(output/n).stat().st_size for n in data['frames']+data['masks']}
    temporary=output/'observations.tmp';temporary.write_text(json.dumps(data));temporary.replace(output/'observations.json')
    print(json.dumps(dict(complete=True,frames=len(stats),max_removed_alpha_fraction=max(x['removed_alpha_fraction'] for x in stats))),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--video',type=Path,required=True)
    p.add_argument('--start',type=float,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    prepare(a.source,a.video,a.start,a.output)
