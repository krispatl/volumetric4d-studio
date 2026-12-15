"""CPU visual audit of published cleanup targets; never alters a capture."""
import argparse
import io
import json
from pathlib import Path
import zipfile
import numpy as np
from PIL import Image,ImageDraw


def review(selected,evidence,output,frames=None):
    if output.exists():raise ValueError('Use a new review image path')
    data=json.loads((selected/'observations.json').read_text())
    if frames is None:
        report=json.loads((evidence/'report.json').read_text())
        ids=[row['frame'] for row in sorted(report['frames'],key=lambda r:-r['removed_confirmed_background_pixels'])[:8]]
        ids=sorted(set(ids+[14,214,329,350,359]))
    else:ids=sorted(set(frames))
    with zipfile.ZipFile(evidence/'masks-before-flow.zip') as archive:
        before=json.loads(archive.read('observations.json'))
        rows=[]
        for i in ids:
            with Image.open(selected/data['frames'][i]) as im:rgb=np.asarray(im,np.float32)/255
            with Image.open(io.BytesIO(archive.read(before['masks'][i]))) as im:old=np.asarray(im,np.float32)/65535
            current=selected/data['masks'][i]
            # Explicit diagnostic frames can inspect already-written immutable
            # masks before receipt publication; this never queues partial data.
            pending=selected/('bounded5_'+before['masks'][i])
            if frames is not None and pending.is_file():current=pending
            with Image.open(current) as im:new=np.asarray(im,np.float32)/65535
            h,w=old.shape;lm=np.asarray(data['poses'][i]['landmarks_image'],np.float32)
            panels=[]
            for j in (15,16):
                center=lm[j,:2]*[w,h];r=95
                x0,y0=np.maximum([0,0],center-r).astype(int);x1,y1=np.minimum([w,h],center+r).astype(int)
                for alpha in (old,new):
                    image=rgb*alpha[...,None]+1-alpha[...,None]
                    crop=Image.fromarray(np.uint8(image[y0:y1,x0:x1].clip(0,1)*255))
                    panels.append(crop.resize((220,220)))
            row=Image.new('RGB',(880,248),'white');draw=ImageDraw.Draw(row)
            draw.text((6,5),f'Frame {i}  |  Left wrist: before / after  |  Right wrist: before / after',fill='black')
            for j,panel in enumerate(panels):row.paste(panel,(j*220,26))
            rows.append(row)
    image=Image.new('RGB',(880,248*len(rows)),'white')
    for i,row in enumerate(rows):image.paste(row,(0,i*248))
    output.parent.mkdir(parents=True,exist_ok=True);image.save(output)
    print(json.dumps(dict(image=str(output),frames=ids)))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--selected',type=Path,required=True)
    p.add_argument('--evidence',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--frames',nargs='+',type=int)
    a=p.parse_args();review(a.selected,a.evidence,a.output,a.frames)
