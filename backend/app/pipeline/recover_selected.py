"""Repair old Fidelity selected observations into a separate derived capture."""
import hashlib
import json
from pathlib import Path
import imageio_ffmpeg
import numpy as np
from PIL import Image
from app.workers.matting import RVMMatting
from app.workers.subject_tracking import SubjectTracker
from app.workers.matte_recovery import recover_opaque_core
from app.pipeline.fidelity_preprocess import require_space


def png_atomic(path,array):
    temporary=path.with_suffix('.png.tmp');Image.fromarray(array).save(temporary,format='PNG',compress_level=2)
    temporary.replace(path) # Break any old cache hard link; NEVER edit its inode.


def recover_selected(source,work,progress):
    folder=work/'selected';receipt=folder/'observations.json'
    if json.loads(receipt.read_text()).get('matte_core_recovery_version',0)>=1:return
    data=json.loads((source/'selected/observations.json').read_text())
    # Metadata snapshot is supplied by delivery, not guessed source filenames.
    metadata=json.loads((work/'export/refinement_source.json').read_text())
    video=Path(metadata['video_path']);start=float(metadata.get('start_seconds',0));fps=data['fps']
    matter=RVMMatting(downsample_ratio=None);tracker=SubjectTracker(data['subject_point']);reader=None
    repaired=[]
    try:
        reader=imageio_ffmpeg.read_frames(str(video),pix_fmt='rgb24',input_params=['-protocol_whitelist','file,pipe','-ss',str(start)],
            output_params=['-vf',f'fps={fps}','-frames:v',str(len(data['frames']))])
        w,h=next(reader)['size']
        if [w,h]!=data['source_size']:raise ValueError('Original capture dimensions no longer match the selected targets')
        for i,raw in enumerate(reader):
            if i>=len(data['frames']):break
            require_space(folder,w*h*8)
            rgb=np.frombuffer(raw,np.uint8).reshape(h,w,3)
            tracking=folder/'tracking_recovery.png';png_atomic(tracking,rgb)
            observation,instance,others=tracker.step(tracking,round(i*1000/fps))
            with Image.open(source/'selected'/data['masks'][i]) as im:alpha=np.asarray(im,np.float32)/65535
            with Image.open(source/'selected'/data['frames'][i]) as im:fg=np.asarray(im,np.float32)/255
            if observation['detected'] and data['poses'][i]['detected']:
                a,f,stats=recover_opaque_core(alpha,fg,rgb/255.,instance,others)
            else:a,f,stats=alpha,fg,dict(recovered_pixels=0,added_alpha_mass=0)
            png_atomic(folder/data['frames'][i],np.uint8(np.rint(f*255)))
            png_atomic(folder/data['masks'][i],np.uint16(np.rint(a*65535)))
            repaired.append(dict(frame=i,**stats))
            if i in {0,len(data['frames'])//2,len(data['frames'])-1,13,14,15,18}:
                tiles=np.concatenate([rgb/255.,fg*alpha[...,None]+1-alpha[...,None],f*a[...,None]+1-a[...,None]],axis=1)
                preview=Image.fromarray(np.uint8(np.rint(tiles.clip(0,1)*255)));preview.thumbnail((1920,1080))
                destination=folder/f'preview_{i:04d}.jpg';temporary=destination.with_suffix('.jpg.tmp')
                preview.save(temporary,format='JPEG',quality=94);temporary.replace(destination)
            if i%5==0:progress(.04*(i+1)/len(data['frames']),f'Recovering selected sleeve/leg matte {i+1}/{len(data["frames"])}')
        if len(repaired)!=len(data['frames']):raise ValueError('Original video no longer decodes the complete selected range')
    finally:
        if reader:reader.close()
        tracker.close();matter.reset()
    data['matte_core_recovery_version']=1;data['matte_core_recovery']=repaired
    data['identity']=hashlib.sha256((data['identity']+'opaque-core-v1').encode()).hexdigest()
    data['files']={n:(folder/n).stat().st_size for n in data['frames']+data['masks']}
    from app.workers.fidelity_delivery import atomic_json
    atomic_json(receipt,data)
    public={k:v for k,v in data.items() if k not in {'poses','files','frames','masks'}}
    public['previews']=[int(p.stem.split('_')[1]) for p in sorted(folder.glob('preview_*.jpg'))]
    atomic_json(folder/'report.json',public)
