"""Preview source-supported matte recovery without modifying the capture."""
import sys,json,argparse
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import imageio_ffmpeg,numpy as np
from PIL import Image
from contextlib import closing
from app.jobs import FileLock
from app.paths import SESSIONS_ROOT
from app.workers.matting import RVMMatting
from app.workers.subject_tracking import SubjectTracker
from app.workers.matte_recovery import recover_opaque_core

def run(source,output):
    output.mkdir(parents=True,exist_ok=False)
    obs=json.loads((source/'selected/observations.json').read_text())
    matter=RVMMatting(downsample_ratio=None);tracker=SubjectTracker(obs['subject_point'])
    reader=imageio_ffmpeg.read_frames(str(source/'raw.mp4'),pix_fmt='rgb24',output_params=['-vf',f"fps={obs['fps']}",'-frames:v',str(len(obs['frames']))])
    size=next(reader)['size'];stats=[]
    try:
        for i,raw in enumerate(reader):
            rgb=np.frombuffer(raw,np.uint8).reshape(size[1],size[0],3);path=output/'tracking.png';Image.fromarray(rgb).save(path)
            observation,instance,others=tracker.step(path,round(i*1000/obs['fps']))
            alpha=np.asarray(Image.open(source/'selected'/obs['masks'][i]),np.float32)/65535
            fg=np.asarray(Image.open(source/'selected'/obs['frames'][i]),np.float32)/255
            a,f,receipt=recover_opaque_core(alpha,fg,rgb/255,instance,others) if observation['detected'] else (alpha,fg,{})
            stats.append(dict(frame=i,**receipt))
            if i in [0,13,14,15,18,24,47]:
                tiles=np.concatenate([rgb/255,fg*alpha[...,None]+1-alpha[...,None],np.repeat(instance[...,None],3,axis=2),f*a[...,None]+1-a[...,None]],axis=1)
                Image.fromarray(np.uint8(tiles.clip(0,1)*255)).save(output/f'frame_{i:04d}.png')
    finally:reader.close();tracker.close();matter.reset()
    (output/'stats.json').write_text(json.dumps(stats,indent=2));print(json.dumps(stats))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    with closing(FileLock(SESSIONS_ROOT/'.gpu.lock')):run(args.source,args.output)
