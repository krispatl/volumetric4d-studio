"""Exercise board detection + video decoding + held-out rig solve on synthetic recordings."""
import json
import subprocess
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2
import imageio_ffmpeg
import numpy as np
from app.camera_calibration import board,solve_videos


def main(root):
    root.mkdir(parents=True,exist_ok=False);cv2.setNumThreads(2)
    target=board();picture=target.generateImage((1400,1000),marginSize=0,borderBits=1)
    rng=np.random.default_rng(24);rotations=rng.uniform(-.65,.65,(48,3));translations=rng.uniform([-.12,-.30,1.],[.45,.25,1.5],(48,3))
    k=np.array([[720.,0,480],[0,725,360],[0,0,1]])
    quad=np.array([[0,0,0],[.28,0,0],[.28,.2,0],[0,.2,0]],np.float32)
    corners=np.array([[0,0],[1400,0],[1400,1000],[0,1000]],np.float32)
    snapshot=dict(cameras=[],settings=dict(start_seconds=0,duration_seconds=12,sync_marks={'a':0,'b':0}))
    expected={}
    for j,key in enumerate(('a','b')):
        camera=np.eye(4);camera[:3,:3]=cv2.Rodrigues(np.array([0.,-.18*j,0.]))[0];camera[:3,3]=[-.45*j,.015*j,.08*j]
        expected[key]=camera.tolist();path=root/(key+'.mp4')
        writer=subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),'-v','error','-f','rawvideo','-pix_fmt','gray','-s','960x720','-r','4','-i','pipe:0','-an','-c:v','libx264','-crf','12','-pix_fmt','yuv420p',str(path)],stdin=subprocess.PIPE,creationflags=subprocess.CREATE_NO_WINDOW)
        try:
            for rotation,translation in zip(rotations,translations):
                r=camera[:3,:3]@cv2.Rodrigues(rotation)[0];t=camera[:3,:3]@translation+camera[:3,3]
                xy=cv2.projectPoints(quad,cv2.Rodrigues(r)[0],t,k,np.zeros(5))[0].reshape(-1,2).astype(np.float32)
                image=cv2.warpPerspective(picture,cv2.getPerspectiveTransform(corners,xy),(960,720),borderValue=255)
                writer.stdin.write(image.tobytes())
            writer.stdin.close()
            if writer.wait(timeout=60):raise RuntimeError('Synthetic video encoding failed')
        finally:
            if writer.poll() is None:writer.kill();writer.wait()
        snapshot['cameras'].append(dict(id=key,path=str(path),width=960,height=720))
    result=solve_videos(snapshot,.04)
    errors={key:float(np.max(np.abs(np.asarray(c['world_to_camera'])-np.asarray(expected[key])))) for key,c in result['calibration']['cameras'].items()}
    assert max(errors.values())<.025,errors
    result.update(synthetic=True,real_rig_validated=False,pose_max_absolute_errors=errors)
    (root/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps({'passed':True,'synthetic':True,'pose_errors':errors,'audit':result['audit']},indent=2))


if __name__=='__main__':main(Path(sys.argv[1]))
