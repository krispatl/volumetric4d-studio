"""Real-GPU raw/converted perspective geometry check, no reconstruction fitting."""
from contextlib import closing
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from PIL import Image
from app.jobs import FileLock
from app.paths import SESSIONS_ROOT
from app.workers.gsplat_runtime import get_rasterization
from app.workers.sharp_adapter import convert_gaussians,camera_for_image
from app.workers.spacetime_model import SpacetimeModel

def main():
    work=Path('D:/Volumetric4D/experiments/sharp-aimi-20261022')
    data=np.load(work/'probe-0000.npz',allow_pickle=False)
    receipt=json.loads((work/'probe-0000.json').read_text())
    w,h=receipt['image_size'];ratio=min(1.,768/max(w,h));rw,rh=round(w*ratio),round(h*ratio)
    camera=camera_for_image(w,h,receipt['focal_px']);k=camera.intrinsics.copy();k[:2]*=ratio
    rows=convert_gaussians(data)
    with closing(FileLock(SESSIONS_ROOT/'.gpu.lock')),torch.no_grad():
        rasterize=get_rasterization();tensor=lambda x:torch.as_tensor(x,dtype=torch.float32,device='cuda')
        # Independent reference uses SHARP's original OpenCV positions and wxyz
        # rotations. Match low-pass/AA settings to isolate conversion correctness.
        raw,ra,_=rasterize(tensor(data['mean_vectors']),tensor(data['quaternions']),tensor(data['singular_values']),
            tensor(data['opacities'].reshape(-1)),tensor(rows[:,13:16]),tensor(np.eye(4))[None],tensor(k)[None],rw,rh,
            packed=True,rasterize_mode='antialiased',camera_model='pinhole')
        model=SpacetimeModel(rows,'cuda')
        converted,ca=model.render(rasterize,0,tensor(camera.viewmat),tensor(k),rw,rh,sh_degree=0,camera_model='pinhole')
        rgb_error=float((raw-converted).abs().max());alpha_error=float((ra-ca).abs().max())
        target=np.asarray(Image.open(work/'original-0000.png').resize((rw,rh)),np.float32)/255
        tiles=np.concatenate([target,raw[0].cpu().numpy(),converted[0].cpu().numpy()],axis=1)
        Image.fromarray(np.uint8(np.clip(tiles,0,1)*255)).save(work/'conversion-source-reference-native.png')
        result=dict(rgb_max_error=rgb_error,alpha_max_error=alpha_error,passed=rgb_error<.003 and alpha_error<.003,
            scope='Raw SHARP geometry vs native adapter at identical perspective and sRGB Gaussian colors; not temporal quality or native SHARP linear-blending equivalence')
        (work/'conversion-check.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
        if not result['passed']:raise RuntimeError('SHARP geometry conversion gate failed')

if __name__=='__main__':main()
