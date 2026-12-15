"""Render a saved Fidelity checkpoint without modifying the capture.

CPU-loaded, weights-only application checkpoints; GPU work uses Studio's lock.
All measurements are fitted-camera diagnostics, not novel-view ground truth.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import cv2
import torch
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

from app.jobs import FileLock
from app.paths import SESSIONS_ROOT
from app.pipeline.fidelity_preprocess import unpack
from app.workers.gsplat_runtime import get_rasterization
from app.workers.smplx_photometric import _load_target
from app.workers.spacetime_model import SpacetimeModel, load_model
from app.workers.spacetime_refine import image_diagnostics


def audit(session, output, model=None, targets=None):
    if output.exists():
        raise ValueError("Choose a fresh audit directory; existing evidence is retained")
    output.mkdir(parents=True)
    checkpoint = torch.load(session/'export/fidelity_checkpoint.pt', map_location='cpu', weights_only=True)
    selected = targets or session/'selected'
    observations = json.loads((selected/'observations.json').read_text())
    pre = unpack(selected, observations)
    if model is not None:
        rows,_,_=load_model(model)
        rows[:,1]+=float(np.quantile(checkpoint['prepared']['samples'].numpy()[...,1],.01))
        scene=SpacetimeModel(rows,'cuda')
    else:
        scene = SpacetimeModel(checkpoint['prepared']['rows'].numpy(), 'cuda')
        for name, value in checkpoint['best_state'].items():
            setattr(scene, name, torch.nn.Parameter(value.cuda()))
    rasterize = get_rasterization()
    cams = [(v.numpy(), k.numpy()) for v, k in checkpoint['prepared']['cameras']]
    rotations = np.stack([v[:3, :3] for v, k in cams])
    jumps = np.rad2deg(Rotation.from_matrix(rotations[1:] @ rotations[:-1].transpose(0, 2, 1)).magnitude())
    measurements = []
    tiles = []
    with torch.no_grad():
        for i, path in enumerate(pre['frame_paths']):
            rgb, alpha, _, (h, w), (cx, cy), (sx, sy) = _load_target(path, pre['masks'][i], 2048, precise_alpha=True)
            view, k = cams[i]; k = k.copy()
            k[0, 2] -= cx; k[1, 2] -= cy; k[0] *= sx; k[1] *= sy
            image, pa, info = scene.render(rasterize, i/pre['fps'], torch.as_tensor(view, device='cuda'), torch.as_tensor(k, device='cuda'), w, h, return_info=True)
            a = torch.as_tensor(alpha[None, ..., None], device='cuda')
            target = torch.as_tensor(rgb[None], device='cuda')
            mse = ((image-target).square()*a).sum()/(3*a.sum().clamp_min(1))
            union = ((pa>.5)|(a>.5)).sum().clamp_min(1)
            entry = dict(frame=i, held_out=i in checkpoint['prepared']['held_ids'],
                alpha_iou=float(((pa>.5)&(a>.5)).sum()/union),
                masked_psnr_db=float(-10*torch.log10(mse.clamp_min(1e-10))),
                **image_diagnostics(pa, a))
            radii=info['radii'].float()
            if radii.ndim>1: radii=radii.max(-1).values
            active=(scene.at(i/pre['fps'])[1][info['gaussian_ids'].long()]>.05)&(radii>0)
            if active.any():
                entry['projected_radius_p95_px']=float(torch.quantile(radii[active],.95))
            # Matched high-frequency detail, NOT raw sharpness/contrast (noise
            # would game a Laplacian-variance score). Exclude silhouette pixels.
            pred_rgb = image[0].cpu().numpy()
            core = cv2.erode((alpha>.9).astype(np.uint8), np.ones((5,5),np.uint8)).astype(bool)
            if core.any():
                gradient_error = sum(np.abs(cv2.Sobel(pred_rgb,cv2.CV_32F,dx,dy,ksize=3)/8 -
                    cv2.Sobel(rgb,cv2.CV_32F,dx,dy,ksize=3)/8) for dx,dy in [(1,0),(0,1)])
                entry['foreground_gradient_l1'] = float(gradient_error[core].mean())
            measurements.append(entry)
            if i in [0, 4, 9, 14, 18, 19, 20, 23, 24, 25, 34, 44]:
                white = torch.cat([(target+1-a)[0].clamp(0, 1), (image+1-pa)[0].clamp(0, 1)], dim=1)
                preview = Image.fromarray((white.cpu().numpy()*255).astype(np.uint8))
                preview.save(output/f'frame_{i:04d}.png')
                preview.thumbnail((360, 320))
                tile = Image.new('RGB', (360, 345), 'white'); tile.paste(preview, ((360-preview.width)//2, 25))
                ImageDraw.Draw(tile).text((8, 5), f"{i}: target | splats   IoU {entry['alpha_iou']:.3f}", fill='black')
                tiles.append(tile)
    contact = Image.new('RGB', (360*4, 345*3), '#ddd')
    for i, tile in enumerate(tiles):
        contact.paste(tile, ((i%4)*360, (i//4)*345))
    contact.save(output/'contact.png')
    # Continuous-time visual audit. These have no independent intermediate RGB
    # ground truth, so deliberately do not assign quality scores to them.
    between=[]
    for frame in [13.5,18.5,23.5,25.5]:
        if frame>=len(cams)-1:
            continue
        i=int(frame); view,k=cams[i]
        # Common camera in new Fidelity. For old runs, this is explicitly the
        # left frame's viewpoint, not an invented ground-truth camera.
        w,h=observations['source_size']
        with torch.no_grad():
            im,pa=scene.render(rasterize,frame/pre['fps'],torch.as_tensor(view,device='cuda'),
                              torch.as_tensor(k,device='cuda'),w,h)
            pixels=((im+1-pa)[0].clamp(0,1).cpu().numpy()*255).astype(np.uint8)
        preview=Image.fromarray(pixels);preview.thumbnail((320,400))
        tile=Image.new('RGB',(320,425),'white');tile.paste(preview,((320-preview.width)//2,25))
        ImageDraw.Draw(tile).text((8,5),f'Frame {frame} (no midpoint ground truth)',fill='black')
        between.append(tile)
    if between:
        strip=Image.new('RGB',(320*len(between),425),'white')
        for i,tile in enumerate(between): strip.paste(tile,(320*i,0))
        strip.save(output/'continuous_time.png')
    rows = scene.rows()
    result = dict(session=str(session), model_override=str(model) if model else None,targets=str(selected),
        diagnostic_scope='Original held index group only; overridden/refitted models may have fitted these frames. Not an independent test.',
        selected_step=checkpoint['best_step'], frames=measurements,
        camera_jump_degrees=jumps.tolist(),
        spatial_scale_quantiles=np.quantile(rows[:, 10:13].max(1), [.5, .9, .99]).tolist(),
        temporal_sigma_quantiles=np.quantile(rows[:, 27], [.5, .9, .99]).tolist())
    (output/'audit.json').write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k!='frames'}))
    print('Worst frames:', sorted(measurements, key=lambda x:x['alpha_iou'])[:5])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--session', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--model', type=Path, help='Audit a derived native model using the source cameras; scores are not withheld validation')
    parser.add_argument('--targets',type=Path,help='Explicit shared target folder for fair comparisons when matting changed')
    args = parser.parse_args()
    lock = FileLock(SESSIONS_ROOT/'.gpu.lock')
    try:
        audit(args.session, args.output, args.model,args.targets)
    finally:
        lock.close()
