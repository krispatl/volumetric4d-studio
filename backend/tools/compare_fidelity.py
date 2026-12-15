"""Compare two read-only checkpoint audits at the same source frame indices."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def compare(before, after, output):
    if output.exists():
        raise ValueError('Choose a new comparison directory')
    output.mkdir(parents=True)
    reports=[json.loads((p/'audit.json').read_text()) for p in [before,after]]
    held=[{f['frame']:f for f in r['frames'] if f['held_out']} for r in reports]
    if set(held[0]) != set(held[1]):
        raise ValueError('Comparison requires identical original checkpoint-selection timestamps')
    keys=['alpha_iou','boundary_f1_2px','alpha_spill_per_foreground_pixel','masked_psnr_db','foreground_gradient_l1','projected_radius_p95_px']
    receipt={'scope':'Same source timestamps and identical target pixels. Uses original checkpoint-selection indices; a refitted model may have trained on these frames. Estimated mattes/cameras, not independent withheld or 3D/novel-view truth.',
             'before':{},'after':{}}
    for label,frames,report in zip(['before','after'],held,reports):
        receipt[label]={key:float(np.mean([f[key] for f in frames.values()])) for key in keys if all(key in f for f in frames.values())}
        receipt[label]['worst_alpha_iou']=min(f['alpha_iou'] for f in frames.values())
        receipt[label]['scale_p99']=report['spatial_scale_quantiles'][-1]
    receipt['difficult_frames']={str(i):{'before':held[0][i],'after':held[1][i]} for i in sorted(held[0],key=lambda i:held[0][i]['alpha_iou'])[:3]}
    tiles=[]
    for i in [14,19,24,34]:
        paths=[p/f'frame_{i:04d}.png' for p in [before,after]]
        if not all(p.is_file() for p in paths):
            continue
        old,new=[Image.open(p).convert('RGB') for p in paths]
        if old.size != new.size:
            raise ValueError('Target crop dimensions differ: not a pixel-aligned comparison')
        w,h=old.size; w//=2
        target=old.crop((0,0,w,h)); newer_target=new.crop((0,0,w,h))
        if not np.array_equal(np.asarray(target),np.asarray(newer_target)):
            raise ValueError('Audit targets differ: comparison must use identical foreground pixels')
        tile=Image.new('RGB',(w*3,h+34),'white')
        tile.paste(target,(0,34));tile.paste(old.crop((w,0,w*2,h)),(w,34));tile.paste(new.crop((w,0,w*2,h)),(w*2,34))
        draw=ImageDraw.Draw(tile)
        draw.text((8,8),f'Frame {i}: source target',fill='black')
        draw.text((w+8,8),'Previous Fidelity',fill='black')
        draw.text((w*2+8,8),'New Fidelity',fill='black')
        tile.save(output/f'comparison_{i:04d}.png')
        tile.thumbnail((900,550))
        tiles.append(tile)
    if tiles:
        contact=Image.new('RGB',(max(t.width for t in tiles),sum(t.height for t in tiles)),'#ddd')
        y=0
        for tile in tiles:
            contact.paste(tile,(0,y));y+=tile.height
        contact.save(output/'comparison.png')
    (output/'comparison.json').write_text(json.dumps(receipt,indent=2))
    print(json.dumps(receipt,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--before',type=Path,required=True)
    parser.add_argument('--after',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    compare(args.before,args.after,args.output)
