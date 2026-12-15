"""Prepare/score matched native-training-camera Unity render evidence (CPU only).

The original checkpoint previews supply real gsplat reference pixels. No GPU
lock is needed; Unity performs its own graphics-only verification separately.
"""
import argparse,json,sys,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from PIL import Image
from app.workers.fidelity_delivery import render_context
from app.workers.smplx_photometric import _load_target
from app.pipeline.fidelity_preprocess import unpack,save_sequential


def prepare(session,output):
    session=session.resolve()
    output.mkdir(parents=True,exist_ok=False)
    report=json.loads((session/'export/training_report.json').read_text())
    finished=report.get('diagnostic_phase')=='all_observations_fit'
    if finished and (report.get('validation_preview_layout')!='target_master_black' or
            report.get('validation_preview_model_sha256')!=hashlib.sha256((session/'export/scene.4dgs').read_bytes()).hexdigest()):
        raise ValueError('Post-finishing reference pixels must be identified by the current master hash; old checkpoint pixels are not its reference')
    context=render_context(session)
    pre=unpack(session/'selected',json.loads((session/'selected/observations.json').read_text()))
    entries=[]
    for i in report['validation_preview_frames']:
        rgb,a,_,(h,w),(cx,cy),(sx,sy)=_load_target(pre['frame_paths'][i],pre['masks'][i],report.get('validation_preview_resolution_max_side',report['metric_resolution_max_side']),precise_alpha=True)
        view,k=context['cameras'][i];view=view.numpy();k=k.numpy().copy()
        k[0,2]-=cx;k[1,2]-=cy;k[0]*=sx;k[1]*=sy
        reference=Image.open(session/f'export/validation_{i:04d}.png').convert('RGB')
        if reference.size!=(w*(2 if finished else 3),h):raise ValueError('Unexpected saved reference layout')
        save_sequential(reference.crop((w,0,w*2,h)),output/f'master-{i}.png')
        save_sequential(reference.crop((0,0,w,h)),output/f'target-{i}.png')
        save_sequential(Image.fromarray(np.uint16(np.rint(a*65535))),output/f'alpha-{i}.png')
        # Training camera: x right, y down, z forward. Unity view: y up, -z forward.
        unity_view=np.diag([1,-1,-1,1])@view@np.diag([1,1,-1,1])
        entries.append(dict(frame=i,time=i/pre['fps'],width=w,height=h,view=unity_view.flatten().tolist(),
                            fx=float(k[0,0]),fy=float(k[1,1]),cx=float(k[0,2]),cy=float(k[1,2])))
    (output/'cameras.json').write_text(json.dumps(dict(model=str(session/'export/scene.4dgs'),floor=context['floor'],frames=entries)))


def srgb_to_linear(value):
    return np.where(value<=.04045,value/12.92,((value+.055)/1.055)**2.4)


def linear_to_srgb(value):
    value=np.maximum(value,0)
    return np.where(value<=.0031308,value*12.92,1.055*value**(1/2.4)-.055)


def source_domain_rgb(rgba):
    """Invert MR linear premultiplication, retaining measured foreground alpha.

    This does not sharpen, align, or recolor pixels. It expresses Unity's actual
    transparent readback in the display-premultiplied convention of gsplat.
    """
    alpha=rgba[...,3:4]
    return linear_to_srgb(srgb_to_linear(rgba[...,:3])/np.maximum(alpha,1e-6))*alpha


def physical_black_rgb(source,alpha):
    alpha=alpha[...,None]
    return linear_to_srgb(srgb_to_linear(np.clip(source/np.maximum(alpha,1e-6),0,1))*alpha)


def score(output,renders=None):
    renders=renders or output
    metadata=renders/'readback.json'
    if metadata.exists() and json.loads(metadata.read_text())!=dict(rgb='srgb_of_linear_premultiplied',alpha='foreground_coverage'):
        raise ValueError('Unknown Unity readback color convention')
    linear_mr=metadata.exists()
    entries=json.loads((output/'cameras.json').read_text())['frames'];results={}
    for budget in (32768,65536,131072):
        rows=[]
        for item in entries:
            i=item['frame'];a=np.asarray(Image.open(output/f'alpha-{i}.png'),np.float32)/65535
            target=np.asarray(Image.open(output/f'target-{i}.png'),np.float32)/255
            master=np.asarray(Image.open(output/f'master-{i}.png'),np.float32)/255
            rgba=np.asarray(Image.open(renders/f'unity-{budget}-{i}.png').convert('RGBA'),np.float32)/255
            mobile=source_domain_rgb(rgba) if linear_mr else rgba[...,:3]
            def psnr(image):return float(-10*np.log10(max(1e-10,float((((image-target)**2)*a[...,None]).sum()/(3*max(a.sum(),1))))))
            m,p=psnr(master),psnr(mobile)
            row=dict(frame=i,master_source_psnr_db=m,unity_source_psnr_db=p,loss_db=m-p)
            if linear_mr:
                ma=np.asarray(Image.open(output/f'master-alpha-{i}.png'),np.float32)/65535
                physical_target=physical_black_rgb(target,a)
                def physical_psnr(image):return float(-10*np.log10(max(1e-10,float((((image-physical_target)**2)*a[...,None]).sum()/(3*max(a.sum(),1))))))
                pm=physical_psnr(physical_black_rgb(master,ma));pu=physical_psnr(rgba[...,:3])
                row.update(master_linear_mr_psnr_db=pm,unity_linear_mr_psnr_db=pu,linear_mr_loss_db=pm-pu)
            rows.append(row)
        results[str(budget)]=dict(frames=rows,passed_all_frames=all(r['loss_db']<=1 and r.get('linear_mr_loss_db',0)<=1 for r in rows),worst_loss_db=max(r['loss_db'] for r in rows),worst_linear_mr_loss_db=max(r.get('linear_mr_loss_db',0) for r in rows))
    scope='Desktop Unity actual MR shader versus frozen gsplat model, matched estimated source cameras. Both source-display and physically linear black compositing must stay within 1 dB. Not headset, stereo, or novel-view proof.' if linear_mr else 'Legacy unnormalized RGB diagnostic; not sufficient for new MR release approval.'
    receipt=dict(scope=scope,model_sha256=json.loads((output/'cameras.json').read_text()).get('model_sha256'),alpha_aware_color_comparison=linear_mr,profiles=results)
    (renders/'image-gate.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','score']);p.add_argument('--session',type=Path)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--renders',type=Path);args=p.parse_args()
    prepare(args.session,args.output) if args.phase=='prepare' else score(args.output,args.renders)
