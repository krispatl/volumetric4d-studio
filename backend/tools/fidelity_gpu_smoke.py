"""Synthetic 400k-primitive Fidelity capacity check, not an image-quality benchmark.

Takes Studio's GPU lock. Exercises full 2K supervision and a 768px crop whose
intrinsics retain 4K pixel density, including native CUDA backward and Adam.
"""
import json
import sys
from contextlib import closing
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.jobs import FileLock
from app.paths import SESSIONS_ROOT


def main():
    with closing(FileLock(SESSIONS_ROOT/".gpu.lock")):
        import numpy as np
        import torch
        from app.workers.gsplat_runtime import get_rasterization
        from app.workers.spacetime_model import SpacetimeModel
        from app.workers.spacetime_refine import AdaptiveRefiner
        from app.workers.smplx_photometric import _dssim
        from app.workers.fidelity_training import foreground_spill_loss, fidelity_scale_loss
        rasterize=get_rasterization()
        rng=np.random.default_rng(42)
        rows=np.zeros((400000,28),np.float32)
        rows[:,:3]=rng.uniform([-.4,-.75,1.9],[.4,.75,2.1],(len(rows),3))
        rows[:,3:6]=[.05,0,0]
        rows[:,9]=1;rows[:,10:13]=[.002,.003,.0006]
        rows[:,13:16]=rng.uniform(.1,.9,(len(rows),3))
        rows[:,25]=.6;rows[:,26]=np.repeat(np.linspace(0,2,20),20000);rows[:,27]=.08
        torch.cuda.reset_peak_memory_stats()
        scene=SpacetimeModel(rows,"cuda")
        priors={name:p.detach().clone() for name,p in scene.named_parameters()}
        with torch.no_grad():
            scene.log_scales.add_(np.log(1.5))  # Exercise the nonzero growth penalty.
        optimizer=torch.optim.Adam(scene.parameters(),lr=.0001)
        refiner=AdaptiveRefiner(len(rows),"cuda",400000)
        view=torch.eye(4,device="cuda")
        cases=[]
        for name,w,h,k in [
            ("2048px full target",2048,2048,[[1000,0,1024],[0,1000,1024],[0,0,1]]),
            ("4K-density detail crop",768,768,[[2000,0,384],[0,2000,440],[0,0,1]]),
        ]:
            optimizer.zero_grad(set_to_none=True)
            image,alpha,info=scene.render(rasterize,1.,view,torch.tensor(k,device="cuda",dtype=torch.float32),w,h,
                                         absgrad=True,return_info=True)
            matte=torch.zeros_like(alpha);matte[:,h//5:4*h//5,w//4:3*w//4]=1
            target=torch.full_like(image,.25)*matte
            halo=foreground_spill_loss(alpha,matte)
            growth=fidelity_scale_loss(scene,priors)
            loss=.8*(image-target).abs().mean()+.15*_dssim(image,target)+.3*(alpha-matte).abs().mean()
            loss=loss+.12*halo+.01*growth
            loss=loss+.4*(scene.means-priors['means']).square().mean()
            loss.backward()
            assert torch.isfinite(loss) and all(p.grad is not None and torch.isfinite(p.grad).all() for p in scene.parameters())
            refiner.observe(info,scene.at(1.)[1].detach());optimizer.step()
            cases.append(dict(name=name,render_size=[w,h],loss=float(loss.detach()),
                halo_loss=float(halo.detach()),growth_loss=float(growth.detach()),observed=int((refiner.observations>0).sum())))
            del image,alpha,info,loss,target,matte,halo,growth
        print(json.dumps(dict(synthetic=True,point_count=len(rows),gpu=torch.cuda.get_device_name(),cases=cases,
            peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
            peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20),indent=2))


if __name__=="__main__":
    main()
