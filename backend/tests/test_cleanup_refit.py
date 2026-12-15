import numpy as np
import pytest
import torch
from PIL import Image
from app.workers import fidelity_finish as finish
from app.workers.spacetime_model import SpacetimeModel


@pytest.mark.parametrize('version',[2,3])
def test_real_finisher_control_flow_with_cpu_raster_fixture(tmp_path,monkeypatch,version):
    monkeypatch.setattr('app.pipeline.fidelity_preprocess.require_space',lambda *a:None)
    original_tensor=torch.as_tensor
    def tensor(*a,**kw):
        kw.pop('device',None);return original_tensor(*a,**kw)
    monkeypatch.setattr(torch,'as_tensor',tensor)
    monkeypatch.setattr(finish,'SpacetimeModel',lambda rows,device:SpacetimeModel(rows))
    monkeypatch.setattr('app.workers.gsplat_runtime.get_rasterization',lambda:None)
    def render(self,*a,**kw):
        opacity=self.opacity_logits.sigmoid().mean().expand(1,8,8,1)
        return self.colors.mean(0)[None,None,None].expand(1,8,8,3)*opacity,opacity
    monkeypatch.setattr(SpacetimeModel,'render',render)
    path=tmp_path/'frame.png';Image.new('RGB',(8,8),(80,80,80)).save(path)
    rows=np.zeros((2,28),np.float32);rows[:,9]=1;rows[:,10:13]=.01;rows[:,13:16]=.3
    rows[:,25]=.8;rows[:,27]=.05
    cameras=[(np.eye(4,dtype=np.float32),np.eye(3,dtype=np.float32))]
    config=finish.FinishConfig(version=version,iterations=3,mobile=True,render_size=64,detail_size=64,patch_size=64)
    result,report=finish.refit(rows,[path],[np.ones((8,8),np.float32)],cameras,[0],30,tmp_path/'fit',config)
    assert np.isfinite(result).all() and (tmp_path/'fit/optimizer.pt').exists()
    resumed,again=finish.refit(rows,[path],[np.ones((8,8),np.float32)],cameras,[0],30,tmp_path/'fit',config)
    assert np.array_equal(result,resumed) and again['resumed_from_step']==3
