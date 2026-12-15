import asyncio
import hashlib
import io
import json
import zipfile
from pathlib import Path
from unittest.mock import AsyncMock,patch
import numpy as np
import pytest
import torch
from fastapi import HTTPException
from app import db,main
from app.pipeline import orchestrator
from app.workers.fidelity_finish import FinishConfig,constrain,observation_loss,refit
from app.workers.spacetime_model import SpacetimeModel,save_model
from app.unity_export import coverage_representatives,mobile_lod,unity_bundle


def rows(n=12):
    r=np.zeros((n,28),np.float32);r[:,9]=1;r[:,10:13]=.01;r[:,13:16]=.5
    r[:,25]=.5;r[:,26]=np.linspace(0,2,n);r[:,27]=.06
    return r


def test_finish_bounds_tighten_without_changing_original():
    r=rows();scene=SpacetimeModel(r)
    original={k:v.detach().clone() for k,v in scene.named_parameters()}
    with torch.no_grad():
        scene.log_scales.fill_(1);scene.colors.fill_(5);scene.sh_rest.fill_(1)
        scene.time_centers.add_(1);scene.log_time_scales.fill_(-20)
    constrain(scene,original,24,FinishConfig())
    result=scene.rows()
    assert np.all(result[:,10:13]<=.008501) and np.all(result[:,10:13]>=.0002)
    assert np.all(result[:,13:16]<=1) and not result[:,16:25].any()
    assert np.max(np.abs(result[:,26]-r[:,26]))<=.25/24+1e-6
    assert np.min(result[:,27])>=.75/24-1e-6
    assert torch.allclose(original['log_scales'].exp(),torch.tensor(r[:,10:13]))


def test_observation_loss_penalizes_halo_and_is_finite_for_empty_alpha():
    a=torch.zeros(1,16,16,1);a[:,4:12,4:12]=1
    target=a.expand(-1,-1,-1,3)*.5
    perfect=observation_loss(target,a,target,a)
    halo=observation_loss(target,torch.ones_like(a),target,a)
    assert perfect<halo and torch.isfinite(halo)
    assert torch.isfinite(observation_loss(target,a,target,torch.zeros_like(a)))


def test_invalid_finish_settings_rejected_before_gpu(tmp_path):
    for config in [FinishConfig(iterations=0),FinishConfig(scale_limit=0),FinishConfig(scale_limit=float('nan'))]:
        with pytest.raises(ValueError):refit(rows(),[],[],[],[0],24,tmp_path,config)


def test_finisher_resume_restores_optimizer_and_rng(tmp_path,monkeypatch):
    # Tiny CPU fixture tests optimizer/RNG state, not workstation disk capacity.
    # Production space guards have their own explicit regression tests.
    monkeypatch.setattr('app.pipeline.fidelity_preprocess.require_space',lambda *args:None)
    # CPU/differentiable stand-in isolates the checkpoint contract; real CUDA
    # rendering is covered by the same-clip production job and visual audit.
    import app.workers.fidelity_finish as finish
    from app.workers.fidelity_training import read_checkpoint
    from PIL import Image
    old_as_tensor=torch.as_tensor
    def cpu_tensor(*args,**kwargs):
        kwargs.pop('device',None);return old_as_tensor(*args,**kwargs)
    monkeypatch.setattr(torch,'as_tensor',cpu_tensor)
    def cpu_scene(r,device):return SpacetimeModel(r,'cpu')
    monkeypatch.setattr(finish,'SpacetimeModel',cpu_scene)
    def render(self,*args,**kwargs):
        alpha=self.opacity_logits.sigmoid().mean().expand(1,8,8,1)
        return self.colors.mean(0).view(1,1,1,3).expand(1,8,8,3)*alpha,alpha
    monkeypatch.setattr(SpacetimeModel,'render',render)
    monkeypatch.setattr('app.workers.gsplat_runtime.get_rasterization',lambda:None)
    monkeypatch.setattr(finish,'observation_loss',lambda im,pa,target,a:(im-target).square().mean()+(pa-a).square().mean())
    paths=[];masks=[]
    for i in range(2):
        path=tmp_path/f'{i}.png';Image.new('RGB',(8,8),(100+i*50,70,50)).save(path)
        paths.append(path);masks.append(np.ones((8,8),np.float32))
    cameras=[(np.eye(4,dtype=np.float32),np.eye(3,dtype=np.float32))]*2
    config=FinishConfig(iterations=450,mobile=True,scale_limit=1.4,render_size=64,detail_size=64,patch_size=64)
    def interrupt(p,m):
        if p==1:raise InterruptedError('Simulated cancellation after checkpoint')
    with pytest.raises(InterruptedError):refit(rows(4),paths,masks,cameras,[0,1],24,tmp_path/'resume',config,interrupt)
    resumed,report=refit(rows(4),paths,masks,cameras,[0,1],24,tmp_path/'resume',config)
    direct,_=refit(rows(4),paths,masks,cameras,[0,1],24,tmp_path/'direct',config)
    assert report['resumed_from_step']==400
    assert np.array_equal(resumed,direct)
    with pytest.raises(ValueError):read_checkpoint(tmp_path/'resume/optimizer.pt','wrong identity')


def test_spatial_selection_preserves_thin_remote_regions_deterministically():
    positions=np.zeros((100,3));positions[:,0]=np.linspace(0,.01,100)
    positions[-2:]=[[1,0,0],[0,1,0]];weights=np.ones(100);weights[-2:]=.001
    ids=coverage_representatives(positions,weights,5)
    assert len(ids)==5 and len(set(ids))==5 and {98,99}<=set(ids)
    assert np.array_equal(ids,coverage_representatives(positions,weights,5))
    r=rows(33000);r[:,:3]=np.random.default_rng(4).normal(size=(len(r),3))
    before=r.copy();a,_=mobile_lod(r,32768,2,coverage=True)
    assert len(a)==32768 and np.array_equal(r,before)


def test_bundle_prefers_verified_refit_and_rejects_stale_or_partial(tmp_path):
    source=tmp_path/'scene.4dgs';compact=tmp_path/'pico-quality.4dgs'
    save_model(source,rows(),24,2);r=rows(5);r[:,13]=.7;save_model(compact,r,24,2)
    with pytest.raises(ValueError,match='incomplete'):unity_bundle(source)
    receipt=dict(original_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        model_sha256=hashlib.sha256(compact.read_bytes()).hexdigest(),points=5,
        reduction_method='coverage_plus_source_refit_v1',selection={},optimization={'diagnostic_scope':'in-sample'})
    path=tmp_path/'pico-quality.json';path.write_text(json.dumps(receipt))
    with zipfile.ZipFile(io.BytesIO(unity_bundle(source))) as z:
        assert z.read('Capture/model.bytes')==compact.read_bytes()
        assert json.loads(z.read('Capture/manifest.json'))['reduction_method']==receipt['reduction_method']
    receipt['original_sha256']='stale';path.write_text(json.dumps(receipt))
    with pytest.raises(ValueError,match='does not match'):unity_bundle(source)
    path.write_text('[]')
    with pytest.raises(ValueError,match='does not match'):unity_bundle(source)


def test_refine_route_guards_and_deduplicates_without_changing_parent(tmp_path,monkeypatch):
    monkeypatch.setattr(db,'DB_PATH',tmp_path/'studio.db');monkeypatch.setattr(main,'SESSIONS_ROOT',tmp_path)
    async def run():
        await db.init_db();conn=await db.get_db();sid='a'*12
        with pytest.raises(HTTPException):await main.refine_fidelity('../')
        with pytest.raises(HTTPException):await main.refine_fidelity(sid)
        await db.create_session(conn,sid,'Original','2026-10-16','upload')
        source=tmp_path/sid;(source/'export').mkdir(parents=True);(source/'selected').mkdir()
        for p in ['raw.mp4','export/scene.4dgs','export/fidelity_checkpoint.pt','selected/observations.json']:(source/p).touch()
        report=source/'export/training_report.json';report.write_text(json.dumps({'training_config':{'fidelity':True,'fidelity_revision':3}}))
        await db.update_session(conn,sid,status='complete',video_path=str(source/'raw.mp4'),meta={'reconstruction_mode':'native4d_fidelity'})
        before=await db.get_session(conn,sid)
        with patch.object(main.shutil,'disk_usage',return_value=type('Disk',(),{'free':4*1024**3})()):
            a,b=await asyncio.gather(main.refine_fidelity(sid),main.refine_fidelity(sid))
            assert a['id']==b['id']!=sid and a['status']=='queued'
            assert json.loads(a['meta_json'])['refine_from']==sid
        assert before==await db.get_session(conn,sid)
        await db.update_session(conn,a['id'],status='cancelled')
        with patch.object(main.shutil,'disk_usage',return_value=type('Disk',(),{'free':1})()):
            with pytest.raises(HTTPException) as e:await main.refine_fidelity(sid)
            assert e.value.status_code==507
        report.write_text(json.dumps({'training_config':{'fidelity':False}}))
        with pytest.raises(HTTPException) as e:await main.refine_fidelity(sid)
        assert e.value.status_code==409
        await conn.close()
    asyncio.run(run())


def test_derived_pipeline_skips_reconstruction_and_routes_finish(tmp_path):
    async def run():
        with patch.object(orchestrator,'SESSIONS_ROOT',tmp_path), \
             patch.object(orchestrator,'_update',AsyncMock()) as update, \
             patch.object(orchestrator.hub,'broadcast',AsyncMock()), \
             patch.object(orchestrator.stage_preprocess,'run',AsyncMock()) as pre, \
             patch('app.workers.fidelity_delivery.finish_capture',return_value={}) as finish:
            await orchestrator._run_pipeline('b'*12,Path('source.mp4'),'native4d_fidelity',refine_from='a'*12)
            pre.assert_not_called();finish.assert_called_once()
            assert finish.call_args.args[:2]==(tmp_path/('a'*12),tmp_path/('b'*12))
            assert update.call_args.kwargs['status']=='complete'
    asyncio.run(run())
