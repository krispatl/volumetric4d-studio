import io
import json
from pathlib import Path
import zipfile
import numpy as np
import pytest

from app import paths
from app.workers.spacetime_model import save_model, load_model, MAX_POINTS
from app.workers.spacetime_train import fidelity_candidate_config
from app.workers.fidelity_training import crop_target, detail_focus_points
from app.unity_export import unity_bundle, temporal_counts


def rows(count=12):
    r=np.zeros((count,28),np.float32);r[:,9]=1;r[:,10:13]=.01;r[:,13:16]=.5
    r[:,25]=.8;r[:,26]=np.linspace(0,2,count);r[:,27]=.08
    return r


def test_workspace_keeps_legacy_and_rejects_escape(tmp_path,monkeypatch):
    local=tmp_path/'local';remote=tmp_path/'large';local.mkdir()
    monkeypatch.setattr(paths,'FIDELITY_WORK_ROOT',remote)
    sid='a'*12
    assert paths.session_dir(sid,local)==local/sid
    allocated=paths.allocate_fidelity_workspace(sid,local)
    assert allocated==remote/sid and paths.session_dir(sid,local)==allocated
    with pytest.raises(FileExistsError):paths.allocate_fidelity_workspace(sid,local)
    (local/sid/'workspace.json').write_text(json.dumps({'version':1,'path':str(tmp_path)}))
    with pytest.raises(ValueError):paths.session_dir(sid,local)
    with pytest.raises(ValueError):paths.session_dir('../escape',local)


@pytest.mark.parametrize('budget',[400000,800000,1200000])
def test_candidate_configuration(budget):
    config=fidelity_candidate_config(budget)
    assert config.max_points==budget and config.fidelity_revision==5
    assert config.appearance_degree==0 and config.detail_focus
    assert config.max_points<=MAX_POINTS


def test_full_master_export_preserves_every_byte(tmp_path):
    path=tmp_path/'scene.4dgs';save_model(path,rows(),30,2)
    for budget in ('32k','64k','128k'):
        with zipfile.ZipFile(io.BytesIO(unity_bundle(path,'pico-active-'+budget))) as z:
            assert z.read('Capture/model.bytes')==path.read_bytes()
            manifest=json.loads(z.read('Capture/manifest.json'))
            assert manifest['stored_points']==12 and not manifest['reduced']
            assert manifest['format']=='volumetric4d.unity-bundle.v2'
            assert not manifest['headset_tested']


def test_temporal_count_is_not_whole_clip_count():
    counts=temporal_counts(rows(1000),2)
    assert 0<counts['maximum']<1000


def test_bundle_capture_identity_matches_metadata(tmp_path):
    path=tmp_path/'scene.4dgs';save_model(path,rows(),30,2)
    capture=dict(id='a'*12,name='Performer',source_session_id='b'*12,start_seconds=5,duration_seconds=12)
    with zipfile.ZipFile(io.BytesIO(unity_bundle(path,'pico-active-64k',capture=capture))) as archive:
        assert json.loads(archive.read('Capture/identity.json'))==capture
        assert json.loads(archive.read('Capture/manifest.json'))['capture']==capture


def test_headset_gate_rejects_update_fps_and_missing_worn_confirmation():
    from datetime import datetime,timedelta,timezone
    from tools.headset_gate import audit
    start=datetime(2026,10,16,tzinfo=timezone.utc)
    rows=[dict(capture='a'*12,build='renderer-1',budget=65536,utc=(start+timedelta(seconds=10*i)).isoformat(),
               interval_s=10,ready_s=10,presence_s=10,six_dof=True,cpu_p99_ms=8,xr_app_gpu_p99_ms=9,
               xr_compositor_gpu_p99_ms=1,refresh_hz=72,xr_dropped_reports=[0]*720) for i in range(60)]
    assert audit(rows,worn_confirmed=True)['profiles'][0]['timing_gate_passed']
    assert not audit(rows)['profiles'][0]['timing_gate_passed']
    assert not audit(rows)['release_approved']
    rows[4]['xr_app_gpu_p99_ms']=None;rows[4]['updateFps']=1000
    assert not audit(rows,worn_confirmed=True)['profiles'][0]['timing_gate_passed']


def test_roi_coordinates_and_bounded_crop():
    pose={'landmarks_image':[[.5,.5,0,.9]]*33}
    focus=detail_focus_points(pose,(720,1280),(100,200),(.5,.5))
    np.testing.assert_allclose(focus[0],[130,220])
    assert detail_focus_points({},(1,1),(0,0),(1,1))==[]
    rgb=np.ones((100,200,3),np.float32);alpha=np.ones((100,200),np.float32);k=np.eye(3)
    target=crop_target((rgb,alpha,k,200,100),np.random.default_rng(5),64,[[199,99]])
    assert target[0].shape==(64,64,3) and target[3:]==(64,64)


def test_detail_metrics_reward_matching_source_not_noise():
    import torch
    from app.workers.fidelity_metrics import foreground_ssim,detail_gradient_loss
    target=torch.rand(1,32,32,3);alpha=torch.ones(1,32,32,1)
    assert abs(float(foreground_ssim(target,target,alpha))-1)<1e-5
    assert float(detail_gradient_loss(target,target,alpha))==0
    assert float(detail_gradient_loss(torch.rand_like(target),target,alpha))>.1


def test_async_checkpoint_freezes_state_and_flushes(tmp_path,monkeypatch):
    import torch
    from app.workers.fidelity_training import submit_checkpoint,flush_checkpoint,read_checkpoint
    monkeypatch.setattr('app.pipeline.fidelity_preprocess.require_space',lambda *args:None)
    path=tmp_path/'snapshot.pt';value=torch.ones(32)
    assert submit_checkpoint(path,dict(version=1,identity='frozen',value=value),force=True)
    value.zero_();flush_checkpoint(path)
    assert torch.equal(read_checkpoint(path,'frozen')['value'],torch.ones(32))


def test_sequential_observations_preserve_pixels_and_skip_identical_writes(tmp_path):
    from PIL import Image
    from app.pipeline.fidelity_preprocess import save_sequential
    pixels=np.random.default_rng(4).integers(0,65535,(64,64),dtype=np.uint16)
    path=tmp_path/'alpha.png';save_sequential(Image.fromarray(pixels),path,compress_level=2)
    before=path.stat().st_mtime_ns;save_sequential(Image.fromarray(pixels),path,compress_level=2)
    assert path.stat().st_mtime_ns==before
    np.testing.assert_array_equal(np.asarray(Image.open(path)),pixels)


def test_rebuild_route_preserves_source_and_deduplicates(tmp_path,monkeypatch):
    import asyncio
    from types import SimpleNamespace
    from fastapi import HTTPException
    from app import main,db
    from app.jobs import JobManager
    local=tmp_path/'sessions';remote=tmp_path/'large';local.mkdir()
    monkeypatch.setattr(paths,'FIDELITY_WORK_ROOT',remote);monkeypatch.setattr(main,'FIDELITY_WORK_ROOT',remote)
    monkeypatch.setattr(main,'SESSIONS_ROOT',local);monkeypatch.setattr(db,'DB_PATH',tmp_path/'test.db')
    monkeypatch.setattr(main,'jobs',JobManager());monkeypatch.setattr(main.shutil,'disk_usage',lambda _:SimpleNamespace(free=20*1024**3))
    async def run():
        await db.init_db();conn=await db.get_db();sid='a'*12
        video=tmp_path/'source.mp4';video.write_bytes(b'untouched')
        await db.create_session(conn,sid,'Original','2026-10-16','upload')
        await db.update_session(conn,sid,status='complete',video_path=str(video),meta={
            'start_seconds':5,'duration_seconds':12,'subject_point':{'x':.4,'y':.5},'refine_from':'b'*12})
        await db.delete_session(conn,sid)  # Rebuild retained source without restoring it.
        before=await db.get_session(conn,sid)
        a,b=await asyncio.gather(*(main.rebuild_fidelity(sid,main.FidelityRebuildBody()) for _ in range(2)))
        assert a['id']==b['id']!=sid
        meta=json.loads(a['meta_json']);assert meta['start_seconds']==5 and meta['duration_seconds']==12
        assert 'refine_from' not in meta and meta['rebuild_from']==sid
        assert paths.session_dir(a['id'],local).parent==remote
        assert await db.get_session(conn,sid)==before and video.read_bytes()==b'untouched'
        with pytest.raises(HTTPException):await main.rebuild_fidelity(sid,main.FidelityRebuildBody(point_budget=10))
        await conn.close()
    asyncio.run(run())


def test_oom_retry_preserves_budget_and_reduces_only_patch(monkeypatch,tmp_path):
    import torch
    import app.workers.spacetime_train as training
    seen=[]
    def fake(paths,masks,poses,output,fps,config,progress,patch):
        seen.append((config.max_points,patch))
        if len(seen)==1:raise torch.cuda.OutOfMemoryError('test pressure')
        return {'ok':True}
    monkeypatch.setattr(training,'_train_native_4d',fake)
    assert training.train_native_4d([],[],[],tmp_path,config=fidelity_candidate_config(1200000))=={'ok':True}
    assert seen==[(1200000,768),(1200000,512)]


@pytest.mark.parametrize('version',[1,2])
def test_sam_cache_reuse_invalidation_and_heldout_interpolation(tmp_path,monkeypatch,version):
    from dataclasses import replace
    from PIL import Image
    import app.workers.geometry_provider as geometry
    runtime={name:str(tmp_path/name) for name in ('python','repo','checkpoint','mhr')}
    for path in runtime.values():Path(path).write_bytes(b'fixture')
    monkeypatch.setattr(geometry,'sam_runtime',lambda:runtime)
    monkeypatch.setattr('torch.cuda.empty_cache',lambda:None)
    images=[]
    for i in range(3):
        path=tmp_path/f'image-{i}.png';Image.new('RGB',(16,16)).save(path);images.append(path)
    config=replace(fidelity_candidate_config(400000),geometry_cache=str(tmp_path/'geometry'))
    calls=[]
    def worker(command,**kwargs):
        request=json.loads(Path(command[-1]).read_text());calls.append(request)
        output=Path(request['output']);verts=np.zeros((2,3,3),np.float32);verts[1,:,0]=.2
        joints=np.zeros((2,70,3),np.float32);joints[1,:,0]=.2
        translations=np.array([[0,0,2],[0,0,2]],np.float32);faces=np.array([[0,1,2]])
        if version==2:
            np.savez(output/'geometry.npz',indices=[0,2],vertices=verts,joints=joints,
                     translations=translations,faces=faces,focal=10.)
        else:
            for n,i in enumerate((0,2)):
                np.savez(output/f'frame_{i:04d}.npz',vertices=verts[n],joints=joints[n],
                         translation=translations[n],faces=faces,focal=10.)
        (output/'receipt.json').write_text(json.dumps(dict(version=version,identity=request['identity'])))
    monkeypatch.setattr(geometry.subprocess,'run',worker)
    def run():return geometry.prepare_sam_observations(images,[np.ones((16,16))]*3,[],[0,2],[1],config,lambda *_:None)
    _,fits,cameras,train,held=run()
    assert train==[0,2] and held==[1] and len(calls)==1
    assert [f['index'] for f in calls[0]['frames']]==[0,2]  # Never infer on held-out RGB.
    np.testing.assert_allclose(fits[1].vertices,(fits[0].vertices+fits[2].vertices)/2)
    assert cameras[0] is cameras[2]
    run();assert len(calls)==1
    Path(runtime['checkpoint']).write_bytes(b'changed weights')
    run();assert len(calls)==2
    if version==2:
        path=Path(config.geometry_cache)/'geometry.npz'
        with np.load(path) as archive:data={k:archive[k] for k in archive.files}
        data['indices']=np.array([2,0]);np.savez(path,**data)
        with pytest.raises(ValueError,match='indices'):run()
