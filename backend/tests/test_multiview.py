import asyncio
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import db,main,multicam,paths
from app.camera_calibration import board,detect,solve,fingerprint
from app.workers.multiview_geometry import project,triangulate,hull_seed
from app.workers.multiview_train import observation_split,Targets,summarize_evaluation


def rig():
    k=np.array([[720.,0,480],[0,725.,360],[0,0,1]])
    a=np.eye(4);b=np.eye(4);b[:3,:3]=cv2.Rodrigues(np.array([0.,-.18,0.]))[0];b[:3,3]=[-.45,.015,.08]
    return {key:dict(intrinsics=k.tolist(),world_to_camera=pose.tolist(),distortion=[.01,-.015,.001,-.001,0],image_size=[960,720]) for key,pose in [('a',a),('b',b)]}


def board_observations(count=48,static=False):
    cameras=rig();target=board();obj=target.getChessboardCorners();observations={key:{} for key in cameras}
    rng=np.random.default_rng(17)
    for i in range(count):
        r=np.zeros(3) if static else rng.uniform(-.65,.65,3)
        t=np.array([-.14,-.1,1.2]) if static else np.array([rng.uniform(-.4,.5),rng.uniform(-.4,.3),rng.uniform(1.,1.6)])
        rotated=cv2.Rodrigues(r)[0]
        for key,c in cameras.items():
            pose=np.asarray(c['world_to_camera']);rr=pose[:3,:3]@rotated;tt=pose[:3,:3]@t+pose[:3,3]
            xy=cv2.projectPoints(obj,cv2.Rodrigues(rr)[0],tt,np.asarray(c['intrinsics']),np.asarray(c['distortion']))[0].reshape(-1,2)
            observations[key][i]=dict(ids=list(range(24)),xy=xy.tolist())
    return observations,cameras


def test_board_detection_and_metric_calibration():
    target=board();picture=target.generateImage((1400,1000),marginSize=0,borderBits=1)
    picture=cv2.copyMakeBorder(picture,60,60,60,60,cv2.BORDER_CONSTANT,value=255)
    found=detect(picture,target)
    assert len(found['ids'])==24
    observations,cameras=board_observations()
    calibration,audit=solve(observations,{key:c['image_size'] for key,c in cameras.items()},.04)
    assert audit['passed'] and audit['cameras']['b']['stereo_held_out_views']>=3
    for key,camera in cameras.items():
        assert np.allclose(calibration['cameras'][key]['intrinsics'],camera['intrinsics'],atol=.1)
        assert np.allclose(calibration['cameras'][key]['world_to_camera'],camera['world_to_camera'],atol=.001)
    assert audit['cameras']['b']['stereo_held_out_p95_px']<.01


def test_calibration_rejects_static_board_and_bad_synchronization():
    observations,cameras=board_observations(static=True)
    with pytest.raises(ValueError):solve(observations,{k:c['image_size'] for k,c in cameras.items()},.04)
    observations,cameras=board_observations()
    observations['b']={i:observations['b'][(i+1)%48] for i in range(48)}
    with pytest.raises(ValueError,match='rig check failed'):solve(observations,{k:c['image_size'] for k,c in cameras.items()},.04)


def test_triangulation_uses_both_views_and_rejects_wrong_person():
    cameras=rig();rng=np.random.default_rng(9);points=rng.uniform([-.3,-.8,2.],[.3,.8,2.4],(33,3));poses={}
    for key,c in cameras.items():
        pose=np.array(c['world_to_camera']);xy=cv2.projectPoints(points,cv2.Rodrigues(pose[:3,:3])[0],pose[:3,3],np.array(c['intrinsics']),np.array(c['distortion']))[0].reshape(-1,2)
        row=np.column_stack([xy/np.array(c['image_size']),np.zeros(33),np.ones(33)])
        poses[key]={'landmarks_image':row.tolist()}
    result,error=triangulate(poses,cameras)
    assert np.allclose(result,points,atol=1e-4) and error<.001
    for row in poses['b']['landmarks_image']:row[1]+=.15
    with pytest.raises(ValueError,match='consistent'):triangulate(poses,cameras)


def test_heldout_times_are_excluded_in_every_camera():
    views={key:dict(frame_paths=list(range(12)),poses=[{'detected':True} for _ in range(12)]) for key in ('a','b')}
    train,held=observation_split(views)
    assert held==[4,9] and not set(train)&set(held)
    views['b']['frame_paths'].pop()
    with pytest.raises(ValueError):observation_split(views)


def test_hull_intersects_every_silhouette():
    cameras=rig();targets={}
    for key,c in cameras.items():
        c['distortion']=[0]*5;alpha=np.ones((720,960),np.float32);rgb=np.ones((720,960,3),np.float32)*.4
        targets[key]=(rgb,alpha)
    points,_,_=hull_seed(targets,cameras,([-.2,-.2,2],[.2,.2,2.4]),1000,np.random.default_rng(1),24)
    assert len(points)>64
    targets['b']=(targets['b'][0],np.zeros((720,960),np.float32))
    with pytest.raises(ValueError,match='silhouettes'):hull_seed(targets,cameras,([-.2,-.2,2],[.2,.2,2.4]),1000,np.random.default_rng(1),24)


@pytest.fixture
def api(tmp_path,monkeypatch):
    monkeypatch.setattr(db,'DB_PATH',tmp_path/'db.sqlite');monkeypatch.setattr(multicam,'ROOT',tmp_path/'media')
    monkeypatch.setattr(paths,'SESSIONS_ROOT',tmp_path/'sessions');monkeypatch.setattr(paths,'FIDELITY_WORK_ROOT',tmp_path/'jobs')
    asyncio.run(db.init_db())
    client=TestClient(main.app)
    async def add(name,calibrated):
        conn=await multicam.connect();take_id=name*12;directory=multicam.ROOT/take_id;directory.mkdir(parents=True)
        cameras={};marks={}
        for index,c in enumerate(rig().values()):
            key=(name+str(index))*6;file=directory/(key+'.mp4');file.write_bytes(b'fixture')
            cameras[key]=c;marks[key]=0
            meta=dict(width=960,height=720,fps=10,duration_seconds=2,label=key,suffix='.mp4',filename='fixture.mp4',sha256='not-used',bytes=7)
            await conn.execute("INSERT INTO multi_cameras VALUES(?,?,'ready',?)",(key,take_id,json.dumps(meta)))
        settings=dict(start_seconds=0,duration_seconds=1,sync_marks=marks,calibration=dict(convention='opencv_world_to_camera_metres',cameras=cameras))
        if calibrated:settings['calibration_audit']=dict(passed=True,method='charuco_fixed_rig_v1',cameras={})
        await conn.execute('INSERT INTO multi_takes VALUES(?,?,?,0,?)',(take_id,name,'2026-10-20',json.dumps(settings)));await conn.commit();await conn.close()
        return take_id,list(cameras)
    return client,add,tmp_path


def test_queue_frozen_multiview_job_guards_mapping_dedup_and_preserves_mono(api):
    client,add,root=api;source,source_ids=asyncio.run(add('a',True));take,ids=asyncio.run(add('b',False))
    body=dict(revision=0,subjects={key:dict(x=.5,y=.5) for key in ids},setup_and_sync_confirmed=True,point_budget=400000)
    assert client.post(f'/multicam/takes/{take}/reconstruct',json=body).status_code==422
    mapping=dict(zip(ids,source_ids))
    assert client.post(f'/multicam/takes/{take}/apply-calibration',json=dict(revision=0,source_take=source,camera_map=mapping,setup_unchanged=False)).status_code==422
    applied=client.post(f'/multicam/takes/{take}/apply-calibration',json=dict(revision=0,source_take=source,camera_map=mapping,setup_unchanged=True))
    assert applied.status_code==200,applied.text
    assert applied.json()['joint_reconstruction_available']
    assert client.post(f'/multicam/takes/{take}/reconstruct',json=body).status_code==409
    body['revision']=1
    result=client.post(f'/multicam/takes/{take}/reconstruct',json=body)
    assert result.status_code==200,result.text
    session_id=result.json()['session_id'];snapshot=json.loads((root/'jobs'/session_id/'multicam-input.json').read_text())
    assert len(snapshot['cameras'])==2 and snapshot['subjects']==body['subjects']
    again=client.post(f'/multicam/takes/{take}/reconstruct',json=body).json()
    assert again['reused'] and again['session_id']==session_id
    async def check():
        conn=await db.get_db();rows=await db.list_sessions(conn);await conn.close();return rows
    rows=asyncio.run(check());assert len(rows)==1 and rows[0]['source']=='multicam'
    assert json.loads(rows[0]['meta_json'])['multicam_identity']==fingerprint(snapshot)
    body['subjects'].pop(ids[1]);assert client.post(f'/multicam/takes/{take}/reconstruct',json=body).status_code==422


def test_json_cannot_forge_measured_evidence_and_calibration_clear_invalidates(api):
    client,add,_=api;take,ids=asyncio.run(add('c',True))
    current=client.get(f'/multicam/takes/{take}').json()
    payload=dict(revision=0,start_seconds=0,duration_seconds=1,sync_marks={key:0 for key in ids},calibration=None)
    saved=client.put(f'/multicam/takes/{take}/alignment',json=payload).json()
    assert not saved['joint_reconstruction_available']
    payload.update(revision=1,calibration=current['settings']['calibration'])
    saved=client.put(f'/multicam/takes/{take}/alignment',json=payload).json()
    assert not saved['joint_reconstruction_available']
    oversized=b' '*65537
    for action in ('calibrate','apply-calibration','reconstruct'):
        assert client.post(f'/multicam/takes/{take}/{action}',content=oversized).status_code==413


def test_prepare_resamples_all_cameras_and_checks_original_identity(tmp_path,monkeypatch):
    import hashlib
    from app.pipeline.multicam_pipeline import prepare
    from app.pipeline import fidelity_preprocess
    seen=[];cameras=[]
    for key,fps in [('a',30),('b',24)]:
        path=tmp_path/(key+'.mp4');path.write_bytes(key.encode())
        cameras.append(dict(id=key,fps=fps,path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    def selected(path,work,start,duration,point,fidelity,progress,*,target_fps):
        seen.append((path.stem,start,target_fps,point));return {'fps':target_fps}
    monkeypatch.setattr(fidelity_preprocess,'run_selected',selected)
    snapshot=dict(cameras=cameras,settings=dict(start_seconds=.2,duration_seconds=1,sync_marks={'a':1,'b':2}),subjects={'a':{'x':.4,'y':.5},'b':{'x':.6,'y':.5}})
    views,fps=prepare(snapshot,tmp_path,lambda *_:None)
    assert set(views)=={'a','b'} and fps==24
    assert seen==[('a',1.2,24,snapshot['subjects']['a']),('b',2.2,24,snapshot['subjects']['b'])]
    Path(cameras[1]['path']).write_bytes(b'changed')
    with pytest.raises(ValueError,match='Original camera'):prepare(snapshot,tmp_path,lambda *_:None)


def test_multicam_pipeline_routes_only_to_perspective_trainer(tmp_path,monkeypatch):
    from unittest.mock import AsyncMock
    from app.pipeline import multicam_pipeline as pipeline
    from app.workers import multiview_train,spacetime_train,fidelity_delivery
    work=tmp_path/'capture';work.mkdir();snapshot=dict(settings={'calibration':{'cameras':rig()}},point_budget=400000)
    (work/'multicam-input.json').write_text(json.dumps(snapshot))
    monkeypatch.setattr(pipeline,'session_dir',lambda *_:work)
    monkeypatch.setattr(pipeline,'prepare',lambda *args:({'a':1,'b':2},24))
    calls=[]
    def train(views,cameras,output,fps,identity,config,progress):
        assert set(views)==set(cameras)=={'a','b'} and fps==24 and config.fidelity
        calls.append(True);output.mkdir();(output/'scene.4dgs').write_bytes(b'test-export')
    monkeypatch.setattr(multiview_train,'train_multiview',train)
    def wrong(*_args,**_kwargs):raise AssertionError('Monocular path must not run')
    monkeypatch.setattr(spacetime_train,'train_native_4d',wrong);monkeypatch.setattr(fidelity_delivery,'finish_capture',wrong)
    update=AsyncMock();monkeypatch.setattr(pipeline,'_update',update);monkeypatch.setattr(pipeline.hub,'broadcast',AsyncMock())
    asyncio.run(pipeline.run_multicam(dict(id='capture',meta_json=json.dumps({'multicam_identity':fingerprint(snapshot)}))))
    assert calls==[True] and update.call_args.kwargs['status']=='complete'


def test_target_cache_preserves_pixels_and_crops_intrinsics(tmp_path):
    from PIL import Image
    path=tmp_path/'frame.png';rgb=np.full((48,64,3),128,np.uint8);Image.fromarray(rgb).save(path)
    alpha=np.ones((48,64),np.float32)*.5
    camera=dict(intrinsics=[[50,0,32],[0,50,24],[0,0,1]],world_to_camera=np.eye(4).tolist(),image_size=[64,48],distortion=[0]*5)
    targets=Targets({'a':dict(frame_paths=[path],masks=[alpha])},{'a':camera})
    first=targets.get('a',0,32);second=targets.get('a',0,32)
    assert first is second and targets.get.cache_info().hits==1
    assert first[0].shape==(24,32,3) and np.allclose(first[0],128/255*.5)
    assert np.allclose(first[2],[[25,0,16],[0,25,12],[0,0,1]])


def test_multiview_metrics_keep_camera_evidence_and_average_observations():
    rows=[dict(camera=camera,frame=4,loss=loss,masked_psnr_db=psnr,foreground_ssim=.8,
               alpha_iou=iou,boundary_f1_2px=.7,alpha_spill_per_foreground_pixel=.01)
          for camera,loss,psnr,iou in [('a',.1,30,.9),('b',.2,20,.7)]]
    summary=summarize_evaluation(rows)
    assert summary['frames']==rows and summary['masked_psnr_db']==25
    assert summary['alpha_iou']==pytest.approx(.8) and summary['loss']==pytest.approx(.15)
    with pytest.raises(ValueError):summarize_evaluation([])
