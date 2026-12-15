import asyncio
import hashlib
import json
import subprocess
from types import SimpleNamespace

import imageio_ffmpeg
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import db, main, multicam


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(db,'DB_PATH',tmp_path/'test.db')
    monkeypatch.setattr(multicam,'ROOT',tmp_path/'angles')
    monkeypatch.setattr(multicam.shutil,'disk_usage',lambda _:SimpleNamespace(free=20*1024**3))
    asyncio.run(db.init_db())
    return TestClient(main.app)


@pytest.fixture
def video(tmp_path):
    path=tmp_path/'clip.mp4'
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-v','error','-f','lavfi','-i',
        'testsrc2=size=64x48:rate=10','-t','2','-c:v','libx264','-pix_fmt','yuv420p',str(path)],check=True)
    return path.read_bytes()


def new(client):
    r=client.post('/multicam/takes',json={'name':'Two angles'})
    assert r.status_code==200,r.text
    return r.json()


def add(client,take,content,label='Front'):
    r=client.post(f"/multicam/takes/{take['id']}/upload?filename=clip.mp4&label={label}",content=content)
    assert r.status_code==200,r.text
    return r.json()


def test_real_upload_alignment_range_and_manifest(client,video):
    take=add(client,new(client),video)
    take=add(client,take,video,'Side')
    cameras=take['cameras']
    assert len(cameras)==2 and all(c['sha256']==hashlib.sha256(video).hexdigest() for c in cameras)
    assert all((c['width'],c['height'])==(64,48) for c in cameras)
    url=f"/multicam/takes/{take['id']}"
    assert client.get(url+'/manifest').status_code==409
    body={'revision':take['revision'],'sync_marks':{c['id']:.2 for c in cameras},'start_seconds':0,'duration_seconds':1}
    saved=client.put(url+'/alignment',json=body)
    assert saved.status_code==200,saved.text
    manifest=client.get(url+'/manifest').json()
    assert manifest['readiness']=='needs_camera_calibration'
    assert manifest['joint_reconstruction_available'] is False
    assert manifest['take']['settings']['sync_marks']==body['sync_marks']
    assert client.put(url+'/alignment',json=body).status_code==409 # stale revision
    media=client.get(url+f"/cameras/{cameras[0]['id']}/video",headers={'Range':'bytes=0-31'})
    assert media.status_code==206 and media.content==video[:32]
    endpoint=url+f"/cameras/{cameras[0]['id']}/video"
    assert client.get(endpoint,headers={'Range':'bytes=-12'}).content==video[-12:]
    assert client.get(endpoint,headers={'Range':'bytes=999999-'}).status_code==416
    assert client.get(endpoint,headers={'Range':'bytes=0-1,5-6'}).status_code==416
    assert client.head(endpoint).headers['content-length']==str(len(video))
    assert client.get('/sessions').json()==[] # No legacy sessions or jobs were created.


def test_calibration_validation_and_invalid_ranges(client,video):
    take=add(client,new(client),video); c=take['cameras'][0]
    body={'revision':take['revision'],'sync_marks':{c['id']:0},'duration_seconds':1}
    url=f"/multicam/takes/{take['id']}/alignment"
    for delta in [{'sync_marks':{}},{'sync_marks':{c['id']:-1}},{'start_seconds':2}, {'duration_seconds':21}]:
        assert client.put(url,json={**body,**delta}).status_code==422
    calibration={'convention':'opencv_world_to_camera_metres','cameras':{c['id']:{
        'intrinsics':[[60,0,32],[0,60,24],[0,0,1]],'world_to_camera':np.eye(4).tolist(),
        'image_size':[64,48],'distortion':[0,0,0,0,0]}}}
    bad=json.loads(json.dumps(calibration));bad['cameras'][c['id']]['world_to_camera'][0][0]=-1
    assert client.put(url,json={**body,'calibration':bad}).status_code==422
    bad=json.loads(json.dumps(calibration));bad['cameras'][c['id']]['image_size']=[1920,1080]
    assert client.put(url,json={**body,'calibration':bad}).status_code==422
    result=client.put(url,json={**body,'calibration':calibration})
    assert result.status_code==200,result.text
    assert client.get(f"/multicam/takes/{take['id']}/manifest").json()['readiness']=='calibration_imported_unverified'


def test_invalid_media_is_not_published_and_originals_remain(client,video):
    take=new(client);base=f"/multicam/takes/{take['id']}"
    for data in (b'',b'not video'):
        assert client.post(base+'/upload?filename=bad.mp4',content=data).status_code==422
    assert client.get(base).json()['cameras']==[]
    assert not list(multicam.ROOT.rglob('*.partial'))
    take=add(client,take,video)
    for _ in range(3): take=add(client,take,video)
    assert client.post(base+'/upload?filename=extra.mp4',content=video).status_code==409
    assert len(list(multicam.ROOT.rglob('*.mp4')))==4
    assert client.get(base+'/cameras/not-an-id/video').status_code==422


def test_new_camera_invalidates_alignment(client,video):
    take=add(client,new(client),video);base=f"/multicam/takes/{take['id']}"
    assert client.put(base+'/alignment',json={'revision':take['revision'],'sync_marks':{take['cameras'][0]['id']:0},'duration_seconds':1}).status_code==200
    take=add(client,take,video)
    assert take['settings']=={} and client.get(base+'/manifest').status_code==409


def test_alignment_metadata_is_bounded_before_json_parsing(client):
    take=new(client)
    result=client.put(f"/multicam/takes/{take['id']}/alignment",content=b' '*65537,
                      headers={'Content-Type':'application/json'})
    assert result.status_code==413


def test_upload_retry_does_not_duplicate_a_published_camera(client,video):
    take=new(client)
    url=f"/multicam/takes/{take['id']}/upload?filename=clip.mp4&upload_id=abcdef012345"
    first=client.post(url,content=video)
    assert first.status_code==200
    retry=client.post(url,content=video)
    assert retry.status_code==200 and len(retry.json()['cameras'])==1
    assert retry.json()['revision']==first.json()['revision']
    assert client.post(url,content=b'different').status_code==409


def test_mediarecorder_style_webm_without_duration(tmp_path):
    path=tmp_path/'stream.webm'
    result=subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-v','error','-f','lavfi','-i','testsrc2=size=64x48:rate=10',
        '-t','1','-c:v','libvpx','-f','webm','pipe:1'],capture_output=True,check=True)
    path.write_bytes(result.stdout)
    metadata=asyncio.run(multicam.probe_video(path))
    assert .9<=metadata['duration_seconds']<=1.1
