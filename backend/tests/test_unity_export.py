import io
import json
import zipfile
import numpy as np
import pytest
import asyncio
from fastapi import HTTPException
from app import db,main
from app.unity_export import mobile_lod,unity_bundle
from app.workers.spacetime_model import save_model,load_model


def rows(n):
    r=np.zeros((n,28),np.float32);r[:,9]=1;r[:,10:13]=.003
    r[:,13:16]=.5;r[:,25]=.5;r[:,26]=np.linspace(0,2,n);r[:,27]=.06
    return r


def test_mobile_budget_determinism_temporal_coverage_and_immutable_input():
    r=rows(70000);original=r.copy()
    a,receipt=mobile_lod(r,32768,2);b,_=mobile_lod(r,32768,2)
    assert len(a)==32768 and np.array_equal(a,b) and np.array_equal(r,original)
    assert set(np.clip((a[:,26]/2*64).astype(int),0,63))==set(range(64))
    assert receipt['opacity_compensation_max']<=3
    assert np.all((a[:,25]>=0)&(a[:,25]<=1))


def test_unity_zip_roundtrip_and_package_no_source_video(tmp_path):
    p=tmp_path/'scene.4dgs';r=rows(32);save_model(p,r,24,2)
    original=p.read_bytes();payload=unity_bundle(p)
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        names=archive.namelist()
        assert 'UnityPackage/art.krisp.volumetric4d/package.json' in names
        assert 'UnityPackage/art.krisp.volumetric4d/Runtime/KrispXR.Volumetric4D.asmdef' in names
        assert not any(name.endswith(('.mp4','.pt','.npz')) for name in names)
        manifest=json.loads(archive.read('Capture/manifest.json'))
        assert manifest['export_points']==32 and not manifest['headset_tested']
        out=tmp_path/'mobile.4dgs';out.write_bytes(archive.read('Capture/model.bytes'))
        loaded,_,_=load_model(out);assert np.array_equal(loaded,r)
    assert p.read_bytes()==original


def test_sparse_temporal_bins_do_not_exceed_mobile_budget():
    r=rows(70000);r[:,26]=0
    r[:63,26]=np.arange(1,64)/32
    reduced,_=mobile_lod(r,32768,2)
    assert len(reduced)==32768
    assert set(np.clip((reduced[:,26]/2*64).astype(int),0,63))==set(range(64))


@pytest.mark.parametrize('profile',['pico-quality','pico-active-64k'])
def test_sharp_provenance_survives_export_without_weights(tmp_path,profile):
    model=tmp_path/'scene.4dgs';save_model(model,rows(32),24,2)
    provenance=dict(checkpoint_sha256='test-checksum',focal_px=1000,research_only=True)
    (tmp_path/'training_report.json').write_text(json.dumps(dict(camera_model='sharp_estimated_pinhole',
        sharp_initialization=provenance,training_config=dict(initialization_provider='sharp',fidelity_revision=5))))
    with zipfile.ZipFile(io.BytesIO(unity_bundle(model,profile))) as archive:
        manifest=json.loads(archive.read('Capture/manifest.json'))
        assert manifest['research_only'] and manifest['initialization_provider']=='sharp'
        assert manifest['initialization_provenance']==provenance
        assert manifest['camera_model']=='sharp_estimated_pinhole'
        assert not any(name.endswith(('.pt','.npz','.mp4')) for name in archive.namelist())


def test_reject_unknown_profiles(tmp_path):
    with pytest.raises(ValueError):unity_bundle(tmp_path/'missing',profile='../bad')
    with pytest.raises(ValueError):mobile_lod(rows(1),1000000,2)


def test_calibrated_multiview_active_bundle_is_unity_manifest_compatible(tmp_path):
    model=tmp_path/'scene.4dgs';save_model(model,rows(32),24,2)
    original=model.read_bytes()
    (tmp_path/'training_report.json').write_text(json.dumps(dict(camera_model='calibrated_pinhole',
        training_config=dict(fidelity=True,fidelity_revision='MV1'))))
    with zipfile.ZipFile(io.BytesIO(unity_bundle(model,'pico-active-64k'))) as archive:
        manifest=json.loads(archive.read('Capture/manifest.json'))
        assert type(manifest['quality_revision']) is int and manifest['fidelity_mode']=='MV1'
        assert manifest['geometry_provider']=='calibrated_silhouette_hull'
        assert manifest['camera_model']=='calibrated_pinhole' and not manifest['headset_tested']
        assert archive.read('Capture/model.bytes')==original and not manifest['reduced']
    assert model.read_bytes()==original


def test_export_cli_works_with_windows_legacy_console_encoding(tmp_path):
    import os,subprocess,sys
    from pathlib import Path
    source=tmp_path/'scene.4dgs';save_model(source,rows(4),24,2)
    output=tmp_path/'capture.zip'
    script=Path(__file__).resolve().parents[1]/'tools/export_unity.py'
    result=subprocess.run([sys.executable,str(script),'--model',str(source),'--output',str(output)],
        env={**os.environ,'PYTHONIOENCODING':'cp1252'},capture_output=True,timeout=30)
    assert result.returncode==0,result.stderr.decode(errors='replace')
    assert output.is_file() and b'bytes ->' in result.stdout


def test_unity_export_route_guards_and_download(tmp_path,monkeypatch):
    monkeypatch.setattr(db,'DB_PATH',tmp_path/'studio.db')
    monkeypatch.setattr(main,'SESSIONS_ROOT',tmp_path/'sessions')
    async def run():
        await db.init_db()
        for sid,profile in [('..','pico-quality'),('a'*12,'../private')]:
            with pytest.raises(HTTPException) as e:await main.get_unity_export(sid,profile)
            assert e.value.status_code==422
        with pytest.raises(HTTPException) as e:await main.get_unity_export('a'*12)
        assert e.value.status_code==409
        conn=await db.get_db()
        await db.create_session(conn,'a'*12,'Unity test','2026-10-16T00:00:00Z','upload')
        await db.update_session(conn,'a'*12,status='processing')
        p=tmp_path/'sessions'/('a'*12)/'export/scene.4dgs';save_model(p,rows(4),24,2)
        with pytest.raises(HTTPException):await main.get_unity_export('a'*12)
        await db.update_session(conn,'a'*12,status='complete');await conn.close()
        response=await main.get_unity_export('a'*12,'pico-balanced')
        assert response.status_code==200 and response.media_type=='application/zip'
        with zipfile.ZipFile(io.BytesIO(response.body)) as z:assert 'Capture/model.bytes' in z.namelist()
    asyncio.run(run())
