import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import subprocess
from zipfile import ZipFile

import pytest
from tools import deploy_single_capture as delivery


def test_missing_app_is_not_a_device_connection_failure(monkeypatch):
    def missing(*args):raise subprocess.CalledProcessError(1,args,output=b'')
    monkeypatch.setattr(delivery,'adb',missing)
    assert delivery.package_path('device',delivery.PREVIEW) is None
    def offline(*args):raise subprocess.CalledProcessError(1,args,output=b'device offline')
    monkeypatch.setattr(delivery,'adb',offline)
    with pytest.raises(subprocess.CalledProcessError):delivery.package_path('device',delivery.PREVIEW)


@pytest.mark.parametrize('copies',[0,1,2])
def test_apk_must_contain_exactly_one_requested_capture(tmp_path,monkeypatch,copies):
    args=SimpleNamespace(work=tmp_path/'work',session='a'*12)
    args.work.mkdir();project=tmp_path/'project';folder=project/'Assets/SingleCaptures'/args.session;folder.mkdir(parents=True)
    model=b'V4DGS001\x01\x00\x00\x00'+b'unique-test-payload'*8
    source=tmp_path/'source.4dgs';source.write_bytes(model);(folder/'model.bytes').write_bytes(model)
    manifest=dict(source=str(source),model_sha256=hashlib.sha256(model).hexdigest(),protected_files={'test':'unchanged'})
    (args.work/'delivery.json').write_text(json.dumps(manifest))
    with ZipFile(args.work/'FidelityLab-aimi.apk','w') as archive:
        # The model crosses split boundaries, as large Unity captures do.
        blob=b'prefix'+model*copies+b'suffix';mid=len(blob)//2
        archive.writestr('assets/bin/Data/sharedassets0.assets.split0',blob[:mid])
        archive.writestr('assets/bin/Data/sharedassets0.assets.split1',blob[mid:])
    monkeypatch.setattr(delivery,'PROJECT',project)
    monkeypatch.setattr(delivery,'protected',lambda:{'test':'unchanged'})
    monkeypatch.setattr(delivery,'command',lambda *args:f"package: name='{delivery.PACKAGE}' versionCode='9' versionName='1.4.0'")
    if copies==1:
        delivery.verify(args)
        assert json.loads((args.work/'delivery.json').read_text())['exact_single_capture_verified']
    else:
        with pytest.raises(ValueError,match='exactly this one model'):delivery.verify(args)
    assert source.read_bytes()==model
