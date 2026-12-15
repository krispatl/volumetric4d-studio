import json
import pytest
from tools import deploy_sharp_comparison as delivery


@pytest.mark.parametrize('state',['running','failed'])
def test_unfinished_sharp_comparison_cannot_be_staged(tmp_path,monkeypatch,state):
    monkeypatch.setattr(delivery,'SOURCE',tmp_path)
    monkeypatch.setattr(delivery,'WORK',tmp_path/'headset')
    (tmp_path/'research-status.json').write_text(json.dumps({'state':state}))
    with pytest.raises(ValueError,match='Both 16000-step'):delivery.stage()
    assert not (tmp_path/'headset').exists()


def test_comparison_does_not_use_preview_or_existing_lab_package():
    assert delivery.PACKAGE not in (delivery.base.PREVIEW,delivery.base.PACKAGE)


def test_build_rejects_missing_render_gate(tmp_path,monkeypatch):
    monkeypatch.setattr(delivery,'WORK',tmp_path)
    monkeypatch.setattr(delivery.base,'protected',lambda:{})
    (tmp_path/'delivery.json').write_text(json.dumps({'protected_files':{}}))
    with pytest.raises(ValueError,match='GPU RenderCheck'):delivery.unity('BuildAndroid')
