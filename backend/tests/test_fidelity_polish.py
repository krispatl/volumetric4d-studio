import hashlib
import json
import pytest
from app.workers import fidelity_polish
from app.workers.fidelity_delivery import finish_capture


def test_polish_inputs_require_completed_parent_and_frozen_experiment_targets(tmp_path,monkeypatch):
    monkeypatch.setattr(fidelity_polish,'FIDELITY_WORK_ROOT',tmp_path/'jobs')
    selected=tmp_path/'experiments/cleanup/selected';selected.mkdir(parents=True)
    receipt=selected/'observations.json';receipt.write_text(json.dumps(dict(cleanup=dict(version=1))))
    settings=dict(source='a'*12,selected=str(selected),observations_sha256=hashlib.sha256(receipt.read_bytes()).hexdigest())
    assert fidelity_polish.validate_inputs(dict(status='complete'),settings)[0]==selected
    with pytest.raises(ValueError,match='completed parent'):
        fidelity_polish.validate_inputs(dict(status='processing'),settings)
    with pytest.raises(ValueError,match='identity changed'):
        fidelity_polish.validate_inputs(dict(status='complete'),dict(settings,observations_sha256='bad'))
    with pytest.raises(ValueError,match='dedicated experiment'):
        fidelity_polish.validate_inputs(dict(status='complete'),dict(settings,selected=str(tmp_path/'unsafe')))


def test_cleanup_cannot_overwrite_its_parent(tmp_path):
    with pytest.raises(ValueError,match='separate R5 derivative'):
        finish_capture(tmp_path,tmp_path,active_export=True,finish_version=3)
    with pytest.raises(ValueError,match='separate R5 derivative'):
        finish_capture(tmp_path,tmp_path/'new',active_export=False,finish_version=3)
