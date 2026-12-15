import hashlib
import json
import pytest
from tools import stage_r5_lab


def fixture(tmp_path,monkeypatch):
    monkeypatch.setattr(stage_r5_lab,'session_dir',lambda sid:tmp_path/sid)
    sessions=[]
    metric=dict(psnr_db=33.,ssim=.93,alpha_spill_per_foreground_pixel=.007,boundary_f1_2px=.98,
                gradient_l1=.005,flow_residual_mae=.008)
    for i,budget in enumerate((400000,800000,1200000)):
        parent=f'{i+1:012x}';child=f'{i+4:012x}'
        paths={};before=dict(metric,psnr_db=33+i*.2);after=dict(before,psnr_db=before['psnr_db']+.3)
        if i==2:after['flow_residual_mae']=.02 # Reject nominally highest PSNR.
        for sid,m in ((parent,before),(child,after)):
            output=tmp_path/sid/'export';output.mkdir(parents=True)
            model=output/'scene.4dgs';model.write_bytes(sid.encode())
            (output/'training_report.json').write_text(json.dumps(dict(point_count=budget,final_validation={'masked_psnr_db':28.})))
            paths[sid]=output/'audit.json'
            paths[sid].write_text(json.dumps(dict(master_sha256=hashlib.sha256(model.read_bytes()).hexdigest())))
        regions={name:dict(metric,observations=360) for name in ('face','cuff_left','cuff_right','foot_left','foot_right')}
        comparison=dict(target_identity='same-clean-targets',baseline_metrics=before,cleanup_metrics=after,
                        baseline_regional=regions,cleanup_regional=regions,
                        baseline_path=str(paths[parent]),cleanup_path=str(paths[child]))
        (tmp_path/child/'export/cleanup_comparison.json').write_text(json.dumps(comparison))
        sessions.append(dict(id=child,meta_json=json.dumps(dict(fidelity_polish={'source':parent},fidelity_candidate={'point_budget':budget}))))
    return sessions


def test_all_three_compared_and_temporal_regression_cannot_win(tmp_path,monkeypatch):
    sessions=fixture(tmp_path,monkeypatch);result=stage_r5_lab.compare(sessions)
    assert len(result['candidates'])==6 and result['selected']==sessions[1]['id']
    assert result['manual_visual_review_pending'] and not result['production_promoted']
    assert not result['headset_validated']


def test_partial_comparison_and_modified_models_fail_closed(tmp_path,monkeypatch):
    sessions=fixture(tmp_path,monkeypatch)
    with pytest.raises(ValueError,match='all three'):stage_r5_lab.compare(sessions[:2])
    (tmp_path/sessions[0]['id']/'export/scene.4dgs').write_bytes(b'changed')
    with pytest.raises(ValueError,match='changed'):stage_r5_lab.compare(sessions)


def test_different_target_sets_cannot_be_compared(tmp_path,monkeypatch):
    sessions=fixture(tmp_path,monkeypatch)
    path=tmp_path/sessions[0]['id']/'export/cleanup_comparison.json';data=json.loads(path.read_text())
    data['target_identity']='different';path.write_text(json.dumps(data))
    with pytest.raises(ValueError,match='identical'):stage_r5_lab.compare(sessions)
