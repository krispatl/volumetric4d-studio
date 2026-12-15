import sys
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from app.media import parse_subject
from app.workers.subject_tracking import choose_subject, isolate_alpha, SubjectLostError, SubjectTracker
from app.workers.fidelity_training import crop_target, stage_size, write_checkpoint, read_checkpoint
from app.workers.spacetime_train import config_for_mode
from app.workers.smplx_photometric import _load_target
from app.pipeline.fidelity_preprocess import DiskMasks, input_identity, require_space


@pytest.mark.parametrize("bad",['{}','[]','null','{"x":NaN,"y":0}','{"x":true,"y":0}','{"x":2,"y":0}','{"x":0,"y":0,"path":"secret"}'])
def test_subject_validation_rejects_invalid_and_extra_fields(bad):
    with pytest.raises(ValueError): parse_subject(bad)


def test_subject_validation_accepts_edges_and_absence():
    assert parse_subject(None) is None
    assert parse_subject('{"x":0,"y":1}') == {"x":0.,"y":1.}


def fixture_people():
    a=np.zeros((33,4),np.float32);a[:,0]=.25;a[:,1]=.5;a[:,3]=1;a[11,1]=.3;a[23,1]=.6
    b=a.copy();b[:,0]=.75
    left=np.zeros((100,100),np.float32);left[10:90,10:40]=1
    right=np.zeros_like(left);right[10:90,60:90]=1
    return [a,b],[left,right]


def test_click_selects_instance_and_survives_detection_order_changes():
    lm,masks=fixture_people()
    assert choose_subject(lm,masks,{"x":.75,"y":.5})[0]==1
    assert choose_subject(lm[::-1],masks[::-1],None,previous=lm[1])[0]==0
    with pytest.raises(SubjectLostError): choose_subject(lm,masks,{"x":.5,"y":.5})
    with pytest.raises(SubjectLostError): choose_subject([lm[0]],[masks[0]],None,previous=lm[1])
    with pytest.raises(SubjectLostError): choose_subject([],[],{"x":.5,"y":.5})


def test_ambiguous_selection_fails_instead_of_switching_identity():
    lm,masks=fixture_people()
    with pytest.raises(SubjectLostError): choose_subject([lm[0],lm[0]],[masks[0],masks[0]],{"x":.25,"y":.5})


def test_instance_matte_removes_second_person_and_retains_soft_edges():
    _,masks=fixture_people();alpha=np.maximum(*masks)
    alpha[40:60,8:10]=.3
    clean=isolate_alpha(alpha,masks[0],[masks[1]])
    assert clean[50,25]>.99 and clean[50,75]==0
    assert 0<clean[50,9]<=.3
    assert np.all(clean<=alpha)
    with pytest.raises(SubjectLostError): isolate_alpha(np.zeros_like(alpha),masks[0])


def test_lossless_mask_and_precise_alpha_no_8bit_quantization(tmp_path):
    rgb=tmp_path/'rgb.png';mask_path=tmp_path/'alpha.png'
    Image.fromarray(np.full((64,64,3),128,np.uint8)).save(rgb)
    Image.fromarray(np.full((64,64),32780,np.uint16)).save(mask_path)
    masks=DiskMasks([mask_path]);assert len(masks)==1
    mask=masks[0];assert abs(float(mask[0,0])-32780/65535)<1e-7
    target=_load_target(rgb,mask,4096,precise_alpha=True)
    assert abs(float(target[1][0,0])-32780/65535)<1e-7
    assert target[3]==(64,64)  # Never manufacture source resolution.


def test_fidelity_reserves_growth_and_progressive_resolution():
    c=config_for_mode('native4d_fidelity')
    assert c.adaptive and c.fidelity and c.initial_budget_fraction<=.5 and c.max_points<=500000
    assert [stage_size(s,c) for s in (0,5000,15000)]==[768,1536,2048]
    old=config_for_mode('native4d_ultra')
    assert not old.fidelity and old.initial_budget_fraction==1 and old.iterations==6000


def test_capture_gauge_preserves_training_projections_despite_camera_flips():
    from dataclasses import dataclass
    from scipy.spatial.transform import Rotation
    from app.workers.fidelity_training import capture_coordinate_fits
    from app.workers.smplx_photometric import OrthographicCamera
    from app.workers.spacetime_train import _project
    @dataclass
    class Fit:
        vertices: np.ndarray
        joints: np.ndarray
    rng=np.random.default_rng(4)
    vertices=rng.normal(size=(80,3)).astype(np.float32)
    fits=[Fit(vertices.copy(),vertices[:20].copy()) for _ in range(3)]
    cams=[]
    for angle,scale,cx in [(0,300,180),(112,270,210),(-20,330,160)]:
        v=np.eye(4,dtype=np.float32);v[:3,:3]=Rotation.from_euler('y',angle,degrees=True).as_matrix()
        v[:3,3]=[.1,-.2,3]
        k=np.array([[scale,0,cx],[0,scale,240],[0,0,1]],np.float32)
        cams.append(OrthographicCamera(v,k,0))
    fixed,shared=capture_coordinate_fits(fits,cams)
    for old,new,a,b in zip(fits,fixed,cams,shared):
        np.testing.assert_allclose(_project(old.vertices,a),_project(new.vertices,b),atol=.0002)
        np.testing.assert_allclose(_project(old.joints,a),_project(new.joints,b),atol=.0002)
        assert ((new.vertices @ b.viewmat[2,:3])+b.viewmat[2,3]).min()>.5
        np.testing.assert_array_equal(old.vertices,vertices)  # No in-place legacy mutation.
    assert all(c is shared[0] for c in shared)
    # Interpolation now stays in the image gauge instead of rotating into a
    # fictitious viewpoint halfway through the performer's turn.
    midpoint=(fixed[0].vertices+fixed[1].vertices)/2
    np.testing.assert_allclose(_project(midpoint,shared[0]),
        (_project(fits[0].vertices,cams[0])+_project(fits[1].vertices,cams[1]))/2,atol=.0002)


def test_halo_loss_rejects_opaque_black_floaters_and_empty_patches_stay_finite():
    from app.workers.fidelity_training import foreground_spill_loss
    a=torch.zeros(1,32,32,1);a[:,10:22,10:22]=1
    p=a.clone().requires_grad_()
    assert foreground_spill_loss(p,a)==0
    ghost=p.detach().clone();ghost[:,0:5,0:5]=.8;ghost.requires_grad_()
    loss=foreground_spill_loss(ghost,a)
    assert loss>.1
    loss.backward();assert ghost.grad[:,0:5,0:5].min()>0
    assert torch.isfinite(foreground_spill_loss(torch.ones_like(a),torch.zeros_like(a)))


def test_fidelity_limits_and_revision_are_isolated_from_legacy_modes():
    for mode in ['native4d','native4d_ultra','native4d_adaptive']:
        c=config_for_mode(mode)
        assert not c.capture_coordinates and c.spill_weight==0 and c.scale_growth_limit==0
    c=config_for_mode('native4d_fidelity')
    assert c.fidelity_revision==3 and c.capture_coordinates and c.spill_weight>0 and c.scale_growth_limit==2
    assert c.appearance_degree==0 and c.dense_motion_weight>0 and c.segment_seconds==.1


def test_scale_loss_tightens_oversized_splats_without_forcing_small_splats_to_shrink():
    from app.workers.fidelity_training import fidelity_scale_loss
    scene=SimpleNamespace(log_scales=torch.tensor([[0.,0.,0.],[1.,1.,1.]],requires_grad=True),
                          opacity_logits=torch.ones(2,requires_grad=True))
    loss=fidelity_scale_loss(scene,{'log_scales':torch.zeros(2,3)})
    loss.backward()
    assert scene.log_scales.grad[0].count_nonzero()==0
    assert scene.log_scales.grad[1].min()>0
    assert scene.opacity_logits.grad is None  # Can't evade this penalty by fading.


def test_changed_fidelity_objective_invalidates_old_checkpoint_identity(tmp_path):
    from dataclasses import replace
    from app.workers.fidelity_training import fingerprint
    frame=tmp_path/'frame.png';Image.new('RGB',(8,8)).save(frame)
    config=config_for_mode('native4d_fidelity')
    old=replace(config,fidelity_revision=0,capture_coordinates=False,spill_weight=0.,scale_growth_limit=0.)
    assert fingerprint([frame],config,30)!=fingerprint([frame],old,30)


def test_validation_previews_include_worst_frames_without_duplicates():
    from app.workers.fidelity_training import validation_preview_indices
    rows=[dict(frame=i,alpha_iou=score,alpha_spill_per_foreground_pixel=1-score)
          for i,score in enumerate([.95,.94,.9,.4,.3,.93,.89])]
    selected=validation_preview_indices(rows)
    assert selected[:2]==[4,3] and len(selected)==6 and len(set(selected))==6
    assert validation_preview_indices([])==[]


def test_detail_patch_preserves_full_resolution_camera_projection():
    w,h=2048,1536
    rgb=np.ones((h,w,3),np.float32);alpha=np.ones((h,w),np.float32)
    k=np.array([[200,0,900],[0,200,700],[0,0,1]],np.float32)
    cropped=crop_target((rgb,alpha,k,w,h),np.random.default_rng(0),512)
    crgb,ca,ck,cw,ch=cropped
    assert crgb.shape==(512,512,3) and ca.shape==(512,512) and (cw,ch)==(512,512)
    assert ck[0,0]==k[0,0] and ck[1,1]==k[1,1]  # Crop, not downscale.
    origin=k[:2,2]-ck[:2,2]
    assert np.all(origin>=0) and origin[0]<=w-512 and origin[1]<=h-512


def test_genuine_4k_source_is_not_collapsed_to_2k_for_detail(tmp_path):
    path=tmp_path/'4k.png'
    image=np.zeros((2160,3840,3),np.uint8)
    image[:,::2]=255  # Pixel-level pattern that would be lost by 2K downsampling.
    Image.fromarray(image).save(path)
    alpha=np.ones((2160,3840),np.float32)
    target=_load_target(path,alpha,4096,precise_alpha=True)
    assert target[3]==(2160,3840)
    assert np.array_equal(target[0][100,:100,0],image[100,:100,0]/255.)


def test_atomic_checkpoint_roundtrip_and_wrong_input_rejection(tmp_path,monkeypatch):
    monkeypatch.setattr('app.pipeline.fidelity_preprocess.shutil.disk_usage',lambda _:SimpleNamespace(free=10*1024**3))
    path=tmp_path/'checkpoint.pt'
    write_checkpoint(path,dict(version=1,identity='one',step=400,parameter=torch.arange(4.),array=np.arange(3)))
    result=read_checkpoint(path,'one')
    assert result['step']==400 and torch.equal(result['array'],torch.arange(3))
    assert not path.with_suffix('.tmp').exists()
    with pytest.raises(ValueError): read_checkpoint(path,'changed')


def test_input_identity_and_disk_safety(tmp_path,monkeypatch):
    source=tmp_path/'input.mp4';source.write_bytes(b'original')
    a=input_identity(source,0,2,{'x':.5,'y':.5},True)
    assert a!=input_identity(source,1,2,{'x':.5,'y':.5},True)
    assert a!=input_identity(source,0,2,{'x':.2,'y':.5},True)
    monkeypatch.setattr('app.pipeline.fidelity_preprocess.shutil.disk_usage',lambda _:SimpleNamespace(free=100))
    with pytest.raises(RuntimeError): require_space(tmp_path)


def test_brief_subject_gap_has_no_supervision_then_persistent_loss_stops(tmp_path,monkeypatch):
    path=tmp_path/'frame.png';Image.new('RGB',(100,100)).save(path)
    empty=SimpleNamespace(pose_landmarks=[],segmentation_masks=[])
    fake_mp=SimpleNamespace(Image=lambda **kw:kw,ImageFormat=SimpleNamespace(SRGB=1))
    monkeypatch.setitem(sys.modules,'mediapipe',fake_mp)
    monkeypatch.setitem(sys.modules,'mediapipe.tasks.python',SimpleNamespace(vision=SimpleNamespace()))
    tracker=SubjectTracker.__new__(SubjectTracker)
    tracker.landmarker=SimpleNamespace(detect_for_video=lambda *args:empty)
    tracker.fallback=SimpleNamespace(detect=lambda *args:empty)
    tracker.previous=fixture_people()[0][0];tracker.previous_mask=fixture_people()[1][0]
    tracker.color=None;tracker.point={'x':.25,'y':.5};tracker.last_timestamp=-1;tracker.missing=0
    for i in range(3):
        observation,mask,others=tracker.step(path,i*40)
        assert not observation['detected'] and observation['association_cost'] is None
        assert not mask.any() and others==[] and observation['skipped_reason']
    with pytest.raises(SubjectLostError): tracker.step(path,120)


def test_completed_selection_cache_reuses_exact_inputs_without_models(tmp_path,monkeypatch):
    from app.pipeline import fidelity_preprocess as prep
    video=tmp_path/'raw.mp4';video.write_bytes(b'original')
    folder=tmp_path/'selected';folder.mkdir()
    frame=folder/'frame_0000.png';Image.new('RGB',(8,8)).save(frame)
    mask=folder/'alpha_0000.png';Image.fromarray(np.full((8,8),65535,np.uint16)).save(mask)
    point={'x':.5,'y':.5}
    receipt=dict(identity=input_identity(video,0,2,point,True),frames=[frame.name],masks=[mask.name],
        files={p.name:p.stat().st_size for p in [frame,mask]},poses=[{'detected':True}],fps=30)
    (folder/'observations.json').write_text(json.dumps(receipt))
    def reject_model(*args,**kwargs): raise AssertionError('Verified cache must not load a model')
    monkeypatch.setattr(prep,'RVMMatting',reject_model)
    result=prep.run_selected(video,tmp_path,0,2,point,True,lambda *args:None)
    assert result['frame_paths']==[frame] and result['fps']==30
    assert np.all(result['masks'][0]==1)
