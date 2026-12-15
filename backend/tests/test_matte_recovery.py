import numpy as np
from PIL import Image
from app.workers.matte_recovery import recover_opaque_core
from app.pipeline.recover_selected import png_atomic


def test_core_recovery_restores_interiors_not_background_or_uncertain_edges():
    alpha=np.zeros((32,32),np.float32);alpha[3:29,4:14]=.15;alpha[3:29,18:28]=1
    selected=np.zeros_like(alpha);selected[3:29,4:14]=1;selected[3:29,18:28]=1
    selected[0,:]=.6
    fg=np.full((32,32,3),.2,np.float32);rgb=np.full_like(fg,.8)
    a,f,stats=recover_opaque_core(alpha,fg,rgb,selected)
    assert a[10,8]>.95 and a[10,16]==0 and a[0,10]==0
    assert a[3,4]==alpha[3,4] and np.array_equal(f[10,20],fg[10,20])
    assert f[10,8,0]>.6 and stats['recovered_pixels']>0
    assert np.all(a>=alpha) and np.all(a<=1) and np.all(f<=1)
    other=np.zeros_like(alpha);other[8:14,6:11]=.9
    b,_,_=recover_opaque_core(alpha,fg,rgb,selected,[other])
    assert b[10,8]==alpha[10,8]


def test_atomic_cache_repair_never_modifies_original_hardlink(tmp_path):
    import os
    source=tmp_path/'source.png';target=tmp_path/'derived.png'
    Image.new('L',(8,8),60).save(source);original=source.read_bytes()
    os.link(source,target);png_atomic(target,np.full((8,8),200,np.uint8))
    assert source.read_bytes()==original and target.read_bytes()!=original


def test_failed_snapshot_copy_does_not_publish_partial_capture(tmp_path,monkeypatch):
    from app.workers.fidelity_delivery import copy_atomic
    import app.workers.fidelity_delivery as delivery
    source=tmp_path/'source.4dgs';source.write_bytes(b'complete source')
    def broken(src,dst):
        dst.write_bytes(b'partial');raise OSError('Simulated interruption')
    monkeypatch.setattr(delivery.shutil,'copy2',broken)
    import pytest
    with pytest.raises(OSError):copy_atomic(source,tmp_path/'snapshot.4dgs')
    assert not (tmp_path/'snapshot.4dgs').exists() and source.read_bytes()==b'complete source'
