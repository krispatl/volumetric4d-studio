import json
import numpy as np
from PIL import Image
from tools import repair_r5_wrist_background as repair


def test_temporal_bounds_and_rebase_preserve_original_masks(tmp_path,monkeypatch):
    selected=tmp_path/'experiments'/'selected';selected.mkdir(parents=True)
    monkeypatch.setattr(repair,'FIDELITY_WORK_ROOT',tmp_path/'jobs')
    data=dict(frames=[],masks=[],poses=[{}]*3,fps=30,identity='original',cleanup={'target_revision':2})
    raw=np.full((32,32,3),120,np.uint8)
    for i in range(3):
        data['frames'].append(f'frame_{i}.png');data['masks'].append(f'mask_{i}.png')
        Image.fromarray(raw).save(selected/data['frames'][-1])
        Image.fromarray(np.full((32,32),65535,np.uint16)).save(selected/data['masks'][-1])
    data['files']={name:(selected/name).stat().st_size for name in data['frames']+data['masks']}
    (selected/'observations.json').write_text(json.dumps(data))
    def decode(*args,**kwargs):
        yield {'size':(32,32)}
        yield from [raw.tobytes()]*3
    monkeypatch.setattr(repair.imageio_ffmpeg,'read_frames',decode)
    monkeypatch.setattr(repair,'reject',lambda current,neighbors,masks,alpha,pose,region:(alpha*.5,100))
    repair.run(selected,tmp_path/'video',5,tmp_path/'first',True,(.1,.1,.9,.9),(1,1))
    first=json.loads((selected/'observations.json').read_text())
    assert first['masks']==['mask_0.png','bounded5_mask_1.png','mask_2.png']
    assert first['cleanup']['target_revision']==5
    repair.run(selected,tmp_path/'video',5,tmp_path/'second',True,(.1,.1,.9,.9),(2,2),tmp_path/'first/masks-before-flow.zip')
    second=json.loads((selected/'observations.json').read_text())
    assert second['masks']==['mask_0.png','mask_1.png','bounded5_mask_2.png']
    assert (selected/'bounded5_mask_1.png').is_file()
    assert json.loads((tmp_path/'second/previous-published.json').read_text())==first
    for name in data['masks']:
        with Image.open(selected/name) as im:assert np.asarray(im).min()==65535
