"""Quantify render differences; never call near-identical images byte-identical."""
import hashlib,json,re,sys
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools.run_visibility_candidate import flow

OLD=Path('D:/Volumetric4D/experiments/r5-72hz-20261018')
def folder(work,piece):
    matches=re.findall(r'^V4D_SOURCE_OUTPUT (.+)$',(work/(piece+'.log')).read_text(errors='replace'),re.M)
    if len(matches)!=1:raise ValueError('Ambiguous source render evidence')
    result=Path(matches[0].strip()).resolve()
    if result.parent!=(flow.BASE/('source-gate-'+piece+'-fresh')).resolve():raise ValueError('Unexpected render path')
    return result

def main():
    frames=[]
    for piece,budget in [('primary',65536),('opposite',131072)]:
        old,new=folder(OLD,piece),folder(flow.FIX,piece)
        gate=json.loads((flow.FIX/('gate-'+piece+'.json')).read_text())
        if not gate['profiles'][str(budget)]['passed_all_frames']:raise ValueError('Source quality gate failed')
        for frame in gate['profiles'][str(budget)]['frames']:
            name=f"unity-{budget}-{frame['frame']}.png"
            a,b=[np.array(Image.open(p/name).convert('RGBA'),dtype=np.int16) for p in (old,new)]
            diff=np.abs(a-b)
            record=dict(piece=piece,frame=frame['frame'],max_channel_delta=int(diff.max()),
                        mean_channel_delta=float(diff.mean()),changed_pixel_fraction=float((diff.max(-1)>0).mean()))
            if record['max_channel_delta']>1:raise ValueError('More than one 8-bit code value changed: '+str(record))
            frames.append(record)
    guards={flow.BACKEND_ROOT.parent/'frontend/src/viewer/spacetimePlayer.ts':'5234d4acec0a7dab659e96d2660227764413b42fad71ffaa7a7a69924022a9c1',
        OLD/'FidelityLab-R5-Dual.apk':'6bc08155cc8e254bec80996fdab3f00777fe7a4b5309c43acd36b41054c5da1b'}
    for path,expected in guards.items():
        if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:raise ValueError('Preservation guard failed '+str(path))
    report=dict(passed=True,frames=frames,classic_splat_unchanged=True,rollback_unchanged=True,
                headset_72hz_validated=False,scope='16 matched source-view renders differ by at most one 8-bit channel code from v1.3.2; not byte-identical or a headset performance claim.')
    (flow.FIX/'image-regression.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(dict(passed=True,frames=len(frames),max_channel_delta=max(r['max_channel_delta'] for r in frames))))
if __name__=='__main__':main()
