"""Exact image regression against the installed working Lab, not a novel-view claim."""
import hashlib,json,re,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools.run_performance_candidate import flow

OLD=Path('D:/Volumetric4D/experiments/r5-gpu-buffer-fix-20261018')

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def render_folder(work,piece):
    log=(work/(piece+'.log')).read_text(encoding='utf-8',errors='replace')
    matches=re.findall(r'^V4D_SOURCE_OUTPUT (.+)$',log,re.MULTILINE)
    if len(matches)!=1:raise ValueError('Expected exactly one matched-camera render set')
    path=Path(matches[0].strip()).resolve()
    parent=(flow.BASE/('source-gate-'+piece+'-fresh')).resolve()
    if path.parent!=parent or not re.fullmatch(r'render-\d{8}-\d{6}',path.name):
        raise ValueError('Unexpected render evidence path')
    return path

def main():
    results=[]
    for piece,budget in [('primary',65536),('opposite',131072)]:
        old,new=render_folder(OLD,piece),render_folder(flow.FIX,piece)
        gate=json.loads((flow.FIX/('gate-'+piece+'.json')).read_text())
        if not gate['profiles'][str(budget)]['passed_all_frames']:raise ValueError('Quality gate failed')
        for frame in gate['profiles'][str(budget)]['frames']:
            name=f"unity-{budget}-{frame['frame']}.png"
            before,after=sha(old/name),sha(new/name)
            if before!=after:raise ValueError('Image bytes changed: '+name+' ('+piece+')')
            results.append(dict(piece=piece,frame=frame['frame'],active_budget=budget,sha256=after,identical=True))
    guards={
        flow.BACKEND_ROOT.parent/'frontend/src/viewer/spacetimePlayer.ts':'5234d4acec0a7dab659e96d2660227764413b42fad71ffaa7a7a69924022a9c1',
        flow.PROJECT/'Assets/Capture/model.bytes':'0698f98419352708963b930e0273b7ba6fe5ea29e9b0b086724658e286f1a340',
        OLD/'FidelityLab-R5-Dual.apk':'18375f03f8e46d05129fcce2049d2a429fa0226d4c3ec06df6d2bd8fbc40bc8f',
    }
    for path,expected in guards.items():
        if sha(path)!=expected:raise ValueError('Preservation guard failed: '+str(path))
    report=dict(exact_images_unchanged=True,frames=results,classic_splat_unchanged=True,
        original_capture_unchanged=True,working_lab_rollback_unchanged=True,
        performance_72hz_validated=False,
        scope='16 matched-camera Unity images are byte-identical to v1.3.1. Not a worn-headset performance or stereo validation.')
    (flow.FIX/'image-regression.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
