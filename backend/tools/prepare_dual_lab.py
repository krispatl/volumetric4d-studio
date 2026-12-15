"""Freeze the two user-selected captures without changing either reconstruction."""
import hashlib
import io
import json
from pathlib import Path
import sys
import zipfile
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.paths import session_dir
from app.unity_export import unity_bundle
from tools.unity_image_gate import prepare

WORK = Path('D:/Volumetric4D/experiments/r5-dual-lab-20261018')
CAPTURES = [('Primary', 'ba5cce38b579', 'R5 · 1.2M · 20261012_025913'),
            ('Opposite', 'f141f1fe3152', 'R4 · repaired limbs')]


def main():
    records = []
    for slot, sid, name in CAPTURES:
        session = session_dir(sid)
        source = session / 'export/scene.4dgs'
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        if slot == 'Primary' and digest != 'c9bfe98c451c4d239b7ac504ac36bec1d3cd4bbd5ed4a36e30f7aba47864cea2':
            raise ValueError('Selected 1.2M model changed; do not substitute silently')
        destination = WORK / 'LabCaptures' / slot
        destination.mkdir(parents=True, exist_ok=False)
        profile = 'pico-active-64k' if slot == 'Primary' else 'pico-active-128k'
        payload = unity_bundle(source, profile, capture=dict(id=sid, name=name))
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            for name_in_zip in ('Capture/model.bytes', 'Capture/manifest.json', 'Capture/identity.json'):
                (destination / Path(name_in_zip).name).write_bytes(archive.read(name_in_zip))
        manifest = json.loads((destination / 'manifest.json').read_text())
        if manifest['model_sha256'] != digest or manifest['reduced']:
            raise ValueError('Full source model must be retained exactly')
        records.append(dict(slot=slot, session=sid, source=str(source), sha256=digest,
                            stored=manifest['export_points'], active_budget=manifest['active_budget']))
        print(json.dumps(records[-1]), flush=True)
        gate = WORK / ('source-gate-' + slot.lower())
        prepare(session, gate)
        print('Source references prepared: ' + slot, flush=True)
    (WORK / 'captures.json').write_text(json.dumps(dict(captures=records,
        layout='Opposed inward-facing, viewer initially at midpoint, 2m per side',
        classic_unchanged=True, preview_package_untouched=True, headset_validated=False), indent=2))


if __name__ == '__main__':
    main()
