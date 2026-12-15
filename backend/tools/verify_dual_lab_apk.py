"""Verify complete frozen capture payloads survive Unity asset splitting/APK packing."""
import hashlib
import json
from pathlib import Path
import re
import sys
from zipfile import ZipFile
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools.prepare_dual_lab import WORK
ASSET_ROOT=WORK

def main():
    apk=WORK/'FidelityLab-R5-Dual.apk'
    with ZipFile(apk) as archive:
        names=[name for name in archive.namelist() if re.fullmatch(r'assets/bin/Data/sharedassets0.assets.split\d+',name)]
        names.sort(key=lambda name:int(name.rsplit('split',1)[1]))
        if [int(name.rsplit('split',1)[1]) for name in names]!=list(range(len(names))):
            raise RuntimeError('Missing serialized asset chunks')
        blob=b''.join(archive.read(name) for name in names)
    results=[]
    for piece in json.loads((WORK/'captures.json').read_text())['captures']:
        model=(ASSET_ROOT/'LabCaptures'/piece['slot']/'model.bytes').read_bytes()
        digest=hashlib.sha256(model).hexdigest()
        offset=blob.find(model)
        if digest!=piece['sha256'] or offset<0:
            raise RuntimeError('APK capture payload differs: '+piece['slot'])
        results.append(dict(slot=piece['slot'],session=piece['session'],sha256=digest,bytes=len(model),asset_offset=offset,exact_payload_present=True))
    receipt=dict(apk_sha256=hashlib.sha256(apk.read_bytes()).hexdigest(),captures=results,
                 asset_chunks=len(names),passed=True)
    (WORK/'apk-payload-check.json').write_text(json.dumps(receipt,indent=2))
    print(json.dumps(receipt,indent=2))

if __name__=='__main__':main()
