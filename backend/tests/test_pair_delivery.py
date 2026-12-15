from zipfile import ZipFile
import pytest
from tools.deploy_aimi_r5 import verify_payloads

@pytest.mark.parametrize('sequence',[(0,1),(0,),(0,0),(0,1,2),()])
def test_only_exact_requested_pair(tmp_path,sequence):
    models=[b'V4DGS001\x01\x00\x00\x00'+bytes([i])*80 for i in range(3)]
    apk=tmp_path/'test.apk';blob=b'prefix'+b''.join(models[i] for i in sequence)+b'suffix'
    mid=len(blob)//2
    with ZipFile(apk,'w') as z:
        z.writestr('assets/bin/Data/sharedassets0.assets.split0',blob[:mid])
        z.writestr('assets/bin/Data/sharedassets0.assets.split1',blob[mid:])
    if sequence==(0,1):verify_payloads(apk,models[:2])
    else:
        with pytest.raises(ValueError,match='exactly two'):verify_payloads(apk,models[:2])
