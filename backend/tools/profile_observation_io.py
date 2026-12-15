"""Small bounded I/O probe; leaves its evidence for inspection."""
import io,json,time,uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from PIL import Image
import numpy as np
for root in (Path('D:/Volumetric4D/experiments/r5'),Path('C:/Users/kris/Documents/Codex/2026-08-25/i')):
    folder=root/('io-probe-'+uuid.uuid4().hex[:8]);folder.mkdir()
    pixels=np.random.default_rng(4).integers(0,256,(1280,720,3),dtype=np.uint8)
    im=Image.fromarray(pixels);buffer=io.BytesIO();im.save(buffer,format='PNG',compress_level=2)
    results={}
    t=time.perf_counter();(folder/'sequential.png').write_bytes(buffer.getvalue());results['write']=time.perf_counter()-t
    t=time.perf_counter();Image.open(folder/'sequential.png').load();results['read']=time.perf_counter()-t
    t=time.perf_counter();(folder/'sequential.png').stat();results['stat']=time.perf_counter()-t
    t=time.perf_counter()
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda i:(folder/f'parallel-{i}.png').write_bytes(buffer.getvalue()),range(8)))
    results['eight_parallel_writes']=time.perf_counter()-t
    print(str(folder),json.dumps(results),flush=True)
