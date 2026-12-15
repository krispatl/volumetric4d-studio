"""Queue derivative cleanup jobs; never reload/restart the running Studio."""
import argparse
import asyncio
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import uuid
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app import db
from app.paths import allocate_fidelity_workspace


async def queue(selected, parents):
    receipt=selected/'observations.json'
    data=json.loads(receipt.read_text())
    if data.get('cleanup',{}).get('version')!=1:raise ValueError('Cleanup preparation is incomplete')
    sha=hashlib.sha256(receipt.read_bytes()).hexdigest()
    conn=await db.get_db();created=[]
    try:
        for source in parents:
            parent=await db.get_session(conn,source)
            if not parent or parent['status'] not in ('queued','processing','complete'):
                raise ValueError(f'Parent {source} is not running, queued, or complete')
            settings=dict(source=source,selected=str(selected.resolve()),observations_sha256=sha)
            existing=[s for s in await db.list_sessions(conn) if json.loads(s['meta_json']).get('fidelity_polish')==settings and not s['deleted_at']]
            if existing:
                created.append(dict(id=existing[0]['id'],source=source,status=existing[0]['status']));continue
            meta=json.loads(parent['meta_json']);meta.pop('refine_from',None)
            meta.update(fidelity_polish=settings,quality_variant='r5-cleanup-v1')
            sid=uuid.uuid4().hex[:12];allocate_fidelity_workspace(sid)
            budget=meta['fidelity_candidate']['point_budget']
            await db.create_session(conn,sid,f'20261012_025913 · R5 cleanup {budget//1000}K',datetime.now(timezone.utc).isoformat(),'upload')
            await db.update_session(conn,sid,status='queued',video_path=parent['video_path'],meta=meta,
                                    progress_message='Waiting for baseline jobs — isolated cuff/foot/color cleanup')
            created.append(dict(id=sid,source=source,status='queued'))
    finally:await conn.close()
    print(json.dumps(created,indent=2))
    return created


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--selected',type=Path,required=True);p.add_argument('parents',nargs='+');a=p.parse_args()
    asyncio.run(queue(a.selected,a.parents))
