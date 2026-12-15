"""Publish copies of research results as new browser sessions; never promote."""
import asyncio
from datetime import datetime,timezone
import json
from pathlib import Path
import shutil
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app import db
from app.paths import allocate_fidelity_workspace

WORK=Path('D:/Volumetric4D/experiments/sharp-aimi-20261022')

async def main():
    receipt=WORK/'browser-sessions.json'
    if receipt.exists():
        print(receipt.read_text());return
    conn=await db.get_db();results=[]
    try:
        for sid,folder,name in (
            ('a1b2c3d40001','body-16000','aimi · Fidelity research baseline'),
            ('a1b2c3d40002','sharp-depth-v1-16000','aimi · SHARP experimental — geometry artifacts')):
            if await db.get_session(conn,sid):raise ValueError('Research session ID already exists')
            work=allocate_fidelity_workspace(sid);export=work/'export';export.mkdir()
            for file in ('scene.4dgs','manifest.json','training_report.json'):
                shutil.copy2(WORK/folder/'export'/file,export/file)
            await db.create_session(conn,sid,name,datetime.now(timezone.utc).isoformat(),'upload')
            await db.update_session(conn,sid,status='complete',progress_pct=100,export_path=str(export),
                meta=dict(rebuild_from='06c2188bc5cd',training_mode='native4d_fidelity',research_only=True,
                    initialization_provider='sharp' if 'sharp' in folder else 'body',
                    quality_warning='Experimental comparison; novel-view geometry not approved for Pico',
                    source_range=[2,4],research_source=str(WORK/folder)))
            results.append(dict(id=sid,url=f'http://127.0.0.1:5173/sessions/{sid}/view'))
        receipt.write_text(json.dumps(results,indent=2));print(receipt.read_text())
    finally:await conn.close()

if __name__=='__main__':asyncio.run(main())
