import asyncio
import io
import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import AsyncMock
from types import SimpleNamespace

import imageio_ffmpeg
import pytest
from fastapi import HTTPException
from starlette.datastructures import UploadFile

from app import db, main
from app import jobs as queue
from app.media import validate_video, validate_range


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "studio.db")
    monkeypatch.setattr(main, "SESSIONS_ROOT", tmp_path / "sessions")
    monkeypatch.setattr(queue, "SESSIONS_ROOT", tmp_path / "sessions")
    monkeypatch.setattr(main.shutil, "disk_usage", lambda _: SimpleNamespace(free=10 * 1024**3))
    monkeypatch.setattr(main,"jobs",queue.JobManager())
    asyncio.run(db.init_db())
    return tmp_path


async def session(id_="a"*12, status="created", video=None):
    conn=await db.get_db()
    try:
        await db.create_session(conn,id_,"Test","2026-10-14T00:00:00Z","upload")
        await db.update_session(conn,id_,status=status,video_path=str(video) if video else None)
    finally:
        await conn.close()


async def read(id_="a"*12):
    conn=await db.get_db()
    try: return await db.get_session(conn,id_)
    finally: await conn.close()


def upload(data=b"valid test bytes", name="clip.mp4"):
    return UploadFile(io.BytesIO(data),filename=name,size=len(data))


def test_sharp_upload_is_scoped_and_retains_provider(isolated,monkeypatch):
    from app import paths
    from app.workers import sharp_sequence
    monkeypatch.setattr(sharp_sequence,'check_available',lambda:None)
    monkeypatch.setattr(main,'FIDELITY_WORK_ROOT',isolated/'research')
    monkeypatch.setattr(paths,'FIDELITY_WORK_ROOT',isolated/'research')
    monkeypatch.setattr(main.shutil,'disk_usage',lambda _:SimpleNamespace(free=30*1024**3))
    monkeypatch.setattr(main,'validate_video',AsyncMock())
    async def run():
        await session()
        with pytest.raises(HTTPException) as exc:
            await main.upload_video('a'*12,upload(),'native4d',0,2,None,'sharp')
        assert exc.value.status_code==422 and (await read())['status']=='created'
        await main.upload_video('a'*12,upload(),'native4d_fidelity',2,2,'{"x":0.4,"y":0.5}','sharp')
        saved=await read();meta=json.loads(saved['meta_json'])
        assert Path(saved['video_path']).parent==isolated/'research'/('a'*12)
        assert meta['fidelity_candidate']['initialization_provider']=='sharp'
        assert meta['subject_point']=={'x':.4,'y':.5} and meta['research_only']
        assert Path(saved['video_path']).read_bytes()==b'valid test bytes'
    asyncio.run(run())


def test_upload_atomic_validated_and_immutable(isolated,monkeypatch):
    async def validate(path,start):
        assert path.suffix==".partial" and start==2
        assert not (path.parent/"raw.mp4").exists()
    monkeypatch.setattr(main,"validate_video",validate)
    async def run():
        await session()
        await main.upload_video("a"*12,upload(),"native4d",2,3)
        s=await read()
        assert s["status"]=="queued" and Path(s["video_path"]).read_bytes()==b"valid test bytes"
        assert json.loads(s["meta_json"])["duration_seconds"]==3
        assert not list(Path(s["video_path"]).parent.glob("*.partial"))
        with pytest.raises(HTTPException) as exc: await main.upload_video("a"*12,upload(b"overwrite"),"native4d",0,1)
        assert exc.value.status_code==409
        assert Path(s["video_path"]).read_bytes()==b"valid test bytes"
    asyncio.run(run())


def test_fidelity_upload_requires_valid_selection_and_preserves_it(isolated,monkeypatch):
    monkeypatch.setattr(main,"validate_video",AsyncMock())
    async def run():
        await session()
        for point in [None, '{"x":9,"y":0}', '{"x":true,"y":0}']:
            with pytest.raises(HTTPException) as exc:
                await main.upload_video("a"*12,upload(),"native4d_fidelity",0,2,point)
            assert exc.value.status_code==422
            assert (await read())["status"]=="created"
        await main.upload_video("a"*12,upload(),"native4d_fidelity",1,2,'{"x":0.4,"y":0.5}')
        saved=await read();meta=json.loads(saved["meta_json"])
        assert saved["status"]=="queued"
        assert meta["subject_point"]=={"x":.4,"y":.5}
        assert meta["reconstruction_mode"]=="native4d_fidelity"
        assert meta["start_seconds"]==1
        assert await main.jobs.cancel("a"*12)
        assert await main.jobs.retry("a"*12)
        assert json.loads((await read())["meta_json"])==meta
    asyncio.run(run())


def test_legacy_avatar_rejects_unsupported_selection(isolated,monkeypatch):
    monkeypatch.setattr(main,"validate_video",AsyncMock())
    async def run():
        await session()
        for mode in ["quality","fast"]:
            with pytest.raises(HTTPException) as exc:
                await main.upload_video("a"*12,upload(),mode,0,2,'{"x":0.4,"y":0.5}')
            assert exc.value.status_code==422
            assert (await read())["status"]=="created"
    asyncio.run(run())


@pytest.mark.parametrize("data,name,status",[(b"","x.mp4",422),(b"text","x.txt",422),(b"text","x.mp4",422)])
def test_failed_upload_never_enters_queue(isolated,monkeypatch,data,name,status):
    monkeypatch.setattr(main,"validate_video",AsyncMock(side_effect=ValueError("Invalid video")))
    async def run():
        await session()
        with pytest.raises(HTTPException) as exc: await main.upload_video("a"*12,upload(data,name),"native4d",0,1)
        assert exc.value.status_code==status
        s=await read(); assert s["status"]=="created" and s["video_path"] is None
        assert not list(main.SESSIONS_ROOT.rglob("*.partial"))
    asyncio.run(run())


def test_concurrent_upload_single_publication(isolated,monkeypatch):
    monkeypatch.setattr(main,"validate_video",AsyncMock())
    async def run():
        await session()
        results=await asyncio.gather(*(main.upload_video("a"*12,upload(),"native4d",0,1) for _ in range(4)),return_exceptions=True)
        assert sum(isinstance(r,dict) for r in results)==1
        assert sum(isinstance(r,HTTPException) and r.status_code==409 for r in results)==3
    asyncio.run(run())


def test_cancel_retry_recovery_and_trash(isolated,monkeypatch):
    video=isolated/"source.mp4"; video.write_bytes(b"original")
    async def run():
        manager=queue.JobManager()
        # Keep this lifecycle test deterministic; subprocess launch tested below.
        monkeypatch.setattr(manager,"_tick",AsyncMock())
        await session(status="processing",video=video)
        await session("b"*12,status="queued",video=video)
        await session("c"*12,status="uploading")
        await manager.start()
        try:
            assert (await read())["status"]=="interrupted"
            assert (await read("b"*12))["status"]=="queued"
            assert (await read("c"*12))["status"]=="created"
            assert await manager.retry("a"*12)
            assert not await manager.retry("a"*12)
            assert await manager.cancel("a"*12)
            assert (await read())["status"]=="cancelled"
            assert not await manager.cancel("a"*12)
            await main.delete_session("a"*12)
            assert (await read())["deleted_at"]
            assert not await manager.retry("a"*12)
            await main.restore_session("a"*12)
            assert (await read())["deleted_at"] is None
            assert video.read_bytes()==b"original"
            with pytest.raises(HTTPException): await main.delete_session("b"*12)
            with pytest.raises(RuntimeError): queue.FileLock(queue.SESSIONS_ROOT/".queue.lock")
        finally: await manager.stop()
    asyncio.run(run())


def test_worker_spawn_failure_is_recoverable(isolated,monkeypatch):
    async def run():
        manager=queue.JobManager()
        await session(status="queued",video=isolated/"clip.mp4")
        monkeypatch.setattr(asyncio,"create_subprocess_exec",AsyncMock(side_effect=PermissionError("access denied")))
        await manager._tick()
        s=await read(); assert s["status"]=="error" and "access denied" in s["error_message"]
    asyncio.run(run())


def test_low_disk_is_explicit_and_does_not_queue(isolated,monkeypatch):
    monkeypatch.setattr(main.shutil,"disk_usage",lambda _: SimpleNamespace(free=100))
    async def run():
        await session()
        with pytest.raises(HTTPException) as exc: await main.upload_video("a"*12,upload(),"native4d",0,1)
        assert exc.value.status_code==507
        assert (await read())["status"]=="created"
    asyncio.run(run())


def test_media_validation_decodes_real_video_and_rejects_missing_time(isolated):
    video=isolated/"synthetic.mp4"
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),"-y","-f","lavfi","-i","testsrc2=size=64x64:rate=12",
                    "-t","1","-c:v","libx264",str(video)],check=True,capture_output=True)
    asyncio.run(validate_video(video,0))
    with pytest.raises(ValueError): asyncio.run(validate_video(video,100))
    for start,duration in [(float("nan"),2),(0,float("inf")),(-1,2),(0,21),(0,0)]:
        with pytest.raises(ValueError): validate_range(start,duration)


def test_real_worker_can_be_cancelled_before_gpu_initialization(isolated):
    async def run():
        manager=queue.JobManager()
        await session(status="queued",video=isolated/"missing.mp4")
        await manager._tick()
        proc=manager.process
        assert proc and proc.returncode is None
        assert await manager.cancel("a"*12)
        assert proc.returncode is not None
        assert (await read())["status"]=="cancelled"
    asyncio.run(run())


async def http_call(path,method="GET",body=b"",headers=None):
    """Exercise the full ASGI middleware, parsing and routing without httpx."""
    sent=[]; consumed=False
    async def receive():
        nonlocal consumed
        if not consumed:
            consumed=True
            return {"type":"http.request","body":body,"more_body":False}
        await asyncio.Event().wait()
    async def send(message): sent.append(message)
    scope={"type":"http","asgi":{"version":"3.0"},"http_version":"1.1","scheme":"http",
           "method":method,"path":path,"raw_path":path.encode(),"query_string":b"",
           "headers":headers or [],"server":("127.0.0.1",8000),"client":("127.0.0.1",1234)}
    await main.app(scope,receive,send)
    status=next(m["status"] for m in sent if m["type"]=="http.response.start")
    data=b"".join(m.get("body",b"") for m in sent if m["type"]=="http.response.body")
    return status,json.loads(data) if data else None


def test_http_upload_cancel_retry_and_size_limit(isolated):
    video=isolated/"fixture.mp4"
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),"-y","-f","lavfi","-i","testsrc2=size=64x64:rate=12",
                    "-t","1","-c:v","libx264",str(video)],check=True,capture_output=True)
    async def run():
        status,s=await http_call("/sessions","POST",b'{"name":"HTTP integration","source":"upload"}',[(b"content-type",b"application/json")])
        assert status==200
        boundary=b"studio-test-boundary"
        body=b"--"+boundary+b'\r\nContent-Disposition: form-data; name="file"; filename="clip.mp4"\r\nContent-Type: video/mp4\r\n\r\n'+video.read_bytes()
        body+=b"\r\n--"+boundary+b'\r\nContent-Disposition: form-data; name="duration_seconds"\r\n\r\n1\r\n--'+boundary+b"--\r\n"
        status,_=await http_call(f'/sessions/{s["id"]}/upload',"POST",body,[(b"content-type",b"multipart/form-data; boundary="+boundary)])
        assert status==200
        assert (await read(s["id"]))["status"]=="queued"
        assert (await http_call(f'/sessions/{s["id"]}/cancel',"POST"))[0]==200
        assert (await http_call(f'/sessions/{s["id"]}/retry',"POST"))[0]==200
        assert (await http_call(f'/sessions/{s["id"]}/retry',"POST"))[0]==409
        assert (await http_call(f'/sessions/{s["id"]}/upload',"POST",b"",[(b"content-length",str(2**31).encode())]))[0]==413
    asyncio.run(run())


def test_chunked_body_is_bounded_before_spooling(isolated,monkeypatch):
    from app import upload_limit
    monkeypatch.setattr(upload_limit,"MAX_UPLOAD_BYTES",8)
    async def run():
        status,_=await http_call('/sessions/'+'a'*12+'/upload',"POST",b"x"*70000,
                                [(b"content-type",b"multipart/form-data; boundary=x")])
        assert status==413
    asyncio.run(run())


def test_parent_pipe_loss_exits_real_worker_without_touching_gpu(isolated):
    import os
    async def run():
        lock=queue.FileLock(queue.SESSIONS_ROOT/".gpu.lock")
        try:
            env=dict(os.environ,V4D_DB_PATH=str(db.DB_PATH),V4D_SESSIONS_ROOT=str(queue.SESSIONS_ROOT))
            proc=await asyncio.create_subprocess_exec(sys.executable,"-m","app.job_worker","a"*12,
                cwd=str(queue.BACKEND_ROOT),env=env,stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,stderr=asyncio.subprocess.PIPE)
            # Interpreter/antivirus startup under a concurrent GPU job is not
            # watchdog response time. Keep the strict 5s EOF bound after ready.
            assert (await asyncio.wait_for(proc.stdout.readline(),30)).strip()==b'V4D_PARENT_WATCHDOG_READY'
            proc.stdin.close()
            await asyncio.wait_for(proc.communicate(),5)
            assert proc.returncode==70
        finally: lock.close()
    asyncio.run(run())


def test_parent_watchdog_does_not_lock_standard_streams(isolated):
    # Several ML imports inspect stdin's terminal status. The parent watchdog
    # must not hold BufferedReader's lock while waiting for pipe EOF.
    code=("import os,sys,time,threading; from app.job_worker import watch_parent; "
          "threading.Thread(target=watch_parent,daemon=True).start(); time.sleep(.1); "
          "sys.stdin.flush(); import numpy; print(numpy.__version__,sys.stdin.isatty(),flush=True); os._exit(0)")
    proc=subprocess.Popen([sys.executable,"-c",code],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    try:
        assert proc.wait(timeout=5)==0
    finally:
        if proc.poll() is None:
            import os
            if os.name=="nt": subprocess.run(["taskkill","/PID",str(proc.pid),"/T","/F"],capture_output=True)
            else: proc.kill()
        proc.communicate(timeout=5)


def test_shutdown_does_not_demote_a_just_completed_capture(isolated):
    async def run():
        await session(status="complete")
        manager=queue.JobManager()
        manager.process=SimpleNamespace(returncode=0)
        manager.session_id="a"*12
        await manager.stop()
        assert (await read())["status"]=="complete"
    asyncio.run(run())
