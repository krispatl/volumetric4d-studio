"""Private subprocess entrypoint. Never run this as another HTTP server."""
import asyncio
import json
import os
import sys
import threading
import faulthandler
import time
from pathlib import Path

from app import db
from app.jobs import FileLock
from app.paths import SESSIONS_ROOT


def watch_parent(on_ready=None):
    if os.name == "nt":
        # A blocking CRT stdin read in a background thread deadlocked NumPy's
        # native module initialization on this machine. Peek on the pipe handle
        # instead; no other thread reads it. This still detects parent loss
        # while the main thread is blocked in a native training function.
        # https://learn.microsoft.com/windows/win32/api/namedpipeapi/nf-namedpipeapi-peeknamedpipe
        import ctypes
        import msvcrt
        from ctypes import wintypes
        kernel=ctypes.WinDLL("kernel32",use_last_error=True)
        peek=kernel.PeekNamedPipe
        peek.argtypes=[wintypes.HANDLE,ctypes.c_void_p,wintypes.DWORD,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p]
        peek.restype=wintypes.BOOL
        handle=msvcrt.get_osfhandle(sys.stdin.fileno())
        if on_ready:on_ready()
        while peek(handle,None,0,None,None,None):
            time.sleep(.25)
    else:
        if on_ready:on_ready()
        os.read(sys.stdin.fileno(),1)
    os._exit(70)  # Parent died/closed the pipe, even if CUDA is blocked.


async def acquire_gpu_lock(path, timeout=4*3600, on_wait=None):
    """Wait politely behind an external Lab render/build; parent cancellation
    still terminates this lightweight worker before it loads CUDA libraries.
    """
    deadline=time.monotonic()+timeout;announced=False
    while True:
        try:
            return FileLock(path)
        except RuntimeError:
            if not announced:
                print('Waiting for the shared GPU; existing training/renderer is not interrupted',flush=True)
                if on_wait is not None:await on_wait()
                announced=True
            if time.monotonic()>=deadline:raise RuntimeError('Shared GPU wait timed out; existing owner was not interrupted')
            await asyncio.sleep(.5)


async def main():
    async def waiting():
        conn=await db.get_db()
        try:await db.update_session(conn,sys.argv[1],progress_message='Waiting for the shared GPU — existing training or Fidelity Lab validation is preserved')
        finally:await conn.close()
    lock=await acquire_gpu_lock(SESSIONS_ROOT/'.gpu.lock',on_wait=waiting)
    try:
        conn = await db.get_db()
        try:
            session = await db.get_session(conn, sys.argv[1])
        finally:
            await conn.close()
        if not session or session["status"] != "processing":
            return
        print("Worker acquired GPU lock; loading reconstruction libraries",flush=True)
        faulthandler.dump_traceback_later(60,repeat=False)
        try:
            from app.pipeline.orchestrator import run_pipeline
        finally:
            faulthandler.cancel_dump_traceback_later()
        meta = json.loads(session["meta_json"])
        if meta.get('reconstruction_mode')=='native4d_multicam_fidelity':
            from app.pipeline.multicam_pipeline import run_multicam
            await run_multicam(session)
            return
        if meta.get('fidelity_polish'):
            from app.workers.fidelity_polish import run_polish
            await run_polish(session,meta['fidelity_polish'])
            return
        await run_pipeline(session["id"], Path(session["video_path"]), meta.get("reconstruction_mode", "native4d"),
                           start_seconds=meta.get("start_seconds", 0), duration_seconds=meta.get("duration_seconds", 20),
                           subject_point=meta.get("subject_point"),refine_from=meta.get('refine_from'),
                           fidelity_candidate=meta.get('fidelity_candidate'))
    finally:
        lock.close()


if __name__ == "__main__":
    ready=threading.Event()
    def watchdog_ready():
        print('V4D_PARENT_WATCHDOG_READY',flush=True)
        ready.set()
    threading.Thread(target=watch_parent,args=(watchdog_ready,),daemon=True).start()
    if not ready.wait(timeout=10):
        raise RuntimeError('Parent watchdog did not initialize; refusing to acquire the GPU')
    asyncio.run(main())
