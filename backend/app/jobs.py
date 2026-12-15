"""Durable FIFO queue; one isolated, cancellable GPU worker at a time.

SQLite owns job state, not a websocket connection. A held stdin pipe makes
workers exit if their parent server disappears. OS locks exclude duplicate
queue managers and overlapping CUDA workers during restart/reload.
"""
from __future__ import annotations

import asyncio
import logging
import os
import sys
import shutil
from pathlib import Path

from app import db
from app.paths import BACKEND_ROOT, SESSIONS_ROOT, session_dir

log = logging.getLogger(__name__)
ACTIVE = {"queued", "processing", "uploading"}
RETRYABLE = {"error", "cancelled", "interrupted"}


class FileLock:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.file = path.open("a+b")
        try:
            # Windows byte-range locks also deny reads of the locked byte.
            # fstat checks size without touching that byte or leaking a handle.
            if os.fstat(self.file.fileno()).st_size == 0:
                self.file.write(b"0")
                self.file.flush()
            self.file.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(self.file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self.file.close()
            raise RuntimeError(f"Another studio worker owns {path.name}") from None

    def close(self):
        self.file.close()


async def update(id_: str, **fields):
    conn = await db.get_db()
    try:
        await db.update_session(conn, id_, **fields)
    finally:
        await conn.close()


class JobManager:
    def __init__(self):
        self.gate = asyncio.Lock()
        self.task = None
        self.process = None
        self.session_id = None
        self.lock = None

    async def start(self):
        self.lock = FileLock(SESSIONS_ROOT / ".queue.lock")
        conn = await db.get_db()
        try:
            await conn.execute("UPDATE sessions SET status='interrupted', "
                               "error_message='Studio stopped before this job finished. Retry to continue; Fidelity reuses its last matching checkpoint.' "
                               "WHERE status='processing'")
            await conn.execute("UPDATE sessions SET status='created', "
                               "error_message='Upload interrupted. Select the original video and upload again.' "
                               "WHERE status='uploading'")
            await conn.commit()
        finally:
            await conn.close()
        self.task = asyncio.create_task(self._loop())

    async def stop(self):
        if self.task:
            self.task.cancel()
            try:
                await self.task
            except asyncio.CancelledError:
                pass
        async with self.gate:
            if self.process:
                await self._terminate()
                conn=await db.get_db()
                try:
                    # Completion may have committed just before shutdown.
                    # Never demote a successfully exported capture to interrupted.
                    await conn.execute("UPDATE sessions SET status='interrupted', "
                                       "error_message='Studio stopped. Retry to continue; Fidelity reuses its last matching checkpoint.' "
                                       "WHERE id=? AND status='processing'", (self.session_id,))
                    await conn.commit()
                finally:
                    await conn.close()
                self.process = self.session_id = None
        if self.lock:
            self.lock.close()

    async def _terminate(self):
        proc = self.process
        if proc and proc.returncode is None:
            # Kill only this owned worker tree (including an in-flight FFmpeg
            # extraction). The stdin watchdog also handles unexpected parent loss.
            if os.name == "nt":
                killer = await asyncio.create_subprocess_exec(
                    "taskkill", "/PID", str(proc.pid), "/T", "/F",
                    stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL,
                    creationflags=0x08000000,
                )
                await killer.wait()
            if proc.stdin:
                proc.stdin.close()
            try:
                proc.terminate()
            except ProcessLookupError:
                pass
            await proc.wait()

    async def cancel(self, id_: str):
        async with self.gate:
            conn = await db.get_db()
            try:
                session = await db.get_session(conn, id_)
                if not session or session["status"] not in {"queued", "processing"}:
                    return False
                if self.session_id == id_:
                    await self._terminate()
                    self.process = self.session_id = None
                    latest=await db.get_session(conn,id_)
                    if latest and latest["status"]=="complete":
                        return False
                await db.update_session(conn, id_, status="cancelled", error_message=None,
                                        progress_message="Cancelled. Original video retained; Fidelity retry reuses its last matching checkpoint when available.")
                return True
            finally:
                await conn.close()

    async def retry(self, id_: str):
        async with self.gate:
            conn = await db.get_db()
            try:
                s = await db.get_session(conn, id_)
                if not s or s["status"] not in RETRYABLE or s["deleted_at"] or not s["video_path"]:
                    return False
                if not Path(s["video_path"]).is_file():
                    return False
                await db.update_session(conn, id_, status="queued", error_message=None,
                                        current_stage=None, progress_pct=0, progress_message="Waiting for the GPU")
                return True
            finally:
                await conn.close()

    async def _tick(self):
        async with self.gate:
            if self.process:
                if self.process.returncode is None:
                    return
                conn = await db.get_db()
                try:
                    s = await db.get_session(conn, self.session_id)
                    if s and s["status"] == "processing":
                        await db.update_session(conn, self.session_id, status="error",
                                                error_message=f"Worker exited unexpectedly (code {self.process.returncode}). See worker.log; retry is available.")
                finally:
                    await conn.close()
                self.process = self.session_id = None
            conn = await db.get_db()
            try:
                cur = await conn.execute("SELECT * FROM sessions WHERE status='queued' AND deleted_at IS NULL ORDER BY created_at,id LIMIT 1")
                s = await cur.fetchone()
                if not s:
                    return
                id_ = s["id"]
                work = session_dir(id_, SESSIONS_ROOT)
                work.mkdir(parents=True, exist_ok=True)
                if shutil.disk_usage(work).free < 2 * 1024**3:
                    await db.update_session(conn,id_,status="error",error_message="Disk space is low. Free at least 2 GB, preferably 10 GB for Ultra, then retry.")
                    return
                await db.update_session(conn, id_, status="processing", progress_message="Starting reconstruction worker")
                env = dict(os.environ, V4D_DB_PATH=str(db.DB_PATH), V4D_SESSIONS_ROOT=str(SESSIONS_ROOT))
                try:
                    with (work / "worker.log").open("ab") as output:
                        self.process = await asyncio.create_subprocess_exec(
                            sys.executable, "-u", "-m", "app.job_worker", id_, cwd=str(BACKEND_ROOT), env=env,
                            stdin=asyncio.subprocess.PIPE, stdout=output, stderr=output,
                            creationflags=0x08000000 if os.name == "nt" else 0,
                        )
                    self.session_id = id_
                except Exception as exc:
                    await db.update_session(conn, id_, status="error", error_message=f"Could not start worker: {exc}")
            finally:
                await conn.close()

    async def _loop(self):
        while True:
            try:
                await self._tick()
            except Exception:
                log.exception("Queue tick failed; will retry")
            await asyncio.sleep(1)


jobs = JobManager()
