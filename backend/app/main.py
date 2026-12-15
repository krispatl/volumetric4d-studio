from __future__ import annotations

import asyncio
import logging
import os
import json
import shutil
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel

from app import db
from app.paths import SESSIONS_ROOT, FIDELITY_WORK_ROOT, session_dir, allocate_fidelity_workspace
from app.jobs import jobs, ACTIVE
from app.media import MAX_UPLOAD_BYTES, validate_range, validate_video, parse_subject
from app.upload_limit import UploadLimitMiddleware
from app.ws_hub import hub

@asynccontextmanager
async def lifespan(app: FastAPI):
    # uvicorn's own logging config only attaches handlers to its `uvicorn.*`
    # loggers, so this app's module loggers have no handler of their own and
    # anything they emit below WARNING is dropped by logging's last-resort
    # handler. That silently swallowed the pipeline's real diagnostics -- for
    # example the photometric fit's metrics and which frames the
    # subject-presence gate rejected, both logged at INFO from
    # app.pipeline.stage_reconstruct. Configure the app's own logger tree once
    # at startup so those actually reach the console.
    app_logger = logging.getLogger("app")
    if not app_logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(levelname)s:     %(name)s - %(message)s"))
        app_logger.addHandler(handler)
    app_logger.setLevel(os.environ.get("V4D_LOG_LEVEL", "INFO").upper())
    app_logger.propagate = False

    await db.init_db()
    SESSIONS_ROOT.mkdir(parents=True, exist_ok=True)
    await jobs.start()
    try:
        yield
    finally:
        await jobs.stop()


app = FastAPI(title="Volumetric 4D Studio API", lifespan=lifespan)
from app.multicam import router as multicam_router
app.include_router(multicam_router)
unity_export_gate = asyncio.Semaphore(1)
app.add_middleware(UploadLimitMiddleware)

# NOTE: GZipMiddleware was removed here (was: `app.add_middleware(GZipMiddleware,
# minimum_size=1024)`). It was added purely to compress the old all-JSON
# "volumetric4d.frames.v2" export (`export/frames.json`), which at the Dense
# Per-Pixel Splatting pass's point density measured 368MB and took a real
# measured 26.9s of synchronous CPU time to gzip (compresslevel=9) on every
# single request -- see research/REAL_INTEGRATION_LOG.md's "Dense Per-Pixel
# Splatting" and "Binary Export -- Backend" sections. The new
# "volumetric4d.frames.v3-bin" export replaces that JSON file with
# `frames.bin` (raw binary, served uncompressed on purpose -- this app runs
# locally over loopback, so skipping compression entirely is strictly
# better than paying to compress it) plus a small `manifest.json`. No other
# route in this app serves a response anywhere near gzip's 1KB threshold in
# a way that would meaningfully benefit, so the middleware was removed
# outright rather than re-scoped.

cors_origins = [
    origin.strip()
    for origin in os.environ.get(
        "V4D_CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173,"
        "http://localhost:4173,http://127.0.0.1:4173",
    ).split(",")
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health() -> dict:
    return {"ok": True, "app": "volumetric4d-studio", "queue": "persistent-worker-v1",
            "initialization_providers": ["body", "sharp"],
            "storage_free_bytes": shutil.disk_usage(SESSIONS_ROOT).free,
            "storage_reserve_bytes": 2 * 1024**3}


class CreateSessionBody(BaseModel):
    name: str = "Untitled capture"
    source: str = "webcam"


class FidelityRebuildBody(BaseModel):
    point_budget: int = 400000
    geometry_provider: str = "smplx"
    initialization_provider: str = 'body'


@app.post("/sessions/{session_id}/rebuild-fidelity")
async def rebuild_fidelity(session_id: str, body: FidelityRebuildBody):
    if len(session_id) != 12 or any(c not in "0123456789abcdef" for c in session_id):
        raise HTTPException(422, "Invalid session id")
    if body.point_budget not in (400000, 800000, 1200000) or body.geometry_provider not in ("smplx", "sam3d_body"):
        raise HTTPException(422, "Choose 400K, 800K or 1.2M and smplx or sam3d_body")
    if body.initialization_provider not in ('body','sharp'):raise HTTPException(422,'Unknown initialization provider')
    candidate=body.model_dump()
    if body.initialization_provider=='body':candidate.pop('initialization_provider')
    else:
        from app.workers.sharp_sequence import check_available
        try:check_available()
        except RuntimeError as exc:raise HTTPException(409,str(exc)) from exc
    async with jobs.gate:
        conn = await db.get_db()
        try:
            parent = await db.get_session(conn, session_id)
            # A direct rebuild may use a soft-removed source whose files are
            # retained. Never restore or modify its library state implicitly.
            if not parent or parent['status'] != 'complete':
                raise HTTPException(409, "Choose a completed capture with retained source files")
            meta = json.loads(parent['meta_json'])
            if body.initialization_provider=='sharp' and (meta.get('reconstruction_mode')=='native4d_multicam_fidelity' or meta.get('multiview') or parent['source']=='multiview'):
                raise HTTPException(422,'SHARP research currently supports single-camera captures only')
            if not meta.get('subject_point') or not parent['video_path'] or not Path(parent['video_path']).is_file():
                raise HTTPException(409, "The original video and selected subject are required")
            for pending in await db.list_sessions(conn):
                pm = json.loads(pending['meta_json'])
                if pending['status'] in ACTIVE and pm.get('rebuild_from') == session_id and pm.get('fidelity_candidate') == candidate:
                    return pending
            FIDELITY_WORK_ROOT.mkdir(parents=True, exist_ok=True)
            if shutil.disk_usage(FIDELITY_WORK_ROOT).free < 15 * 1024**3:
                raise HTTPException(507, "Fidelity rebuild requires 15 GB free on its work volume")
            child = uuid.uuid4().hex[:12]
            allocate_fidelity_workspace(child, SESSIONS_ROOT)
            await db.create_session(conn, child, parent['name'] + (' · Fidelity + SHARP · Experimental' if body.initialization_provider=='sharp' else ' · Fidelity R5'), datetime.now(timezone.utc).isoformat(), 'upload')
            meta.pop('refine_from', None)
            meta.update(rebuild_from=session_id, fidelity_candidate=candidate, reconstruction_mode='native4d_fidelity')
            await db.update_session(conn, child, status='queued', video_path=parent['video_path'], meta=meta,
                                    progress_message='New full-quality rebuild; original capture preserved')
            return await db.get_session(conn, child)
        finally:
            await conn.close()


@app.post("/sessions")
async def create_session(body: CreateSessionBody) -> dict:
    conn = await db.get_db()
    try:
        session_id = uuid.uuid4().hex[:12]
        created_at = datetime.now(timezone.utc).isoformat()
        await db.create_session(conn, session_id, body.name, created_at, body.source)
        return await db.get_session(conn, session_id)
    finally:
        await conn.close()


@app.get("/sessions")
async def get_sessions(trash: bool = False) -> list[dict]:
    conn = await db.get_db()
    try:
        return await db.list_sessions(conn, trash=trash)
    finally:
        await conn.close()


@app.get("/sessions/{session_id}")
async def get_session(session_id: str) -> dict:
    conn = await db.get_db()
    try:
        session = await db.get_session(conn, session_id)
        if not session:
            raise HTTPException(404, "session not found")
        return session
    finally:
        await conn.close()


@app.delete("/sessions/{session_id}")
async def delete_session(session_id: str) -> dict:
    conn = await db.get_db()
    try:
        session = await db.get_session(conn, session_id)
        if not session:
            raise HTTPException(404, "session not found")
        if session["status"] in ACTIVE:
            raise HTTPException(409, "Cancel the job before moving it to trash")
        if not await db.delete_session(conn, session_id):
            raise HTTPException(409, "The session became active. Cancel the job before moving it to trash")
        return {"ok": True}
    finally:
        await conn.close()


@app.post("/sessions/{session_id}/restore")
async def restore_session(session_id: str):
    conn = await db.get_db()
    try:
        if not await db.get_session(conn, session_id):
            raise HTTPException(404, "session not found")
        await db.update_session(conn, session_id, deleted_at=None)
        return {"ok": True}
    finally:
        await conn.close()


@app.post("/sessions/{session_id}/cancel")
async def cancel_job(session_id: str):
    if not await jobs.cancel(session_id):
        raise HTTPException(409, "Only queued or running jobs can be cancelled")
    return {"ok": True}


@app.post("/sessions/{session_id}/retry")
async def retry_job(session_id: str):
    if not await jobs.retry(session_id):
        raise HTTPException(409, "Retry needs a failed, interrupted or cancelled job with its original video")
    return {"ok": True}


@app.post("/sessions/{session_id}/refine")
async def refine_fidelity(session_id: str):
    if len(session_id)!=12 or any(c not in '0123456789abcdef' for c in session_id):
        raise HTTPException(422,'Invalid session id')
    async with jobs.gate:
        conn=await db.get_db()
        try:
            parent=await db.get_session(conn,session_id)
            if not parent or parent['status']!='complete' or parent['deleted_at']:
                raise HTTPException(409,'Choose a completed, visible Fidelity capture')
            source=session_dir(session_id, SESSIONS_ROOT)
            try:report=json.loads((source/'export/training_report.json').read_text(encoding='utf-8'))
            except (OSError,ValueError):raise HTTPException(409,'Capture training metadata is missing')
            config=report.get('training_config',{})
            if not config.get('fidelity') or config.get('fidelity_revision')!=3:
                raise HTTPException(409,'Refine requires a revision-3 Fidelity capture. New Fidelity uploads already include finishing.')
            if not all((source/p).is_file() for p in ('export/scene.4dgs','export/fidelity_checkpoint.pt','selected/observations.json')):
                raise HTTPException(409,'Capture checkpoint or selected observations are missing')
            if not parent['video_path'] or not Path(parent['video_path']).is_file():
                raise HTTPException(409,'Original capture video is missing')
            for pending in await db.list_sessions(conn):
                if pending['status'] in {'queued','processing'} and json.loads(pending['meta_json']).get('refine_from')==session_id:
                    return pending
            if shutil.disk_usage(SESSIONS_ROOT).free<3*1024**3:
                raise HTTPException(507,'Finishing needs at least 3 GB free, including the 2 GB safety reserve')
            new_id=uuid.uuid4().hex[:12]
            await db.create_session(conn,new_id,parent['name']+' · Fidelity finish',datetime.now(timezone.utc).isoformat(),'upload')
            meta=json.loads(parent['meta_json']);meta['refine_from']=session_id
            await db.update_session(conn,new_id,status='queued',video_path=parent['video_path'],meta=meta,
                                    progress_message='Waiting for the GPU — original capture preserved')
            return await db.get_session(conn,new_id)
        finally:await conn.close()


@app.post("/sessions/{session_id}/upload")
async def upload_video(
    session_id: str,
    file: UploadFile = File(...),
    reconstruction_mode: str = Form("native4d"),
    start_seconds: float = Form(0),
    duration_seconds: float = Form(20),
    subject_point: Annotated[str | None, Form()] = None,
    initialization_provider: Annotated[str, Form()] = 'body',
) -> dict:
    if initialization_provider not in ('body','sharp') or (initialization_provider=='sharp' and reconstruction_mode!='native4d_fidelity'):
        raise HTTPException(422,'SHARP initialization requires Fidelity')
    if initialization_provider=='sharp':
        from app.workers.sharp_sequence import check_available
        try:check_available()
        except RuntimeError as exc:raise HTTPException(409,str(exc)) from exc
    if reconstruction_mode not in {"fast", "quality", "native4d", "native4d_ultra", "native4d_adaptive", "native4d_fidelity"}:
        raise HTTPException(422, "reconstruction_mode must be 'native4d_fidelity', 'native4d_adaptive', 'native4d_ultra', 'native4d', 'fast' or 'quality'")
    if len(session_id) != 12 or any(c not in "0123456789abcdef" for c in session_id):
        raise HTTPException(422, "Invalid session id")
    try:
        validate_range(start_seconds, duration_seconds)
        subject = parse_subject(subject_point)
        if reconstruction_mode == "native4d_fidelity" and subject is None:
            raise ValueError("Fidelity needs a selected person. Choose their torso on the first frame of your range.")
        if subject and reconstruction_mode in {"fast", "quality"}:
            raise ValueError("Subject selection is supported by native 4DGS modes only")
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    conn = await db.get_db()
    partial = None
    reserved = False
    try:
        session = await db.get_session(conn, session_id)
        if not session:
            raise HTTPException(404, "session not found")

        # The compare-and-set is atomic across concurrent requests. Existing
        # captures are immutable; retraining uses /retry, never another upload.
        cur = await conn.execute("UPDATE sessions SET status='uploading', error_message=NULL "
                                 "WHERE id=? AND status='created' AND video_path IS NULL AND deleted_at IS NULL", (session_id,))
        await conn.commit()
        if cur.rowcount != 1:
            raise HTTPException(409, "This session already has a video or an upload in progress. Create a new capture or retry its job.")
        reserved = True
        if initialization_provider=='sharp':
            FIDELITY_WORK_ROOT.mkdir(parents=True,exist_ok=True)
            if shutil.disk_usage(FIDELITY_WORK_ROOT).free<15*1024**3:raise HTTPException(507,'SHARP research requires 15 GB free on D:')
            if not (SESSIONS_ROOT/session_id/'workspace.json').exists():allocate_fidelity_workspace(session_id,SESSIONS_ROOT)
        work_dir = session_dir(session_id,SESSIONS_ROOT)
        work_dir.mkdir(parents=True, exist_ok=True)
        suffix = Path(file.filename or "capture.webm").suffix.lower()
        if suffix not in {".mp4", ".webm", ".mov", ".mkv", ".avi", ".m4v"}:
            raise HTTPException(422, "Choose MP4, WebM, MOV, MKV, AVI or M4V video")
        if file.size is not None and file.size > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "Video exceeds the 1 GB upload limit")
        required = (file.size if file.size is not None else MAX_UPLOAD_BYTES) + 2 * 1024**3
        if shutil.disk_usage(work_dir).free < required:
            raise HTTPException(507, "Not enough disk space. Keep at least 2 GB free in addition to the upload.")
        video_path = work_dir / f"raw{suffix}"
        partial = work_dir / f"upload-{uuid.uuid4().hex}.partial"
        size = 0
        with partial.open("xb") as out:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                size += len(chunk)
                if size > MAX_UPLOAD_BYTES:
                    raise HTTPException(413, "Video exceeds the 1 GB upload limit")
                out.write(chunk)
            out.flush()
            os.fsync(out.fileno())
        if not size:
            raise HTTPException(422, "Video is empty")
        try:
            await validate_video(partial, start_seconds)
        except (ValueError, asyncio.TimeoutError) as exc:
            raise HTTPException(422, str(exc) or "Video validation timed out") from exc
        # The same-volume rename publishes a complete file, never a half-upload.
        partial.replace(video_path)
        await db.update_session(
            conn,
            session_id,
            video_path=str(video_path),
            status="queued",
            progress_message="Waiting for the GPU",
            meta={**json.loads(session["meta_json"]), "reconstruction_mode": reconstruction_mode,
                  "start_seconds": start_seconds, "duration_seconds": duration_seconds, "source_bytes": size,
                  "subject_point": subject,
                  **({'fidelity_candidate':{'point_budget':400000,'geometry_provider':'smplx','initialization_provider':'sharp'},'research_only':True} if initialization_provider=='sharp' else {})},
        )
    except BaseException:
        if reserved:
            # Never roll back a publication that already committed successfully.
            await conn.execute("UPDATE sessions SET status='created', error_message='Upload did not finish. Please try again.' "
                               "WHERE id=? AND status='uploading'", (session_id,))
            await conn.commit()
        raise
    finally:
        if partial and partial.exists():
            partial.unlink()
        await file.close()
        await conn.close()
    return {"ok": True, "video_path": str(video_path)}


@app.get("/sessions/{session_id}/export/frames.json")
async def get_export(session_id: str) -> FileResponse:
    # Legacy v1/v2 sessions only -- new sessions (format
    # "volumetric4d.frames.v3-bin") no longer write this file at all (see
    # stage_export.py). Left in place, untouched, so old sessions already
    # on disk keep working exactly as before.
    export_path = session_dir(session_id, SESSIONS_ROOT) / "export" / "frames.json"
    if not export_path.exists():
        raise HTTPException(404, "export not ready")
    return FileResponse(export_path, media_type="application/json")


@app.get("/sessions/{session_id}/export/manifest.json")
async def get_export_manifest(session_id: str) -> FileResponse:
    manifest_path = session_dir(session_id, SESSIONS_ROOT) / "export" / "manifest.json"
    if not manifest_path.exists():
        raise HTTPException(404, "export not ready")
    return FileResponse(manifest_path, media_type="application/json")


@app.get("/sessions/{session_id}/export/frames.bin")
async def get_export_frames_bin(session_id: str) -> FileResponse:
    bin_path = session_dir(session_id, SESSIONS_ROOT) / "export" / "frames.bin"
    if not bin_path.exists():
        raise HTTPException(404, "export not ready")
    # application/octet-stream, and deliberately NOT run through gzip (the
    # GZipMiddleware that used to wrap every response here was removed
    # outright -- see the comment above app.add_middleware(CORSMiddleware, ...)
    # for the real measured numbers this decision is based on).
    return FileResponse(bin_path, media_type="application/octet-stream")


@app.get("/sessions/{session_id}/export/scene.4dgs")
async def get_native_export(session_id: str) -> FileResponse:
    path = session_dir(session_id, SESSIONS_ROOT) / "export" / "scene.4dgs"
    if not path.is_file():
        raise HTTPException(404, "native 4DGS export not ready")
    return FileResponse(path, media_type="application/octet-stream", filename="capture.4dgs")


@app.get("/sessions/{session_id}/export/training_report.json")
async def get_training_report(session_id: str) -> FileResponse:
    path = session_dir(session_id, SESSIONS_ROOT) / "export" / "training_report.json"
    if not path.is_file():
        raise HTTPException(404, "training report not ready")
    return FileResponse(path, media_type="application/json")


@app.get("/sessions/{session_id}/export/unity.zip")
async def get_unity_export(session_id: str, profile: str = "pico-quality"):
    if len(session_id)!=12 or any(c not in "0123456789abcdef" for c in session_id):
        raise HTTPException(422,"Invalid session id")
    from app.unity_export import ACTIVE_BUDGETS
    if profile not in {"pico-balanced","pico-quality", *ACTIVE_BUDGETS}:
        raise HTTPException(422,"Choose a Pico legacy or active-budget profile")
    path=session_dir(session_id, SESSIONS_ROOT)/"export"/"scene.4dgs"
    conn=await db.get_db()
    try:
        session=await db.get_session(conn,session_id)
    finally:
        await conn.close()
    if not session or session['status']!='complete' or not path.is_file():
        raise HTTPException(409,"Complete a native reconstruction before exporting to Unity")
    from app.unity_export import unity_bundle
    capture_meta=json.loads(session['meta_json'])
    capture=dict(id=session_id,name=session['name'],source_session_id=capture_meta.get('rebuild_from',session_id),
                 start_seconds=capture_meta.get('start_seconds',0),duration_seconds=capture_meta.get('duration_seconds'))
    async with unity_export_gate:
        try:
            payload=await asyncio.to_thread(unity_bundle,path,profile,capture=capture)
        except ValueError as exc:
            raise HTTPException(422,str(exc)) from exc
    return Response(payload,media_type="application/zip",headers={
        "Content-Disposition":f'attachment; filename="capture-{session_id}-{profile}.zip"'})


@app.get("/sessions/{session_id}/export/validation/{frame}/{background}")
async def get_validation_image(session_id: str, frame: int, background: str) -> FileResponse:
    if (len(session_id) != 12 or any(c not in "0123456789abcdef" for c in session_id)
            or not 0 <= frame < 600 or background not in {"black", "white"}):
        raise HTTPException(422, "Invalid validation image reference")
    prefix = "validation_white" if background == "white" else "validation"
    path = session_dir(session_id, SESSIONS_ROOT) / "export" / f"{prefix}_{frame:04d}.png"
    if not path.is_file():
        raise HTTPException(404, "Validation image unavailable; older captures may not include it")
    return FileResponse(path, media_type="image/png")


@app.get("/sessions/{session_id}/selection/{asset}")
async def selection_diagnostics(session_id: str, asset: str):
    import re
    if not re.fullmatch(r"[0-9a-f]{12}", session_id) or not re.fullmatch(r"report\.json|preview_[0-9]{4}\.jpg", asset):
        raise HTTPException(422, "Invalid diagnostic reference")
    path = session_dir(session_id, SESSIONS_ROOT) / "selected" / asset
    if not path.is_file():
        raise HTTPException(404, "Selected-person diagnostics not ready")
    return FileResponse(path, media_type="application/json" if asset.endswith("json") else "image/jpeg")


@app.websocket("/ws/sessions/{session_id}")
async def ws_session(websocket: WebSocket, session_id: str) -> None:
    await hub.connect(session_id, websocket)
    try:
        while True:
            await websocket.receive_text()  # client doesn't send anything meaningful; keeps conn open
    except WebSocketDisconnect:
        pass
    finally:
        await hub.disconnect(session_id, websocket)
