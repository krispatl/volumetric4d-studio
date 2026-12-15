"""Runs a session's full pipeline (preprocess -> reconstruct -> export),
persisting progress to SQLite and broadcasting it over the session's
WebSocket channel as it goes.
"""
from __future__ import annotations

import asyncio
import json
import traceback
from pathlib import Path

from app import db
from app.paths import SESSIONS_ROOT, session_dir
from app.ws_hub import hub
from app.pipeline import stage_preprocess, stage_reconstruct, stage_export

# RVM and CUDA state are shared. Run one pipeline per backend process.
PIPELINE_LOCK = asyncio.Lock()


async def _update(session_id: str, **fields) -> None:
    """Open a short-lived aiosqlite connection for one update, matching the
    per-call open/close pattern already used everywhere else (db.py's own
    helpers are called this way from every main.py route handler) instead
    of holding one connection open for the whole, possibly minutes-long,
    pipeline run."""
    conn = await db.get_db()
    try:
        await db.update_session(conn, session_id, **fields)
    finally:
        await conn.close()


async def _emit(session_id: str, stage: str, pct: float, message: str) -> None:
    await _update(session_id, current_stage=stage, progress_pct=pct, progress_message=message)
    await hub.broadcast(session_id, {"type": "progress", "stage": stage, "pct": pct, "message": message})


async def _persist_matting_degraded(session_id: str, message: str) -> None:
    """Record a degraded-matting notice into the session's meta_json so it's
    visible even after a page reload, not just in the live WS stream that
    `_emit` already carried it through. db.update_session's `meta=` kwarg
    JSON-encodes and overwrites meta_json wholesale, so read-modify-write
    to avoid clobbering any other meta already stored for this session."""
    conn = await db.get_db()
    try:
        session = await db.get_session(conn, session_id)
        meta = {}
        if session and session.get("meta_json"):
            try:
                meta = json.loads(session["meta_json"])
            except (TypeError, ValueError):
                meta = {}
        meta["matting_degraded"] = message
        await db.update_session(conn, session_id, meta=meta)
    finally:
        await conn.close()


async def run_pipeline(
    session_id: str,
    video_path: Path,
    reconstruction_mode: str = "native4d",
    *, start_seconds: float = 0, duration_seconds: float = 20, subject_point=None,refine_from=None, fidelity_candidate=None,
) -> None:
    async with PIPELINE_LOCK:
        await _run_pipeline(session_id, video_path, reconstruction_mode, start_seconds, duration_seconds, subject_point,refine_from, fidelity_candidate)


async def _run_pipeline(
    session_id: str, video_path: Path, reconstruction_mode: str,
    start_seconds: float = 0, duration_seconds: float = 20, subject_point=None,refine_from=None, fidelity_candidate=None,
) -> None:
    try:
        await _update(session_id, status="processing", current_stage="preprocess", progress_pct=0.0)
        await hub.broadcast(session_id, {"type": "status", "status": "processing"})

        work_dir = session_dir(session_id, SESSIONS_ROOT)
        if refine_from is not None:
            if reconstruction_mode!='native4d_fidelity' or len(refine_from)!=12 or any(c not in '0123456789abcdef' for c in refine_from) or refine_from==session_id:
                raise ValueError('Invalid Fidelity source reference')
            from app.workers.fidelity_delivery import finish_capture
            loop=asyncio.get_running_loop()
            def finishing_progress(pct,message):
                asyncio.run_coroutine_threadsafe(_emit(session_id,'reconstruct',.05+.94*pct,message),loop).result()
            await asyncio.to_thread(finish_capture,session_dir(refine_from, SESSIONS_ROOT),work_dir,finishing_progress,
                                   source_metadata={'video_path':str(video_path),'start_seconds':start_seconds})
            export_path=work_dir/'export/scene.4dgs'
            await _update(session_id,status='complete',current_stage='done',progress_pct=1.,export_path=str(export_path))
            await hub.broadcast(session_id,{'type':'status','status':'complete','export_path':str(export_path)})
            return
        if subject_point:
            from app.pipeline.fidelity_preprocess import run_selected
            loop = asyncio.get_running_loop()
            def preprocessing_progress(pct, message):
                asyncio.run_coroutine_threadsafe(_emit(session_id, "preprocess", pct, message), loop).result()
            pre = await asyncio.to_thread(run_selected, video_path, work_dir, start_seconds, duration_seconds,
                subject_point, reconstruction_mode == "native4d_fidelity", preprocessing_progress)
        else:
            if reconstruction_mode == "native4d_fidelity":
                raise ValueError("Fidelity requires a selected person")
            pre = await stage_preprocess.run(
                video_path, work_dir,
                on_progress=lambda pct, msg: _emit(session_id, "preprocess", pct, msg),
                start_seconds=start_seconds, duration_seconds=duration_seconds,
            )

        if pre.get("matting_degraded"):
            await _persist_matting_degraded(session_id, pre["matting_degraded"])

        if reconstruction_mode in {"native4d", "native4d_ultra", "native4d_adaptive", "native4d_fidelity"}:
            if pre.get("matting_degraded"):
                raise RuntimeError("Native 4DGS requires working foreground matting. " + pre["matting_degraded"])
            from app.workers.spacetime_train import config_for_mode, train_native_4d
            config = config_for_mode(reconstruction_mode)
            if fidelity_candidate:
                from app.workers.spacetime_train import fidelity_candidate_config
                config = fidelity_candidate_config(fidelity_candidate['point_budget'], fidelity_candidate['geometry_provider'],
                                                   str(work_dir / 'geometry'),
                    initialization_provider=fidelity_candidate.get('initialization_provider','body'),
                    sharp_cache=str(work_dir/'sharp'),source_video=str(video_path),source_start=start_seconds)
            loop = asyncio.get_running_loop()
            def progress(pct, message):
                asyncio.run_coroutine_threadsafe(
                    _emit(session_id, "reconstruct", .40 + (.44 if reconstruction_mode=='native4d_fidelity' else .59)*pct, message), loop
                ).result()
            await asyncio.to_thread(
                train_native_4d, pre["frame_paths"], pre["masks"], pre["poses"],
                work_dir / "export", pre.get("fps", stage_preprocess.EXTRACT_FPS),
                config=config, progress=progress,
            )
            export_path = work_dir / "export" / "scene.4dgs"
            if reconstruction_mode=='native4d_fidelity':
                from app.workers.fidelity_delivery import finish_capture
                def finishing_progress(pct,message):
                    asyncio.run_coroutine_threadsafe(_emit(session_id,'reconstruct',.85+.14*pct,message),loop).result()
                await asyncio.to_thread(finish_capture,work_dir,work_dir,finishing_progress, active_export=bool(fidelity_candidate))
        else:
            frames = await stage_reconstruct.run(
                video_path, pre["frame_paths"], pre["poses"],
                on_progress=lambda pct, msg: _emit(session_id, "reconstruct", pct, msg),
                masks=pre.get("masks"), mode=reconstruction_mode,
            )
            export_path = await stage_export.run(
                frames, work_dir / "export", fps=stage_preprocess.EXTRACT_FPS,
                on_progress=lambda pct, msg: _emit(session_id, "export", pct, msg),
            )

        await _update(
            session_id,
            status="complete", current_stage="done", progress_pct=1.0,
            export_path=str(export_path),
        )
        await hub.broadcast(session_id, {"type": "status", "status": "complete", "export_path": str(export_path)})
        if fidelity_candidate:
            conn=await db.get_db()
            try:completed=await db.get_session(conn,session_id)
            finally:await conn.close()
            source=json.loads(completed['meta_json']).get('rebuild_from')
            if source:
                from app.workers.fidelity_benchmark import update_benchmark
                try:await update_benchmark(source)
                except Exception as audit_error:
                    import logging
                    logging.getLogger(__name__).warning('Model completed, but optional benchmark index failed: %s',audit_error)
    except Exception as exc:  # noqa: BLE001 — surface any stage failure to the UI
        tb = traceback.format_exc()
        message = str(exc)
        if reconstruction_mode == "native4d_fidelity" and type(exc).__name__ == "OutOfMemoryError":
            message = ("GPU memory exhausted. Close another GPU-heavy application, then Retry. "
                       "Your video and latest completed Fidelity checkpoint are retained. "
                       "Quality settings were not reduced automatically.")
        await _update(session_id, status="error", error_message=f"{message}\n{tb}")
        await hub.broadcast(session_id, {"type": "status", "status": "error", "message": message})
