"""Multi-angle take ingestion/alignment, deliberately separate from mono jobs.

Original camera files are immutable. Calibrated jobs use a separate perspective
trainer; they never pass extra angles to the monocular orthographic trainer.
"""
import asyncio
import hashlib
import json
import math
import mimetypes
import os
import re
import shutil
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from app import db
from app.media import MAX_UPLOAD_BYTES
from app.paths import FIDELITY_WORK_ROOT

router = APIRouter(prefix="/multicam", tags=["Multi-angle capture"])
CALIBRATION_LOCK = asyncio.Lock()
ROOT = Path(os.environ.get("V4D_MULTICAM_ROOT", str(FIDELITY_WORK_ROOT.parent / "multicam")))
SCHEMA = """
CREATE TABLE IF NOT EXISTS multi_takes(id TEXT PRIMARY KEY, name TEXT NOT NULL, created_at TEXT NOT NULL,
 revision INTEGER NOT NULL DEFAULT 0, settings TEXT NOT NULL DEFAULT '{}');
CREATE TABLE IF NOT EXISTS multi_cameras(id TEXT PRIMARY KEY, take_id TEXT NOT NULL, state TEXT NOT NULL,
 metadata TEXT NOT NULL DEFAULT '{}');
"""


async def connect():
    conn = await db.get_db()
    await conn.executescript(SCHEMA)
    return conn


def checked_id(value):
    if not re.fullmatch(r"[0-9a-f]{12}", value):
        raise HTTPException(422, "Invalid take or camera identifier")
    return value


class NewTake(BaseModel):
    name: str = Field(default="Multi-angle take", min_length=1, max_length=120)


class Alignment(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    revision: int = Field(ge=0)
    start_seconds: float = Field(default=0, ge=0, le=600)
    duration_seconds: float = Field(default=3, ge=.5, le=20)
    # Times of the SAME clap/flash in each original file, never guessed yaw.
    sync_marks: dict[str, float]
    calibration: dict | None = None


def validate_calibration(value, cameras):
    if value is None:
        return None
    if not isinstance(value, dict) or not isinstance(value.get("cameras"), dict) or value.get("convention") != "opencv_world_to_camera_metres" or set(value["cameras"]) != set(cameras):
        raise ValueError("Calibration needs every camera ID and convention opencv_world_to_camera_metres")
    clean = {"convention": value["convention"], "cameras": {}}
    for key, metadata in cameras.items():
        row = value["cameras"][key]
        if not isinstance(row, dict): raise ValueError("Each camera calibration must be an object")
        k = np.asarray(row.get("intrinsics"), dtype=float)
        pose = np.asarray(row.get("world_to_camera"), dtype=float)
        distortion = np.asarray(row.get("distortion", []), dtype=float)
        if k.shape != (3, 3) or pose.shape != (4, 4) or distortion.shape not in ((0,), (4,), (5,), (8,)):
            raise ValueError("Use a 3x3 intrinsic matrix, 4x4 pose and 0/4/5/8 distortion coefficients")
        if not all(np.isfinite(a).all() for a in (k, pose, distortion)):
            raise ValueError("Calibration values must be finite")
        if k[0, 0] <= 0 or k[1, 1] <= 0 or not np.allclose(k[2], [0, 0, 1]) or not np.isclose(k[1, 0], 0):
            raise ValueError("Invalid pinhole intrinsics")
        rotation = pose[:3, :3]
        if not np.allclose(pose[3], [0, 0, 0, 1]) or not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-4) or not np.isclose(np.linalg.det(rotation), 1, atol=1e-4):
            raise ValueError("Camera poses must be rigid rotations, not scale or reflection matrices")
        if row.get("image_size") != [metadata["width"], metadata["height"]]:
            raise ValueError("Calibration image_size must match the uploaded video's decoded width and height")
        clean["cameras"][key] = dict(intrinsics=k.tolist(), world_to_camera=pose.tolist(),
            distortion=distortion.tolist(), image_size=row["image_size"])
    return clean


def validate_alignment(body, cameras):
    if not cameras or set(body.sync_marks) != set(cameras):
        raise ValueError("Mark the same clap/flash in every uploaded camera")
    marks = {}
    for key, mark in body.sync_marks.items():
        if not math.isfinite(mark) or mark < 0:
            raise ValueError("Sync markers must be finite non-negative source times")
        if mark + body.start_seconds + body.duration_seconds > cameras[key]["duration_seconds"] + .001:
            raise ValueError(f"Selected synchronized range extends beyond {cameras[key]['label']}")
        marks[key] = mark
    return dict(start_seconds=body.start_seconds, duration_seconds=body.duration_seconds,
                sync_marks=marks, calibration=validate_calibration(body.calibration, cameras))


async def probe_video(path):
    # Decode through the bounded local-only demuxer, without buffering frames.
    proc = await asyncio.create_subprocess_exec(imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-hide_banner",
        "-protocol_whitelist", "file,pipe", "-format_whitelist", "mov,matroska,webm,avi",
        "-i", str(path), "-map", "0:v:0", "-frames:v", "1", "-an", "-f", "null", "-",
        stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.PIPE)
    try:
        _, stderr = await asyncio.wait_for(proc.communicate(), 30)
    except BaseException:
        if proc.returncode is None: proc.kill()
        await proc.wait()
        raise
    report = stderr.decode(errors="replace")
    duration = re.search(r"Duration: (\d+):(\d+):(\d+\.\d+)", report)
    streams = re.findall(r"Stream[^\n]*Video:[^\n]*", report)
    # The output stream reflects autorotation (portrait phone recordings).
    video = streams[-1] if streams else ""
    size = re.search(r"\b(\d{2,5})x(\d{2,5})\b", video)
    fps = re.search(r"([\d.]+) fps", video)
    decoded = any(int(n) > 0 for n in re.findall(r"frame=\s*(\d+)", report))
    if proc.returncode or not size or not decoded:
        raise ValueError("Choose a decodable video with a finite duration. Finalize/remux incomplete recordings first.")
    if duration:
        seconds = int(duration[1])*3600 + int(duration[2])*60 + float(duration[3])
    else:
        # MediaRecorder WebM commonly lacks a duration header. Measure decoded
        # timestamps once, bounded to ten minutes / 60 seconds of CPU work.
        scan = await asyncio.create_subprocess_exec(imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-v", "error",
            "-threads", "2", "-protocol_whitelist", "file,pipe", "-format_whitelist", "mov,matroska,webm,avi",
            "-i", str(path), "-t", "601", "-map", "0:v:0", "-an", "-vf", "scale=2:2",
            "-progress", "pipe:1", "-f", "null", "-", stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        try: progress, _ = await asyncio.wait_for(scan.communicate(), 60)
        except BaseException:
            if scan.returncode is None: scan.kill()
            await scan.wait()
            raise
        times = re.findall(rb"out_time_us=(\d+)", progress)
        if scan.returncode or not times: raise ValueError("Could not measure the recorded video duration")
        seconds = int(times[-1]) / 1_000_000
    if not .5 <= seconds <= 600:
        raise ValueError("Camera source files must contain 0.5–600 seconds")
    return dict(duration_seconds=seconds, width=int(size[1]), height=int(size[2]),
                fps=float(fps[1]) if fps else None)


async def read_take(conn, take_id):
    checked_id(take_id)
    row = await (await conn.execute("SELECT * FROM multi_takes WHERE id=?", (take_id,))).fetchone()
    if not row: raise HTTPException(404, "Take not found")
    cameras = await (await conn.execute("SELECT id,state,metadata FROM multi_cameras WHERE take_id=? ORDER BY rowid", (take_id,))).fetchall()
    result = dict(row)
    result["settings"] = json.loads(result["settings"])
    result["cameras"] = [dict(id=c["id"], state=c["state"], **json.loads(c["metadata"])) for c in cameras]
    result["joint_reconstruction_available"] = bool(result['settings'].get('calibration_audit', {}).get('passed'))
    return result


@router.post("/takes")
async def create_take(body: NewTake):
    conn = await connect()
    try:
        take_id = uuid.uuid4().hex[:12]
        await conn.execute("INSERT INTO multi_takes(id,name,created_at) VALUES(?,?,?)",
            (take_id, body.name, datetime.now(timezone.utc).isoformat()))
        await conn.commit()
        return await read_take(conn, take_id)
    finally: await conn.close()


@router.get("/takes")
async def list_takes():
    conn = await connect()
    try:
        rows = await (await conn.execute("SELECT id FROM multi_takes ORDER BY created_at DESC LIMIT 100")).fetchall()
        return [await read_take(conn, r["id"]) for r in rows]
    finally: await conn.close()


@router.get("/takes/{take_id}")
async def get_take(take_id: str):
    conn = await connect()
    try: return await read_take(conn, take_id)
    finally: await conn.close()


@router.post("/takes/{take_id}/upload")
async def upload_camera(take_id: str, request: Request, filename: str, label: str = "Camera", upload_id: str | None = None):
    checked_id(take_id)
    suffix = Path(filename).suffix.lower()
    if suffix not in {".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v"} or not 1 <= len(label.strip()) <= 80:
        raise HTTPException(422, "Choose a video and a camera label of 1–80 characters")
    conn = await connect()
    camera_id = checked_id(upload_id) if upload_id else uuid.uuid4().hex[:12]
    partial = None
    published = False
    reserved = False
    try:
        await conn.execute("BEGIN IMMEDIATE")
        take = await read_take(conn, take_id)
        existing=await (await conn.execute('SELECT take_id,state,metadata FROM multi_cameras WHERE id=?',(camera_id,))).fetchone()
        if existing:
            if existing['take_id']==take_id and existing['state']=='ready':
                metadata=json.loads(existing['metadata'])
                expected_name=filename.replace('\\','/').split('/')[-1][:200]
                supplied_size=request.headers.get('content-length')
                if metadata['filename']!=expected_name or (supplied_size and supplied_size!=str(metadata['bytes'])):
                    raise HTTPException(409,'Upload token already belongs to a different file')
                return take
            raise HTTPException(409,'This camera upload is already in progress. Reload before retrying.')
        if len(take["cameras"]) >= 4: raise HTTPException(409, "This milestone supports up to four camera angles per take")
        await conn.execute("INSERT INTO multi_cameras(id,take_id,state) VALUES(?,?,'uploading')", (camera_id, take_id))
        await conn.commit(); reserved = True
        directory = ROOT / take_id
        directory.mkdir(parents=True, exist_ok=True)
        pending=await (await conn.execute("SELECT count(*) FROM multi_cameras WHERE state='uploading'")).fetchone()
        if shutil.disk_usage(directory).free < max(1,pending[0])*MAX_UPLOAD_BYTES + 2*1024**3:
            raise HTTPException(507, "Multi-angle storage needs 3 GB free before each upload")
        partial = directory / f"{camera_id}.partial"
        size = 0; checked_bytes=0; digest = hashlib.sha256()
        with partial.open("xb") as output:
            async for chunk in request.stream():
                size += len(chunk)
                if size > MAX_UPLOAD_BYTES: raise HTTPException(413, "Camera video exceeds 1 GB")
                if size-checked_bytes>=16*1024**2:
                    if shutil.disk_usage(directory).free < 2*1024**3+len(chunk):
                        raise HTTPException(507,'Upload stopped to preserve the 2 GB disk reserve')
                    checked_bytes=size
                output.write(chunk); digest.update(chunk)
            output.flush(); os.fsync(output.fileno())
        if not size: raise HTTPException(422, "Camera video is empty")
        try: metadata = await probe_video(partial)
        except (ValueError, asyncio.TimeoutError) as exc: raise HTTPException(422, str(exc) or "Video validation timed out") from exc
        final = directory / f"{camera_id}{suffix}"
        partial.replace(final); published = True
        metadata.update(filename=filename.replace('\\', '/').split('/')[-1][:200], suffix=suffix,
                        label=label.strip(), bytes=size, sha256=digest.hexdigest())
        await conn.execute("UPDATE multi_cameras SET state='ready',metadata=? WHERE id=?", (json.dumps(metadata), camera_id))
        # Any new view invalidates previously confirmed alignment/calibration.
        await conn.execute("UPDATE multi_takes SET revision=revision+1,settings='{}' WHERE id=?", (take_id,))
        await conn.commit()
        return await read_take(conn, take_id)
    except BaseException:
        await conn.rollback()
        if reserved and not published:
            await conn.execute("DELETE FROM multi_cameras WHERE id=? AND state='uploading'", (camera_id,))
            await conn.commit()
        raise
    finally:
        if partial and partial.exists(): partial.unlink()
        await conn.close()


@router.api_route("/takes/{take_id}/cameras/{camera_id}/video", methods=["GET", "HEAD"])
async def camera_video(take_id: str, camera_id: str, request: Request):
    checked_id(camera_id)
    take = await get_take(take_id)
    camera = next((c for c in take["cameras"] if c["id"] == camera_id and c["state"] == "ready"), None)
    if not camera: raise HTTPException(404, "Camera video is not ready")
    path=ROOT / take_id / f"{camera_id}{camera['suffix']}"
    if not path.is_file(): raise HTTPException(404, "Camera file is unavailable")
    size=path.stat().st_size;start,end=0,size-1;status=200
    headers={"Accept-Ranges":"bytes", "ETag":f'"{camera["sha256"]}"', "Cache-Control":"no-cache"}
    requested=request.headers.get('range')
    if request.headers.get('if-range') not in (None,headers['ETag']): requested=None
    if requested:
        match=re.fullmatch(r'bytes=(\d*)-(\d*)',requested)
        if not match or not any(match.groups()):
            return Response(status_code=416,headers={**headers,'Content-Range':f'bytes */{size}'})
        a,b=match.groups()
        if a: start=int(a);end=min(int(b),size-1) if b else size-1
        elif int(b)>0: start=max(0,size-int(b))
        else: start=size
        if start>=size or end<start:
            return Response(status_code=416,headers={**headers,'Content-Range':f'bytes */{size}'})
        status=206;headers['Content-Range']=f'bytes {start}-{end}/{size}'
    headers['Content-Length']=str(end-start+1)
    media=mimetypes.guess_type(str(path))[0] or 'application/octet-stream'
    if request.method=='HEAD': return Response(status_code=status,headers=headers,media_type=media)
    def chunks():
        with path.open('rb') as source:
            source.seek(start);remaining=end-start+1
            while remaining:
                block=source.read(min(1024*1024,remaining))
                if not block: break
                remaining-=len(block);yield block
    return StreamingResponse(chunks(),status_code=status,headers=headers,media_type=media)


@router.put("/takes/{take_id}/alignment")
async def save_alignment(take_id: str, body: Alignment):
    conn = await connect()
    try:
        await conn.execute("BEGIN IMMEDIATE")
        take = await read_take(conn, take_id)
        if take["revision"] != body.revision or any(c["state"] != "ready" for c in take["cameras"]):
            raise HTTPException(409, "This take changed or is uploading. Reload before saving alignment")
        try: settings = validate_alignment(body, {c['id']: c for c in take['cameras']})
        except (ValueError, TypeError, KeyError) as exc: raise HTTPException(422, str(exc)) from exc
        # Imported JSON cannot manufacture server-measured calibration evidence.
        if settings['calibration'] == take['settings'].get('calibration') and take['settings'].get('calibration_audit'):
            settings['calibration_audit'] = take['settings']['calibration_audit']
        await conn.execute("UPDATE multi_takes SET settings=?,revision=revision+1 WHERE id=?", (json.dumps(settings), take_id))
        await conn.commit()
        return await read_take(conn, take_id)
    finally: await conn.close()


@router.get("/takes/{take_id}/manifest")
async def export_manifest(take_id: str):
    take = await get_take(take_id)
    settings = take["settings"]
    if not settings.get("sync_marks") or any(c["state"] != "ready" for c in take["cameras"]):
        raise HTTPException(409, "Save and review alignment first")
    return dict(format="volumetric4d.multicamera-input.v1", take=take,
        time_convention="source_seconds = shared_seconds + sync_mark_seconds",
        readiness="measured_calibration" if take['joint_reconstruction_available'] else "calibration_imported_unverified" if settings.get("calibration") else "needs_camera_calibration",
        joint_reconstruction_available=take['joint_reconstruction_available'],
        note="Alignment is operator supplied, not hardware sync. Only server-measured calibration unlocks the separate perspective Fidelity trainer.")


class Calibrate(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)
    revision: int = Field(ge=0)
    square_mm: float = Field(default=40, ge=5, le=200)


class ApplyCalibration(BaseModel):
    model_config = ConfigDict(extra='forbid')
    revision: int = Field(ge=0)
    source_take: str
    camera_map: dict[str, str]
    setup_unchanged: bool


class Subject(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)
    x: float = Field(ge=0, le=1)
    y: float = Field(ge=0, le=1)


class Reconstruct(BaseModel):
    model_config = ConfigDict(extra='forbid')
    revision: int = Field(ge=0)
    subjects: dict[str, Subject]
    setup_and_sync_confirmed: bool
    point_budget: int = Field(default=400000)


def ready_snapshot(take):
    if not 2 <= len(take['cameras']) <= 4 or any(c['state']!='ready' for c in take['cameras']):
        raise HTTPException(409,'Save 2–4 camera recordings before continuing')
    if not take['settings'].get('sync_marks'):
        raise HTTPException(409,'Save the shared alignment first')
    snapshot=json.loads(json.dumps(take))
    for camera in snapshot['cameras']:
        camera['path']=str(ROOT/take['id']/f"{camera['id']}{camera['suffix']}")
        if not Path(camera['path']).is_file():raise HTTPException(409,'A camera source is unavailable')
    return snapshot


@router.get('/calibration/board.png')
async def calibration_board():
    import cv2
    from app.camera_calibration import board
    picture=board().generateImage((1400,1000),marginSize=0,borderBits=1)
    picture=cv2.copyMakeBorder(picture,80,80,80,80,cv2.BORDER_CONSTANT,value=255)
    return Response(cv2.imencode('.png',picture)[1].tobytes(),media_type='image/png',
        headers={'Content-Disposition':'attachment; filename="V4D-Charuco-7x5-measure-square.png"'})


@router.post('/takes/{take_id}/calibrate')
async def calibrate_take(take_id: str, body: Calibrate):
    take=await get_take(take_id)
    if take['revision']!=body.revision:raise HTTPException(409,'Take changed; reload before calibration')
    snapshot=ready_snapshot(take)
    if CALIBRATION_LOCK.locked():raise HTTPException(409,'Another calibration is running; wait for it to finish')
    async with CALIBRATION_LOCK:
        folder=ROOT/take_id/'calibration'/uuid.uuid4().hex[:12];folder.mkdir(parents=True)
        source=folder/'input.json';output=folder/'result.json'
        source.write_text(json.dumps(snapshot),encoding='utf-8')
        proc=await asyncio.create_subprocess_exec(sys.executable,'-m','app.camera_calibration',str(source),str(output),str(body.square_mm/1000),
            cwd=str(Path(__file__).resolve().parents[1]),stdout=asyncio.subprocess.PIPE,stderr=asyncio.subprocess.PIPE,
            creationflags=0x08000000 if os.name=='nt' else 0)
        try: stdout,stderr=await asyncio.wait_for(proc.communicate(),240)
        except BaseException:
            if proc.returncode is None:
                if os.name=='nt':
                    killer=await asyncio.create_subprocess_exec('taskkill','/PID',str(proc.pid),'/T','/F',stdout=asyncio.subprocess.DEVNULL,stderr=asyncio.subprocess.DEVNULL,creationflags=0x08000000)
                    await killer.wait()
                else:proc.kill()
                await proc.wait()
            raise HTTPException(422,'Calibration timed out; use a clear 10–20 second board recording')
        (folder/'worker.log').write_bytes(stdout+stderr)
        if proc.returncode:
            detail=stderr.decode(errors='replace').strip().splitlines()
            raise HTTPException(422,(detail[-1] if detail else 'Calibration failed')[:700])
        result=json.loads(output.read_text())
        conn=await connect()
        try:
            await conn.execute('BEGIN IMMEDIATE');latest=await read_take(conn,take_id)
            if latest['revision']!=body.revision:raise HTTPException(409,'Take changed during calibration; result retained, please rerun')
            settings=latest['settings'];settings['calibration']=validate_calibration(result['calibration'],{c['id']:c for c in latest['cameras']})
            settings['calibration_audit']={**result['audit'],'source_take':take_id,'source_revision':body.revision}
            await conn.execute('UPDATE multi_takes SET settings=?,revision=revision+1 WHERE id=?',(json.dumps(settings),take_id));await conn.commit()
            return await read_take(conn,take_id)
        finally:await conn.close()


@router.post('/takes/{take_id}/apply-calibration')
async def apply_calibration(take_id: str, body: ApplyCalibration):
    if not body.setup_unchanged:raise HTTPException(422,'Confirm that cameras, lenses, zoom, stabilization and resolution have not changed')
    conn=await connect()
    try:
        await conn.execute('BEGIN IMMEDIATE');take=await read_take(conn,take_id);source=await read_take(conn,body.source_take)
        if take['revision']!=body.revision:raise HTTPException(409,'Take changed; reload')
        ready_snapshot(take)
        if not source['settings'].get('calibration_audit',{}).get('passed'):raise HTTPException(422,'Choose a successfully measured board calibration')
        source_cameras=source['settings']['calibration']['cameras']
        if set(body.camera_map)!={c['id'] for c in take['cameras']} or len(set(body.camera_map.values()))!=len(body.camera_map) or not set(body.camera_map.values())<=set(source_cameras):
            raise HTTPException(422,'Map each performance camera to a different calibrated camera')
        value=dict(convention='opencv_world_to_camera_metres',cameras={key:source_cameras[value] for key,value in body.camera_map.items()})
        try:value=validate_calibration(value,{c['id']:c for c in take['cameras']})
        except ValueError as exc:raise HTTPException(422,str(exc)) from exc
        settings=take['settings'];settings['calibration']=value
        settings['calibration_audit']={**source['settings']['calibration_audit'],'applied_from_take':source['id'],'camera_map':body.camera_map,'operator_confirmed_unchanged':True}
        await conn.execute('UPDATE multi_takes SET settings=?,revision=revision+1 WHERE id=?',(json.dumps(settings),take_id));await conn.commit()
        return await read_take(conn,take_id)
    finally:await conn.close()


@router.post('/takes/{take_id}/reconstruct')
async def reconstruct_take(take_id: str, body: Reconstruct):
    from app.paths import allocate_fidelity_workspace
    from app.camera_calibration import fingerprint
    if body.point_budget not in (400000,800000,1200000):raise HTTPException(422,'Choose 400K, 800K or 1.2M maximum splats')
    if not body.setup_and_sync_confirmed:raise HTTPException(422,'Review synchronized movement and confirm the rig is unchanged')
    conn=await connect()
    try:
        await conn.execute('BEGIN IMMEDIATE');take=await read_take(conn,take_id)
        if take['revision']!=body.revision:raise HTTPException(409,'Take changed; reload')
        snapshot=ready_snapshot(take)
        if not take['joint_reconstruction_available']:raise HTTPException(422,'Measured camera calibration is required; imported matrices alone cannot start Fidelity')
        if set(body.subjects)!={c['id'] for c in take['cameras']}:raise HTTPException(422,'Select the same performer in every camera')
        snapshot.update(subjects={key:value.model_dump() for key,value in body.subjects.items()},point_budget=body.point_budget,format='volumetric4d.multicamera-job.v1')
        identity=fingerprint(snapshot)
        existing=await (await conn.execute("SELECT * FROM sessions WHERE deleted_at IS NULL AND source='multicam'")).fetchall()
        for row in existing:
            if json.loads(row['meta_json']).get('multicam_identity')==identity:
                return dict(session_id=row['id'],status=row['status'],reused=True)
        work_id=uuid.uuid4().hex[:12];work=allocate_fidelity_workspace(work_id)
        (work/'multicam-input.json').write_text(json.dumps(snapshot,allow_nan=False),encoding='utf-8')
        meta=dict(reconstruction_mode='native4d_multicam_fidelity',multicam_identity=identity,multicam_take=take_id,
            duration_seconds=take['settings']['duration_seconds'],start_seconds=0,camera_count=len(take['cameras']))
        # One atomic row publication: the existing queue owns locking, cancel/retry.
        await conn.execute("INSERT INTO sessions(id,name,created_at,source,status,video_path,meta_json) VALUES(?,?,?,'multicam','queued',?,?)",
            (work_id,take['name']+' · Multi-camera Fidelity',datetime.now(timezone.utc).isoformat(),snapshot['cameras'][0]['path'],json.dumps(meta)))
        await conn.commit()
        return dict(session_id=work_id,status='queued',reused=False)
    finally:await conn.close()
