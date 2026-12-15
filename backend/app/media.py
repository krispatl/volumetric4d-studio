"""Bounded local video validation. No shell, network inputs, or frame buffers."""
import asyncio
import math
from pathlib import Path

import imageio_ffmpeg

MAX_UPLOAD_BYTES = 1024 * 1024 * 1024
MAX_CLIP_SECONDS = 20.0


def parse_subject(value: str | None):
    """Normalized point on the first frame of the selected range, never a path."""
    import json
    if value is None:
        return None
    try:
        if len(value) > 128:
            raise ValueError()
        point = json.loads(value)
        if not isinstance(point, dict) or set(point) != {"x", "y"}:
            raise ValueError()
        if any(type(point[k]) not in (int, float) or not math.isfinite(point[k]) or not 0 <= point[k] <= 1 for k in ("x", "y")):
            raise ValueError()
        return {k: float(point[k]) for k in ("x", "y")}
    except (ValueError, TypeError, KeyError) as exc:
        raise ValueError("Choose a person on the first frame of the selected range (normalized x/y in [0, 1]).") from exc


def validate_range(start: float, duration: float):
    if not math.isfinite(start) or start < 0 or not math.isfinite(duration) or not .5 <= duration <= MAX_CLIP_SECONDS:
        raise ValueError("Select 0.5–20 seconds of video, with a non-negative start time.")


async def validate_video(path: Path, start: float):
    # Decode one frame at the selected start. Whitelisting local protocols also
    # stops an uploaded playlist from fetching remote resources via FFmpeg.
    proc = await asyncio.create_subprocess_exec(
        imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-hide_banner", "-loglevel", "info",
        "-protocol_whitelist", "file,pipe", "-ss", str(start), "-i", str(path),
        "-map", "0:v:0", "-frames:v", "1", "-an", "-f", "null", "-",
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
    )
    try:
        _, stderr = await asyncio.wait_for(proc.communicate(), 30)
    except BaseException:
        if proc.returncode is None:
            proc.kill()
        await proc.wait()
        raise
    report = stderr.decode(errors="replace")
    import re
    if proc.returncode or not any(int(n) > 0 for n in re.findall(r"frame=\s*(\d+)", report)):
        raise ValueError("No decodable video at the selected start. Choose a supported video and check its trim range.")
