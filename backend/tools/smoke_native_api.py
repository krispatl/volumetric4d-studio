"""Local end-to-end smoke test; creates a labelled library session and keeps its export."""
import argparse
import json
import subprocess
import time
import urllib.request
from pathlib import Path

import imageio_ffmpeg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--clip", type=Path, required=True)
    parser.add_argument("--base", default="http://127.0.0.1:8000")
    parser.add_argument("--name", default="Native 4DGS • RTX 5060 validation")
    parser.add_argument("--mode", choices=["native4d", "native4d_ultra", "native4d_adaptive"], default="native4d")
    args = parser.parse_args()
    args.clip.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-i", str(args.video),
        "-t", "2", "-an", "-c:v", "libx264", "-crf", "18", str(args.clip)],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    def request(path, data=None, headers=None):
        return urllib.request.urlopen(urllib.request.Request(args.base+path,
            data=data, headers=headers or {}), timeout=60)
    body = json.dumps({"name": args.name, "source": "upload"}).encode()
    session = json.load(request("/sessions", body, {"Content-Type": "application/json"}))
    sid = session["id"]
    print(f"SESSION_ID={sid}", flush=True)
    boundary = "Native4DLocalSmoke20260905"
    multipart = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"reconstruction_mode\"\r\n\r\n{args.mode}\r\n"
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"validation.mp4\"\r\n"
        "Content-Type: video/mp4\r\n\r\n").encode() + args.clip.read_bytes() + f"\r\n--{boundary}--\r\n".encode()
    print(request(f"/sessions/{sid}/upload", multipart,
        {"Content-Type": f"multipart/form-data; boundary={boundary}"}).read().decode(), flush=True)
    deadline = time.monotonic()+900
    previous = None
    while time.monotonic() < deadline:
        result = json.load(request(f"/sessions/{sid}"))
        state = (result["status"], result["current_stage"], result["progress_pct"])
        if state != previous:
            print(state, flush=True); previous = state
        if result["status"] == "error":
            raise RuntimeError(result["error_message"])
        if result["status"] == "complete":
            manifest = json.load(request(f"/sessions/{sid}/export/manifest.json"))
            binary = request(f"/sessions/{sid}/export/scene.4dgs").read()
            assert manifest["format"] == "volumetric4d.spacetime.v1"
            assert len(binary) == manifest["byte_length"]
            assert binary[:8] == b"V4DGS001"
            report = json.load(request(f"/sessions/{sid}/export/training_report.json"))
            print(json.dumps({"session": sid, "manifest": manifest,
                "validation": report["final_validation"]}, indent=2), flush=True)
            return
        time.sleep(1)
    raise TimeoutError(f"Native 4DGS session {sid} did not complete within 15 minutes")


if __name__ == "__main__":
    main()
