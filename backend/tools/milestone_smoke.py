"""Explicit local end-to-end smoke run. Creates a NEW session, never overwrites.

Example: .venv/Scripts/python tools/milestone_smoke.py --source sessions/<id>/raw.mp4
"""
import argparse
import json
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--source",required=True,type=Path)
    parser.add_argument("--base-url",default="http://127.0.0.1:8000")
    parser.add_argument("--duration",default=2,type=float)
    parser.add_argument("--mode",default="native4d",choices=["native4d","native4d_ultra","native4d_adaptive","fast"])
    args=parser.parse_args()
    source=args.source.resolve()
    if source.stat().st_size>64*1024**2:
        raise SystemExit("Smoke tool uses small fixtures only (64 MB maximum). Use Studio for larger files.")
    def request(path,data=None,content_type="application/json"):
        req=urllib.request.Request(args.base_url+path,data=data,headers={"Content-Type":content_type})
        with urllib.request.urlopen(req,timeout=60) as response:
            return json.load(response)
    session=request("/sessions",json.dumps({"name":"Milestone 1 native verification","source":"upload"}).encode())
    id_=session["id"]; print("SESSION "+id_,flush=True)
    boundary="studio-smoke-"+uuid.uuid4().hex
    fields={"reconstruction_mode":args.mode,"start_seconds":"0","duration_seconds":str(args.duration)}
    body=b""
    for name,value in fields.items():
        body+=f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode()
    body+=f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="fixture{source.suffix}"\r\nContent-Type: application/octet-stream\r\n\r\n'.encode()
    body+=source.read_bytes()+f'\r\n--{boundary}--\r\n'.encode()
    try: request(f"/sessions/{id_}/upload",body,"multipart/form-data; boundary="+boundary)
    except urllib.error.HTTPError as error:
        raise SystemExit(error.read().decode())
    previous=None
    for _ in range(900):
        session=request(f"/sessions/{id_}")
        summary=(session["status"],session["current_stage"],round(session["progress_pct"],3),session.get("progress_message"))
        if summary != previous: print(summary,flush=True);previous=summary
        if session["status"] in {"error","cancelled","interrupted"}:
            raise SystemExit(session["error_message"] or session["status"])
        if session["status"]=="complete":
            manifest=request(f"/sessions/{id_}/export/manifest.json")
            print("COMPLETE "+json.dumps(manifest),flush=True)
            return
        time.sleep(2)
    raise SystemExit("Smoke observation timed out; job remains available in Studio.")


if __name__=="__main__": main()
