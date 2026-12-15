"""Production defaults, with isolated data roots for integration tests."""
import os
import json
import re
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parent.parent
SESSIONS_ROOT = Path(os.environ.get("V4D_SESSIONS_ROOT", BACKEND_ROOT / "sessions")).resolve()
DB_PATH = Path(os.environ.get("V4D_DB_PATH", BACKEND_ROOT / "studio.db")).resolve()

# Derivatives only: existing captures and the shared GPU lock never move.
FIDELITY_WORK_ROOT = Path(os.environ.get("V4D_FIDELITY_WORK_ROOT", "D:/Volumetric4D/jobs" if os.name == "nt" else str(SESSIONS_ROOT / "fidelity-jobs"))).resolve()


def session_dir(session_id, root=None):
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", session_id):
        raise ValueError("Invalid session id")
    local = (Path(root) if root is not None else SESSIONS_ROOT) / session_id
    pointer = local / "workspace.json"
    if not pointer.is_file():
        return local
    record = json.loads(pointer.read_text(encoding="utf-8"))
    expected = FIDELITY_WORK_ROOT / session_id
    if record.get("version") != 1 or Path(record.get("path", "")).resolve() != expected:
        raise ValueError("Untrusted or incompatible session workspace")
    return expected


def allocate_fidelity_workspace(session_id, root=None):
    if not re.fullmatch(r"[0-9a-f]{12}", session_id):
        raise ValueError("Invalid derivative session id")
    local = (Path(root) if root is not None else SESSIONS_ROOT) / session_id
    if local.exists():
        raise FileExistsError("Derivative session already exists")
    work = FIDELITY_WORK_ROOT / session_id
    work.mkdir(parents=True, exist_ok=False)
    local.mkdir(parents=True)
    temporary = local / "workspace.tmp"
    temporary.write_text(json.dumps({"version": 1, "path": str(work)}), encoding="utf-8")
    temporary.replace(local / "workspace.json")
    return work
