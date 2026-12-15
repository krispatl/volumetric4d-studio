"""Tiny async SQLite layer for session/job bookkeeping.

No ORM — the schema is small enough that raw SQL stays readable, and it
keeps the dependency footprint light next to the (already heavy) ML stack
this backend will grow into.
"""
from __future__ import annotations

import json
from typing import Any, Optional

import aiosqlite

from app.paths import DB_PATH

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    created_at TEXT NOT NULL,
    source TEXT NOT NULL DEFAULT 'webcam',      -- webcam | upload | phone (future)
    status TEXT NOT NULL DEFAULT 'created',     -- created | processing | complete | error
    current_stage TEXT,
    progress_pct REAL NOT NULL DEFAULT 0,
    video_path TEXT,
    export_path TEXT,
    error_message TEXT,
    meta_json TEXT NOT NULL DEFAULT '{}'
);
"""


async def get_db() -> aiosqlite.Connection:
    db = await aiosqlite.connect(DB_PATH)
    db.row_factory = aiosqlite.Row
    return db


async def init_db() -> None:
    async with aiosqlite.connect(DB_PATH) as db:
        await db.executescript(SCHEMA)
        columns = {r[1] for r in await (await db.execute("PRAGMA table_info(sessions)")).fetchall()}
        for name in ("progress_message", "deleted_at"):
            if name not in columns:
                await db.execute(f"ALTER TABLE sessions ADD COLUMN {name} TEXT")
        await db.execute("PRAGMA journal_mode=WAL")
        await db.commit()


async def create_session(db: aiosqlite.Connection, id_: str, name: str, created_at: str, source: str) -> None:
    await db.execute(
        "INSERT INTO sessions (id, name, created_at, source) VALUES (?, ?, ?, ?)",
        (id_, name, created_at, source),
    )
    await db.commit()


async def list_sessions(db: aiosqlite.Connection, trash: bool = False) -> list[dict[str, Any]]:
    where = "IS NOT NULL" if trash else "IS NULL"
    cur = await db.execute(f"SELECT * FROM sessions WHERE deleted_at {where} ORDER BY created_at DESC")
    rows = await cur.fetchall()
    return [dict(r) for r in rows]


async def get_session(db: aiosqlite.Connection, id_: str) -> Optional[dict[str, Any]]:
    cur = await db.execute("SELECT * FROM sessions WHERE id = ?", (id_,))
    row = await cur.fetchone()
    return dict(row) if row else None


async def update_session(db: aiosqlite.Connection, id_: str, **fields: Any) -> None:
    if not fields:
        return
    if "meta" in fields:
        fields["meta_json"] = json.dumps(fields.pop("meta"))
    cols = ", ".join(f"{k} = ?" for k in fields)
    await db.execute(f"UPDATE sessions SET {cols} WHERE id = ?", (*fields.values(), id_))
    await db.commit()


async def delete_session(db: aiosqlite.Connection, id_: str) -> bool:
    # Recoverable library removal: never delete original videos or trained data.
    cur = await db.execute("UPDATE sessions SET deleted_at = datetime('now') WHERE id = ? "
                           "AND status NOT IN ('uploading','queued','processing')", (id_,))
    await db.commit()
    return cur.rowcount == 1
