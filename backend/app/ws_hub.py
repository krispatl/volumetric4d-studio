"""In-process pub/sub for per-session pipeline progress.

One FastAPI process, one dict of session_id -> connected WebSockets. Good
enough for a single-machine studio app; if this ever needs multiple worker
processes, swap this for Redis pub/sub without touching call sites.
"""
from __future__ import annotations

import asyncio
import json
from collections import defaultdict

from fastapi import WebSocket


class WSHub:
    def __init__(self) -> None:
        self._conns: dict[str, set[WebSocket]] = defaultdict(set)
        self._lock = asyncio.Lock()

    async def connect(self, session_id: str, ws: WebSocket) -> None:
        await ws.accept()
        async with self._lock:
            self._conns[session_id].add(ws)

    async def disconnect(self, session_id: str, ws: WebSocket) -> None:
        async with self._lock:
            self._conns[session_id].discard(ws)

    async def broadcast(self, session_id: str, event: dict) -> None:
        conns = list(self._conns.get(session_id, ()))
        if not conns:
            return
        payload = json.dumps(event)
        # Fire all sends concurrently instead of awaiting them one at a time
        # -- a single slow/stalled connection used to be able to delay
        # delivery to every other viewer of the same session.
        results = await asyncio.gather(
            *(ws.send_text(payload) for ws in conns), return_exceptions=True
        )
        dead = [ws for ws, result in zip(conns, results) if isinstance(result, Exception)]
        if dead:
            async with self._lock:
                for ws in dead:
                    self._conns[session_id].discard(ws)


hub = WSHub()
