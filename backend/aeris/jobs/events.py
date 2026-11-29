"""EventBus: persisted, sequenced events per channel (run id / job id) with async fan-out (docs/11 §9)."""

from __future__ import annotations

import asyncio
import threading
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlmodel import select

from aeris.db.models import Event
from aeris.db.session import session_scope


class EventBus:
    def __init__(self, db_path: Path):
        self.db_path = db_path
        self._lock = threading.Lock()
        self._seq: dict[str, int] = {}
        self._subs: dict[str, list[tuple[asyncio.AbstractEventLoop, asyncio.Queue]]] = defaultdict(list)

    def _next_seq(self, channel: str) -> int:
        with self._lock:
            if channel not in self._seq:
                with session_scope(self.db_path) as s:
                    last = s.exec(select(Event).where(Event.channel == channel).order_by(Event.seq.desc())).first()  # type: ignore[union-attr,attr-defined]
                    self._seq[channel] = last.seq if last else 0
            self._seq[channel] += 1
            return self._seq[channel]

    def emit(self, channel: str, type_: str, payload: dict[str, Any] | None = None, persist: bool = True) -> dict:
        seq = self._next_seq(channel) if persist else 0
        ev = {"type": type_, "seq": seq, "ts": datetime.now(UTC).isoformat(), **(payload or {})}
        if persist:
            with session_scope(self.db_path) as s:
                s.add(Event(channel=channel, seq=seq, type=type_, payload_json=_jsonable(ev)))
        for loop, q in list(self._subs.get(channel, [])):
            try:
                loop.call_soon_threadsafe(q.put_nowait, ev)
            except RuntimeError:
                pass
        return ev

    def history(self, channel: str, after_seq: int = 0, limit: int = 5000) -> list[dict]:
        with session_scope(self.db_path) as s:
            rows = s.exec(select(Event).where(Event.channel == channel, Event.seq > after_seq)
                          .order_by(Event.seq).limit(limit)).all()  # type: ignore[arg-type]
            return [r.payload_json or {} for r in rows]

    def subscribe(self, channel: str) -> asyncio.Queue:
        loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue()
        self._subs[channel].append((loop, q))
        return q

    def unsubscribe(self, channel: str, q: asyncio.Queue) -> None:
        self._subs[channel] = [(lp, qq) for lp, qq in self._subs[channel] if qq is not q]


def _jsonable(obj: Any) -> Any:
    import json

    return json.loads(json.dumps(obj, default=str))
