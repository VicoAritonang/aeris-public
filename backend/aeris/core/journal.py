"""Run journal: append-only audit trail (docs/06 §10)."""

from __future__ import annotations

import json
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from aeris.db.models import JournalRow
from aeris.db.session import session_scope

Actor = Literal["planner", "critic", "user", "executor", "system"]
Kind = Literal["tool_call", "tool_result", "decision", "review", "note", "phase_change", "error", "approval",
               "message", "llm"]


class LLMCallMeta(BaseModel):
    model: str
    provider: str
    role: str
    prompt_version: str | None = None
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    cache_hit: bool = False


class JournalEntry(BaseModel):
    seq: int
    ts: datetime
    phase: str
    actor: Actor
    kind: Kind
    tool: str | None = None
    call_id: str | None = None
    input: dict | None = None
    output_summary: str | None = None
    output_ref: str | None = None
    output: dict | None = None
    rationale: str | None = None
    ok: bool | None = None
    error: dict | None = None
    text: str | None = None
    llm: LLMCallMeta | None = None


_locks: dict[str, threading.Lock] = {}


class Journal:
    def __init__(self, run_dir: Path, run_id: str, db_path: Path):
        self.path = run_dir / "journal.jsonl"
        self.run_id = run_id
        self.db_path = db_path
        self._lock = _locks.setdefault(str(self.path), threading.Lock())

    def append(self, state, **kw) -> JournalEntry:  # state: RunState
        with self._lock:
            state.journal_seq += 1
            e = JournalEntry(seq=state.journal_seq, ts=datetime.now(UTC), phase=str(state.phase), **kw)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(e.model_dump_json() + "\n")
        try:
            with session_scope(self.db_path) as s:
                s.add(JournalRow(run_id=self.run_id, seq=e.seq, phase=e.phase, actor=e.actor, kind=e.kind, tool=e.tool))
        except Exception:
            pass
        return e

    def entries(self, after_seq: int = 0) -> list[JournalEntry]:
        if not self.path.exists():
            return []
        out = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            e = JournalEntry.model_validate(json.loads(line))
            if e.seq > after_seq:
                out.append(e)
        return out
