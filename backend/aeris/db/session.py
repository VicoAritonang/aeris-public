"""SQLite engine (WAL) and session helpers."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from threading import Lock

from sqlalchemy import event
from sqlalchemy.engine import Engine
from sqlmodel import Session, SQLModel, create_engine

from aeris.db import models  # noqa: F401  (register tables)

_engines: dict[str, Engine] = {}
_lock = Lock()


def get_engine(db_path: Path) -> Engine:
    key = str(db_path)
    with _lock:
        if key not in _engines:
            db_path.parent.mkdir(parents=True, exist_ok=True)
            eng = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False, "timeout": 30})

            @event.listens_for(eng, "connect")
            def _pragma(dbapi_conn, _rec):  # type: ignore[no-untyped-def]
                cur = dbapi_conn.cursor()
                cur.execute("PRAGMA journal_mode=WAL")
                cur.execute("PRAGMA synchronous=NORMAL")
                cur.execute("PRAGMA busy_timeout=30000")
                cur.close()

            SQLModel.metadata.create_all(eng)
            _engines[key] = eng
        return _engines[key]


@contextmanager
def session_scope(db_path: Path) -> Iterator[Session]:
    with Session(get_engine(db_path), expire_on_commit=False) as s:
        try:
            yield s
            s.commit()
        except BaseException:
            s.rollback()
            raise


def dispose_all() -> None:
    with _lock:
        for e in _engines.values():
            e.dispose()
        _engines.clear()
