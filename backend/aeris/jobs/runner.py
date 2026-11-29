"""JobRunner: process-pool (spawn, Windows-safe) or thread execution of heavy computations (ADR-0002).

A job is a picklable top-level function `fn(payload, reporter) -> result`. The reporter sends progress
(0..1, message) back to the main process and exposes `cancelled()`.
"""

from __future__ import annotations

import concurrent.futures as cf
import multiprocessing as mp
import os
import queue
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from aeris.logging import get_logger

log = get_logger("aeris.jobs")


class Reporter:
    """Passed to job functions (picklable)."""

    def __init__(self, job_id: str, q: Any, cancel_event: Any):
        self.job_id = job_id
        self._q = q
        self._cancel = cancel_event

    def progress(self, frac: float, message: str = "", **extra: Any) -> None:
        try:
            self._q.put(("progress", self.job_id, float(frac), message, extra))
        except Exception:
            pass

    def event(self, type_: str, **payload: Any) -> None:
        try:
            self._q.put(("event", self.job_id, type_, payload))
        except Exception:
            pass

    def cancelled(self) -> bool:
        try:
            return bool(self._cancel.is_set())
        except Exception:
            return False


@dataclass
class JobHandle:
    job_id: str
    future: cf.Future
    cancel_event: Any
    on_progress: Callable[[float, str, dict], None] | None = None
    on_event: Callable[[str, dict], None] | None = None
    progress: float = 0.0
    message: str = ""
    meta: dict = field(default_factory=dict)


def _worker_init(rayon_threads: int = 1) -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    # Rust kernels (ADR-0009): split the cores between workers instead of one full rayon pool each
    os.environ.setdefault("RAYON_NUM_THREADS", str(max(1, rayon_threads)))
    import warnings

    warnings.filterwarnings("ignore")


class JobRunner:
    def __init__(self, max_workers: int = 2, mode: str | None = None):
        self.mode = mode or os.environ.get("AERIS_JOB_MODE", "process")
        self.max_workers = max_workers
        self._handles: dict[str, JobHandle] = {}
        self._lock = threading.Lock()
        if self.mode == "process":
            ctx = mp.get_context("spawn")
            self._manager = ctx.Manager()
            self._q = self._manager.Queue()
            self._pool: cf.Executor = cf.ProcessPoolExecutor(max_workers=max_workers, mp_context=ctx,
                                                             initializer=_worker_init,
                                                             initargs=((os.cpu_count() or 1) // max(1, max_workers),))
        else:
            self._manager = None  # type: ignore[assignment]
            self._q = queue.Queue()
            self._pool = cf.ThreadPoolExecutor(max_workers=max_workers)
        self._stop = threading.Event()
        self._pump = threading.Thread(target=self._pump_loop, daemon=True, name="aeris-job-pump")
        self._pump.start()

    def _new_event(self) -> Any:
        return self._manager.Event() if self._manager is not None else threading.Event()

    def submit(self, job_id: str, fn: Callable[[Any, Reporter], Any], payload: Any,
               on_progress: Callable[[float, str, dict], None] | None = None,
               on_event: Callable[[str, dict], None] | None = None) -> JobHandle:
        cancel = self._new_event()
        rep = Reporter(job_id, self._q, cancel)
        fut = self._pool.submit(fn, payload, rep)
        h = JobHandle(job_id, fut, cancel, on_progress, on_event)
        with self._lock:
            self._handles[job_id] = h
        return h

    def cancel(self, job_id: str) -> bool:
        h = self._handles.get(job_id)
        if not h:
            return False
        h.cancel_event.set()
        h.future.cancel()
        return True

    def status(self, job_id: str) -> dict:
        h = self._handles.get(job_id)
        if not h:
            return {"job_id": job_id, "status": "unknown"}
        f = h.future
        st = "cancelled" if f.cancelled() else "running" if f.running() else "done" if f.done() else "queued"
        if f.done() and not f.cancelled() and f.exception() is not None:
            st = "failed"
        return {"job_id": job_id, "status": st, "progress": h.progress, "message": h.message}

    def _pump_loop(self) -> None:
        while not self._stop.is_set():
            try:
                item = self._q.get(timeout=0.2)
            except queue.Empty:
                continue
            except (EOFError, OSError, BrokenPipeError):
                break
            except Exception:
                continue
            try:
                kind, job_id = item[0], item[1]
                h = self._handles.get(job_id)
                if not h:
                    continue
                if kind == "progress":
                    h.progress, h.message = item[2], item[3]
                    if h.on_progress:
                        h.on_progress(item[2], item[3], item[4])
                elif kind == "event" and h.on_event:
                    h.on_event(item[2], item[3])
            except Exception as e:
                log.warning("job pump error", error=str(e))

    def shutdown(self) -> None:
        self._stop.set()
        for h in list(self._handles.values()):
            try:
                h.cancel_event.set()
            except Exception:
                pass
        self._pool.shutdown(wait=False, cancel_futures=True)
        if self._manager is not None:
            try:
                self._manager.shutdown()
            except Exception:
                pass
