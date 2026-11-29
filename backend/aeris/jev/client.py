"""Client for System-1 decision models (TypeSafe Jev) over OpenRouter's Decisions API (ADR-0012, docs/20).

Decision models do not write prose. A request carries a `state` (one record) and typed `questions`
(`noul` = calibrated P(true), `choice` = probabilities over keys, `score` = ordinal scale), and the answer is a
probability distribution. That makes them usable as cheap, fast feature/label oracles inside the engine: the
numbers they return are data, not LLM text.

Endpoint: `POST https://openrouter.ai/api/alpha/decisions` (alpha). Verified 2026-11-18 for
`typesafe/jev-1.14` and `typesafe/jev-1.13` (both reject `/chat/completions`).
"""

from __future__ import annotations

import hashlib
import json
import random
import sqlite3
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from aeris.logging import get_logger

log = get_logger("aeris.jev")

DECISIONS_URL = "https://openrouter.ai/api/alpha/decisions"
JEV_MODELS = ("typesafe/jev-1.14", "typesafe/jev-1.13")
# USD per 1M input tokens (decision models bill input only); the billed `usage.cost` is authoritative.
INPUT_PRICE_PER_1M = 0.042

QuestionType = Literal["noul", "choice", "score"]


class Question(BaseModel):
    """One typed question (wire format of the Decisions API)."""

    model_config = ConfigDict(extra="forbid")
    type: QuestionType
    instructions: str
    criteria: dict[str, str] | list[str] | None = None

    def wire(self) -> dict:
        d: dict[str, Any] = {"type": self.type, "instructions": self.instructions}
        if self.criteria is not None:
            d["criteria"] = self.criteria
        return d


@dataclass
class Answer:
    """Parsed answer. `value`: noul -> P(true); choice -> winning key; score -> 0-indexed interpolated position."""

    type: str
    value: float | str | None
    probabilities: dict[str, float] = field(default_factory=dict)
    confidence: float | None = None

    @property
    def answered(self) -> bool:
        return self.value is not None


@dataclass
class Decision:
    answers: dict[str, Answer | None]  # None = refused / missing (never a negative verdict)
    model: str
    cost_usd: float
    input_tokens: int
    cache_hit: bool
    latency_ms: float


class JevError(Exception):
    pass


MockFn = Callable[[str, Any, dict[str, dict]], dict[str, dict]]


def parse_answer(raw: dict | None) -> Answer | None:
    if not isinstance(raw, dict):
        return None
    t = raw.get("type")
    probs = {str(k): float(v) for k, v in (raw.get("probabilities") or {}).items() if v is not None}
    conf = raw.get("confidence")
    conf_f = float(conf) if isinstance(conf, int | float) else None
    if t == "noul" and isinstance(raw.get("noul"), int | float):
        p = float(raw["noul"])
        return Answer("noul", p, {"true": p, "false": 1.0 - p}, conf_f if conf_f is not None else max(p, 1 - p))
    if t == "choice" and isinstance(raw.get("choice"), str):
        return Answer("choice", raw["choice"], probs, conf_f)
    if t == "score" and isinstance(raw.get("score"), int | float):
        return Answer("score", float(raw["score"]), probs, conf_f)
    return None  # refusal, box (unsupported here) or unexpected shape


def _canon(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, default=str, ensure_ascii=False)


class _Cache:
    """Process-safe persistent cache (SQLite WAL). Decision answers are deterministic per (model, state, questions),
    so caching makes replays identical and means a value is paid for once per workspace."""

    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        with self._conn() as c:
            c.execute("PRAGMA journal_mode=WAL")
            c.execute("CREATE TABLE IF NOT EXISTS decisions (key TEXT PRIMARY KEY, model TEXT, answers TEXT, "
                      "created REAL)")

    def _conn(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path, timeout=30)

    def get(self, key: str) -> tuple[str, dict] | None:
        with self._lock, self._conn() as c:
            row = c.execute("SELECT model, answers FROM decisions WHERE key = ?", (key,)).fetchone()
        return (row[0], json.loads(row[1])) if row else None

    def put(self, key: str, model: str, answers: dict) -> None:
        with self._lock, self._conn() as c:
            c.execute("INSERT OR REPLACE INTO decisions VALUES (?, ?, ?, ?)", (key, model, _canon(answers), time.time()))


class JevClient:
    """Typed, cached, concurrent client. `budget_check(est_usd)` may raise to stop before spending."""

    def __init__(self, models: Sequence[str] = JEV_MODELS, cache_path: Path | None = None,
                 budget_check: Callable[[float], None] | None = None, mock: MockFn | None = None,
                 concurrency: int = 16, timeout_s: float = 60, api_key: str | None = None):
        self.models = [m for m in models if m]
        if not self.models:
            raise JevError("no Jev model configured")
        self.cache = _Cache(cache_path) if cache_path is not None else None
        self.budget_check = budget_check
        self.mock = mock
        self.concurrency = max(1, min(64, concurrency))
        self.timeout_s = timeout_s
        self._api_key = api_key
        self._http: Any = None
        self._lock = threading.Lock()
        self.total_cost = 0.0
        self.calls = 0
        self.cache_hits = 0
        self.input_tokens = 0
        self.models_used: set[str] = set()

    # ------------------------------------------------------------------ availability
    @staticmethod
    def configured() -> bool:
        from aeris.llm.providers import PROVIDERS

        return PROVIDERS["openrouter"].configured

    def _key(self) -> str:
        if self._api_key:
            return self._api_key
        from aeris.llm.providers import PROVIDERS

        k = PROVIDERS["openrouter"].key()
        if not k:
            raise JevError("OPENROUTER_API_KEY is not configured (Jev runs on OpenRouter)")
        return k

    def _client(self) -> Any:
        with self._lock:
            if self._http is None:
                import httpx

                from aeris.llm.providers import PROVIDERS

                headers = {"Authorization": f"Bearer {self._key()}", "Content-Type": "application/json",
                           **PROVIDERS["openrouter"].extra_headers}
                self._http = httpx.Client(timeout=self.timeout_s, headers=headers)
            return self._http

    # ------------------------------------------------------------------ calls
    @staticmethod
    def estimate_cost(state: Any, questions: dict[str, Question]) -> float:
        n_tokens = len(_canon(state)) / 3.5 + len(_canon({k: q.wire() for k, q in questions.items()})) / 3.5 + 250
        return n_tokens * INPUT_PRICE_PER_1M / 1e6

    def decide(self, state: Any, questions: dict[str, Question]) -> Decision:
        qwire = {k: q.wire() for k, q in questions.items()}
        last: Exception | None = None
        for model in self.models:
            key = hashlib.sha256((model + _canon(state) + _canon(qwire)).encode()).hexdigest()
            if self.cache is not None:
                hit = self.cache.get(key)
                if hit is not None:
                    with self._lock:
                        self.cache_hits += 1
                    return Decision({k: parse_answer(hit[1].get(k)) for k in questions}, hit[0], 0.0, 0, True, 0.0)
            if self.budget_check is not None:
                self.budget_check(self.estimate_cost(state, questions))
            t0 = time.time()
            raw: dict[str, Any]
            try:
                if self.mock is not None:
                    raw = {"model": model, "answers": self.mock(model, state, qwire),
                           "usage": {"input_tokens": 0, "cost": 0.0}}
                else:
                    raw = self._post({"model": model, "state": state, "questions": qwire})
            except _ModelRejected as e:
                last = e
                log.warning("jev model rejected request, trying fallback", model=model, error=str(e)[:200])
                continue
            answers: dict = raw.get("answers") or {}
            usage: dict = raw.get("usage") or {}
            cost = float(usage.get("cost") or 0.0)
            tokens = int(usage.get("input_tokens") or 0)
            with self._lock:
                self.total_cost += cost
                self.calls += 1
                self.input_tokens += tokens
                self.models_used.add(str(raw.get("model") or model))
            if self.cache is not None:
                self.cache.put(key, str(raw.get("model") or model), answers)
            return Decision({k: parse_answer(answers.get(k)) for k in questions}, str(raw.get("model") or model),
                            cost, tokens, False, (time.time() - t0) * 1000)
        raise JevError(f"all Jev models failed: {last}")

    def decide_many(self, states: Sequence[Any], questions: dict[str, Question],
                    progress: Callable[[int, int], None] | None = None,
                    cancelled: Callable[[], bool] | None = None) -> list[Decision]:
        """Answer the same questions for many states, in order. Identical states are asked once."""
        uniq: dict[str, int] = {}
        order: list[int] = []
        reps: list[Any] = []
        for s in states:
            k = _canon(s)
            if k not in uniq:
                uniq[k] = len(reps)
                reps.append(s)
            order.append(uniq[k])
        out: list[Decision | None] = [None] * len(reps)
        done = 0

        def one(i: int) -> None:
            nonlocal done
            if cancelled and cancelled():
                raise JevError("cancelled")
            out[i] = self.decide(reps[i], questions)
            with self._lock:
                done += 1
                n = done
            if progress and (n % 25 == 0 or n == len(reps)):
                progress(n, len(reps))

        if len(reps) <= 1 or self.concurrency == 1:
            for i in range(len(reps)):
                one(i)
        else:
            with ThreadPoolExecutor(max_workers=min(self.concurrency, len(reps))) as pool:
                for f in [pool.submit(one, i) for i in range(len(reps))]:
                    f.result()
        return [out[j] for j in order]  # type: ignore[misc]

    def _post(self, body: dict) -> dict:
        import httpx

        cli = self._client()
        delay = 0.5
        for attempt in range(5):
            try:
                r = cli.post(DECISIONS_URL, json=body)
            except (httpx.TimeoutException, httpx.TransportError) as e:
                if attempt == 4:
                    raise JevError(f"network error: {type(e).__name__}") from e
                time.sleep(delay * (2 ** attempt) + random.random() * 0.3)
                continue
            if r.status_code == 200:
                return dict(r.json())
            text = r.text[:400]
            in_flight = r.status_code == 402 and "openrouter_in_flight_budget" in text
            if r.status_code in (429, 500, 502, 503, 524, 529) or in_flight:
                if attempt == 4:
                    raise JevError(f"Jev unavailable (HTTP {r.status_code})")
                try:
                    ra = float(r.headers.get("retry-after") or 0)
                except ValueError:
                    ra = 0.0
                time.sleep(min(30.0, ra or delay * (2 ** attempt)) + random.random() * 0.3)
                continue
            if r.status_code in (400, 404):
                raise _ModelRejected(f"HTTP {r.status_code}: {text}")
            raise JevError(f"Jev request failed (HTTP {r.status_code}): {text}")
        raise JevError("unreachable")

    def usage(self) -> dict:
        return {"cost_usd": round(self.total_cost, 6), "requests": self.calls, "cache_hits": self.cache_hits,
                "input_tokens": self.input_tokens, "models": sorted(self.models_used)}


class _ModelRejected(JevError):
    pass
