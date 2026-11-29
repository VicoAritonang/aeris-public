"""OpenRouter model catalog: capabilities and prices read from the live /models API (cached 24h).

Replaces hard-coded capability prefixes for OpenRouter models (docs/14 §1): vision, tool calling, structured
outputs, and per-token prices. Router models such as `typesafe/jev-router` report dynamic pricing (-1); their
real cost is taken from the response's `usage.cost` (see adapter).
"""

from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path

TTL_S = 24 * 3600
_lock = threading.Lock()
_mem: dict[str, ModelCaps] | None = None
_mem_ts = 0.0


@dataclass(frozen=True)
class ModelCaps:
    id: str
    vision: bool
    tools: bool
    structured: bool
    reasoning: bool
    context_length: int | None
    prompt_per_1m: float | None  # None = dynamic / unknown
    completion_per_1m: float | None


def _cache_path() -> Path:
    from aeris.config import get_settings

    return Path(get_settings().workspace).expanduser() / ".aeris" / "llm_cache" / "openrouter_models.json"


def _parse(data: list[dict]) -> dict[str, ModelCaps]:
    out: dict[str, ModelCaps] = {}
    for m in data:
        sp = set(m.get("supported_parameters") or [])
        mods = set((m.get("architecture") or {}).get("input_modalities") or [])
        pr = m.get("pricing") or {}

        def per_1m(v: object) -> float | None:
            try:
                f = float(v)  # type: ignore[arg-type]
            except (TypeError, ValueError):
                return None
            return None if f < 0 else f * 1e6

        out[m["id"]] = ModelCaps(id=m["id"], vision="image" in mods, tools="tools" in sp,
                                 structured="structured_outputs" in sp or "response_format" in sp,
                                 reasoning="reasoning" in sp, context_length=m.get("context_length"),
                                 prompt_per_1m=per_1m(pr.get("prompt")), completion_per_1m=per_1m(pr.get("completion")))
    return out


def load(refresh: bool = False) -> dict[str, ModelCaps]:
    """Return the catalog; never raises (empty dict when offline)."""
    global _mem, _mem_ts
    with _lock:
        if _mem is not None and not refresh and time.time() - _mem_ts < TTL_S:
            return _mem
        p = _cache_path()
        data: list[dict] | None = None
        if not refresh and p.exists() and time.time() - p.stat().st_mtime < TTL_S:
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                data = None
        if data is None and os.environ.get("OPENROUTER_API_KEY") and os.environ.get("AERIS_LLM_PRESET") != "offline":
            try:
                import httpx

                r = httpx.get("https://openrouter.ai/api/v1/models", timeout=20,
                              headers={"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"})
                r.raise_for_status()
                data = r.json().get("data", [])
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(json.dumps(data), encoding="utf-8")
            except Exception:
                data = None
        _mem = _parse(data or [])
        _mem_ts = time.time()
        return _mem


def caps(model_id: str) -> ModelCaps | None:
    return load().get(model_id)


def newest(n: int = 20, need_tools: bool = True) -> list[ModelCaps]:
    """Most recent catalog entries (the API lists newest first)."""
    out = [c for c in load().values() if c.tools or not need_tools]
    return out[:n]
