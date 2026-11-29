"""Plugin transformer registry via entry points group `aeris.transformers` (docs/02 §6)."""

from __future__ import annotations

from functools import lru_cache
from importlib.metadata import entry_points
from typing import Any

_extra: dict[str, Any] = {}


def register_transformer(name: str, factory: Any) -> None:
    """Programmatic registration (tests / embedding apps). factory(**params) -> sklearn transformer."""
    _extra[name] = factory
    plugin_transformers.cache_clear()


@lru_cache
def plugin_transformers() -> dict[str, Any]:
    out: dict[str, Any] = {}
    try:
        for ep in entry_points(group="aeris.transformers"):
            try:
                out[ep.name] = ep.load()
            except Exception:
                continue
    except Exception:
        pass
    out.update(_extra)
    return out
