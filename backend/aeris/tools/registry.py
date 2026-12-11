"""Tool registry (docs/07)."""

from __future__ import annotations

from functools import lru_cache

from aeris.core.types import AerisError, ErrorCode, closest_matches
from aeris.tools.base import Tool


@lru_cache
def _all() -> dict[str, Tool]:
    from aeris.tools import data, eda, eval, finalize, jev, knowledge, meta, model, prep, split, task, ui

    out: dict[str, Tool] = {}
    for mod in (data, eda, task, prep, split, model, eval, finalize, meta, knowledge, jev, ui):
        for t in mod.TOOLS:
            out[t.name] = t
    return out


def get_tool(name: str) -> Tool:
    tools = _all()
    if name not in tools:
        raise AerisError(ErrorCode.SCHEMA_INVALID, f"unknown tool {name!r}",
                       hint=f"closest: {closest_matches(name, list(tools))}")
    return tools[name]


def all_tools() -> dict[str, Tool]:
    return dict(_all())


def tool_names() -> list[str]:
    return list(_all())


def catalog() -> list[dict]:
    return [{"name": t.name, "group": t.group, "description": t.description,
             "input_schema": t.Input.model_json_schema(), "allowed_phases": sorted(str(p) for p in t.allowed_phases),
             "side_effects": t.side_effects, "execution": t.execution} for t in _all().values()]
