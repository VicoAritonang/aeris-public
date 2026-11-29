"""MockProvider (docs/14 §6): scripted responses from YAML, or a Python policy callback."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel

from aeris.ids import new_id


def tool_call_response(calls: list[tuple[str, dict]], content: str | None = None) -> dict:
    return {"choices": [{"message": {"role": "assistant", "content": content, "tool_calls": [
        {"id": new_id("ev"), "type": "function", "function": {"name": n, "arguments": json.dumps(a)}}
        for n, a in calls]}}], "usage": {"prompt_tokens": 100, "completion_tokens": 20}}


def json_response(obj: Any) -> dict:
    return {"choices": [{"message": {"role": "assistant", "content": json.dumps(obj)}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20}}


def text_response(text: str) -> dict:
    return {"choices": [{"message": {"role": "assistant", "content": text}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20}}


class ScriptedMock:
    """YAML script: list of turns {role, when_tools_include?: [..], tool_calls?: [{name, arguments}], json?: {...},
    text?: str}. Turns are consumed in order per role; unmatched calls use `default_<role>`."""

    def __init__(self, script: list[dict] | str | Path, defaults: dict[str, Callable] | None = None):
        if isinstance(script, str | Path):
            script = yaml.safe_load(Path(script).read_text(encoding="utf-8"))
        self.turns = list(script or [])
        self.defaults = defaults or {}
        self.calls: list[dict] = []

    def __call__(self, role: str, messages: list[dict], tools: list[dict] | None,
                 response_model: type[BaseModel] | None) -> dict:
        names = {t["function"]["name"] for t in tools or []}
        self.calls.append({"role": role, "tools": sorted(names)})
        for i, t in enumerate(self.turns):
            if t.get("role", "planner") != role:
                continue
            need = set(t.get("when_tools_include") or [])
            if need and not need <= names:
                continue
            self.turns.pop(i)
            if "tool_calls" in t:
                return tool_call_response([(c["name"], c.get("arguments", {})) for c in t["tool_calls"]])
            if "json" in t:
                return json_response(t["json"])
            return text_response(t.get("text", ""))
        if role in self.defaults:
            return self.defaults[role](role, messages, tools, response_model)
        if response_model is not None:
            return json_response(_minimal(response_model))
        return text_response("ok")


def _minimal(model: type[BaseModel]) -> dict:
    """Smallest valid instance (used for unscripted structured calls in tests)."""
    from aeris.llm.structured import strictify

    def build(s: dict) -> Any:
        if "anyOf" in s:
            return None if any(x.get("type") == "null" for x in s["anyOf"]) else build(s["anyOf"][0])
        t = s.get("type")
        if isinstance(t, list):
            return None if "null" in t else build({**s, "type": t[0]})
        if "enum" in s:
            return s["enum"][0]
        if t == "object":
            return {k: build(v) for k, v in s.get("properties", {}).items()}
        if t == "array":
            return []
        if t == "string":
            return ""
        if t in ("number", "integer"):
            return 0
        if t == "boolean":
            return False
        return None

    return build(strictify(model))
