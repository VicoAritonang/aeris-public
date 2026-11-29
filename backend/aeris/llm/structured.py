"""Strict JSON-schema conversion for OpenAI-compatible structured outputs / function calling (docs/14 §3)."""

from __future__ import annotations

import copy
from typing import Any

from pydantic import BaseModel

_UNSUPPORTED = ("default", "title", "examples", "minLength", "maxLength", "minimum", "maximum", "exclusiveMinimum",
                "exclusiveMaximum", "minItems", "maxItems", "pattern", "format", "uniqueItems", "discriminator")


def _resolve_refs(node: Any, defs: dict, depth: int = 0) -> Any:
    if depth > 30:
        return {"type": "object", "additionalProperties": False, "properties": {}, "required": []}
    if isinstance(node, dict):
        if "$ref" in node:
            name = node["$ref"].split("/")[-1]
            return _resolve_refs(copy.deepcopy(defs[name]), defs, depth + 1)
        return {k: _resolve_refs(v, defs, depth + 1) for k, v in node.items()}
    if isinstance(node, list):
        return [_resolve_refs(v, defs, depth + 1) for v in node]
    return node


def _make_nullable(s: dict) -> dict:
    if "anyOf" in s:
        if not any(x.get("type") == "null" for x in s["anyOf"]):
            s["anyOf"].append({"type": "null"})
        return s
    t = s.get("type")
    if t is None:
        return {"anyOf": [s, {"type": "null"}]}
    if isinstance(t, list):
        if "null" not in t:
            s["type"] = [*t, "null"]
        return s
    if "enum" in s:
        return {"anyOf": [s, {"type": "null"}]}
    s["type"] = [t, "null"]
    return s


def _strict(node: Any) -> Any:
    if isinstance(node, list):
        return [_strict(v) for v in node]
    if not isinstance(node, dict):
        return node
    s = {k: _strict(v) for k, v in node.items() if k not in _UNSUPPORTED}
    if "const" in s and "enum" not in s:
        s["enum"] = [s.pop("const")]
    if "allOf" in s and len(s["allOf"]) == 1:
        inner = s.pop("allOf")[0]
        s.update(inner)
    if s.get("type") == "object" or "properties" in s:
        # field names come from the original node: the generic pass above drops keys such as "title",
        # "default" or "format", which are valid property names
        props = node.get("properties", {})
        required = set(node.get("required", []))
        newp = {}
        for k, v in props.items():
            vv = _strict(v)
            if k not in required:
                vv = _make_nullable(vv)
            newp[k] = vv
        s["type"] = "object"
        s["properties"] = newp
        s["required"] = list(newp)
        if "additionalProperties" not in s or s.get("additionalProperties") not in (False,):
            if isinstance(node.get("additionalProperties"), dict):
                # free-form maps are not strict-compatible: represent as list of key/value pairs is caller's job;
                # here we fall back to a permissive object (strict disabled by caller if needed)
                s["additionalProperties"] = False
                s["properties"] = newp
            else:
                s["additionalProperties"] = False
    if s.get("type") == "array" and "items" not in s:
        s["items"] = {"type": "string"}
    return s


def strictify(model_or_schema: type[BaseModel] | dict) -> dict:
    schema = model_or_schema.model_json_schema() if isinstance(model_or_schema, type) else copy.deepcopy(model_or_schema)
    defs = schema.pop("$defs", {})
    schema = _resolve_refs(schema, defs)
    return _strict(schema)


def is_strict_compatible(schema: dict) -> list[str]:
    """Return problems that would make OpenAI strict mode reject the schema."""
    problems: list[str] = []

    def walk(n: Any, path: str) -> None:
        if isinstance(n, dict) and not n and path != "$":
            problems.append(f"{path}: empty schema (no type)")
        if isinstance(n, dict):
            if n.get("type") == "object" or "properties" in n:
                props = n.get("properties", {})
                if n.get("additionalProperties") is not False:
                    problems.append(f"{path}: additionalProperties must be false")
                if set(n.get("required", [])) != set(props):
                    problems.append(f"{path}: all properties must be required")
                if not props:
                    problems.append(f"{path}: empty object (free-form maps unsupported)")
            for k, v in n.items():
                walk(v, f"{path}.{k}")
        elif isinstance(n, list):
            for i, v in enumerate(n):
                walk(v, f"{path}[{i}]")

    walk(schema, "$")
    return problems
