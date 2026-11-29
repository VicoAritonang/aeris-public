"""Prompt helpers and template loading (docs/06 §6, docs/15 §1 prompt-injection hygiene)."""

from __future__ import annotations

import hashlib
import re
from functools import lru_cache
from pathlib import Path

from jinja2 import Environment, FileSystemLoader

PROMPT_DIR = Path(__file__).resolve().parents[1] / "agent" / "prompts"
_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def sanitize(text: str, max_len: int = 64) -> str:
    t = _CTRL.sub("", str(text))
    return t if len(t) <= max_len else t[: max_len - 1] + "…"


def data_block(text: str) -> str:
    """Fence untrusted data (column names, values, captions)."""
    t = _CTRL.sub("", text).replace("</data>", "</ data>")
    return f"<data>\n{t}\n</data>"


@lru_cache
def _env() -> Environment:
    return Environment(loader=FileSystemLoader(str(PROMPT_DIR)), keep_trailing_newline=True, autoescape=False)


def render(name: str, **ctx) -> tuple[str, str]:
    """Render a prompt template; returns (text, version) where version = file name + content hash."""
    tpl = _env().get_template(name)
    src = (PROMPT_DIR / name).read_text(encoding="utf-8")
    ver = f"{name}@{hashlib.sha256(src.encode()).hexdigest()[:8]}"
    return tpl.render(**ctx), ver
