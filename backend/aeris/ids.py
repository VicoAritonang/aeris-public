"""Prefixed ULID identifiers (docs/07 §0)."""

from __future__ import annotations

from typing import Literal

from ulid import ULID

Prefix = Literal["pj", "ds", "pl", "sp", "tr", "st", "mv", "pt", "ar", "rn", "dp", "jb", "ap", "ev", "lc", "au"]


def new_id(prefix: Prefix) -> str:
    return f"{prefix}_{str(ULID()).lower()}"


def prefix_of(id_: str) -> str:
    return id_.split("_", 1)[0]
