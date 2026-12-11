"""Model allowlist: the only LLMs this deployment may call (docs/14 §2d).

`AERIS_MODEL_ALLOWLIST` is a comma-separated list of `provider:model` glob patterns, e.g.
`openai:gpt-4o-mini,openrouter:typesafe/jev*`. Empty or unset means every configured model is allowed.
The check is enforced where requests are made (chat routing, embeddings, Jev decisions), so a preset,
a project config or a role override can never route a request to a model outside the list.
"""

from __future__ import annotations

import os
from fnmatch import fnmatchcase


def patterns() -> list[str]:
    raw = os.environ.get("AERIS_MODEL_ALLOWLIST", "")
    return [p.strip() for p in raw.split(",") if p.strip()]


def allowed(ref: str) -> bool:
    """True if `provider:model` may be called. The mock provider (tests) is always allowed."""
    pats = patterns()
    if not pats or ref.startswith("mock:"):
        return True
    if ":" not in ref:
        ref = f"openai:{ref}"
    return any(fnmatchcase(ref, p) for p in pats)


def describe() -> str:
    pats = patterns()
    return ", ".join(pats) if pats else "any configured model"
