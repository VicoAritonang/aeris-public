"""Provider registry and role routing (docs/14 §1-2)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from aeris.config import provider_key

Role = str  # planner | critic | vision | summarizer | coder | generator


@dataclass
class Provider:
    id: str
    base_url: str | None
    env_key: str | None
    supports_tools: bool = True
    supports_json_schema: bool = True
    supports_vision: bool = True
    extra_headers: dict = field(default_factory=dict)

    def key(self) -> str | None:
        if self.id in ("mock",):
            return "mock"
        if self.id == "local":
            return os.environ.get("AERIS_LOCAL_LLM_KEY", "local")
        k = provider_key(self.id)
        return k.get_secret_value() if k else None

    @property
    def configured(self) -> bool:
        return self.key() is not None


PROVIDERS: dict[str, Provider] = {
    "openai": Provider("openai", "https://api.openai.com/v1", "OPENAI_API_KEY"),
    "groq": Provider("groq", "https://api.groq.com/openai/v1", "GROQ_API_KEY", supports_vision=False),
    "openrouter": Provider("openrouter", "https://openrouter.ai/api/v1", "OPENROUTER_API_KEY",
                           extra_headers={"HTTP-Referer": os.environ.get("OPENROUTER_APP_URL", "http://localhost"),
                                          "X-Title": os.environ.get("OPENROUTER_APP_NAME", "Aeris")}),
    "local": Provider("local", os.environ.get("AERIS_LOCAL_LLM_URL", "http://localhost:11434/v1"), None),
    "mock": Provider("mock", None, None),
}

# model capability overrides (vision / reasoning models without temperature)
VISION_MODELS_PREFIX = ("gpt-4o", "gpt-4.1", "gpt-5", "gpt-6", "google/gemma-4", "nvidia/nemotron-3-nano-omni")
NO_TEMPERATURE_PREFIX = ("gpt-5", "gpt-6", "o1", "o3", "o4")

DEFAULT_ROUTES: dict[str, dict[str, list[str] | str]] = {
    "planner": {"model": "openai:gpt-5.4-mini", "fallbacks": ["openai:gpt-5.5", "groq:openai/gpt-oss-120b"]},
    "critic": {"model": "openai:gpt-5.5", "fallbacks": ["openai:gpt-5.4-mini"]},
    "vision": {"model": "openai:gpt-5.5", "fallbacks": ["openai:gpt-5.4-mini"]},
    "summarizer": {"model": "groq:openai/gpt-oss-120b", "fallbacks": ["openai:gpt-5.4-nano"]},
    "coder": {"model": "openai:gpt-5.4-mini", "fallbacks": ["openai:gpt-5.5"]},
    "generator": {"model": "openai:gpt-5.4-mini", "fallbacks": ["groq:openai/gpt-oss-120b",
                                                               "openrouter:typesafe/jev-router"]},
}

FREE_ROUTES: dict[str, dict[str, list[str] | str]] = {
    "planner": {"model": "groq:openai/gpt-oss-120b", "fallbacks": ["openrouter:nvidia/nemotron-3-super-120b-a12b:free"]},
    "critic": {"model": "groq:openai/gpt-oss-120b", "fallbacks": []},
    "vision": {"model": "", "fallbacks": []},
    "summarizer": {"model": "groq:openai/gpt-oss-20b", "fallbacks": ["groq:openai/gpt-oss-120b"]},
    "coder": {"model": "groq:openai/gpt-oss-120b", "fallbacks": []},
    "generator": {"model": "groq:openai/gpt-oss-120b", "fallbacks": []},
}


# TypeSafe Jev (OpenRouter `typesafe/jev-router`): routes each request to the best model/reasoning effort.
# Verified 2026-10-12 for strict tool calling, json_schema structured outputs and image input (docs/14 §2).
JEV = "openrouter:typesafe/jev-router"
JEV_ROUTES: dict[str, dict[str, list[str] | str]] = {
    "planner": {"model": JEV, "fallbacks": ["openai:gpt-5.4-mini", "openai:gpt-5.5"]},
    "critic": {"model": JEV, "fallbacks": ["openai:gpt-5.5"]},
    "vision": {"model": JEV, "fallbacks": ["openai:gpt-5.5", "openai:gpt-5.4-mini"]},
    "summarizer": {"model": JEV, "fallbacks": ["groq:openai/gpt-oss-120b", "openai:gpt-5.4-nano"]},
    "coder": {"model": JEV, "fallbacks": ["openai:gpt-5.4-mini"]},
    "generator": {"model": JEV, "fallbacks": ["openai:gpt-5.4-mini", "groq:openai/gpt-oss-120b"]},
}

# `mini`: gpt-4o-mini for every role (tool calling, structured outputs and vision), Jev router as the fallback.
# The preset for deployments whose AERIS_MODEL_ALLOWLIST admits only those two (docs/14 §2d).
MINI = "openai:gpt-4o-mini"
MINI_ROUTES: dict[str, dict[str, list[str] | str]] = {
    role: {"model": MINI, "fallbacks": [JEV]}
    for role in ("planner", "critic", "vision", "summarizer", "coder", "generator")
}

PRESETS = {"default": DEFAULT_ROUTES, "openai": DEFAULT_ROUTES, "free": FREE_ROUTES, "jev": JEV_ROUTES,
           "mini": MINI_ROUTES}


def resolve_preset(preset: str | None) -> str:
    """`auto` (the default) picks the best preset for the keys that are configured (docs/14 §2c):
    OpenAI key -> `openai`; else OpenRouter -> `jev`; else Groq -> `free`; else `offline` (manual mode)."""
    if preset not in (None, "", "auto"):
        return str(preset)
    from aeris.llm.policy import allowed

    if PROVIDERS["openai"].configured:
        if not allowed(str(DEFAULT_ROUTES["planner"]["model"])) and allowed(MINI):
            return "mini"  # the allowlist admits gpt-4o-mini but not the default models
        return "openai"
    if PROVIDERS["openrouter"].configured:
        return "jev"
    if PROVIDERS["groq"].configured:
        return "free"
    return "offline"


def parse_ref(ref: str) -> tuple[str, str]:
    if ":" not in ref:
        return "openai", ref
    prov, model = ref.split(":", 1)
    return prov, model


def model_supports_vision(provider: str, model: str) -> bool:
    p = PROVIDERS.get(provider)
    if provider == "mock":
        return True
    if p is None or not p.supports_vision:
        return False
    if provider == "openrouter":
        from aeris.llm.catalog import caps

        c = caps(model)
        if c is not None:
            return c.vision
    return model.startswith(VISION_MODELS_PREFIX)


def model_supports_tools(provider: str, model: str) -> bool:
    if provider == "openrouter":
        from aeris.llm.catalog import caps

        c = caps(model)
        if c is not None:
            return c.tools
    p = PROVIDERS.get(provider)
    return bool(p and p.supports_tools)


def supports_temperature(model: str) -> bool:
    return not model.startswith(NO_TEMPERATURE_PREFIX)
