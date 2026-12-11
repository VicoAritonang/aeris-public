"""Settings (env / .env) and project config (aeris.yaml). See docs/13 §2 and docs/14 §5."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


def _find_dotenv() -> Path | None:
    """Walk up from CWD looking for a .env file (repo root holds it)."""
    cur = Path.cwd().resolve()
    for p in [cur, *cur.parents]:
        cand = p / ".env"
        if cand.is_file():
            return cand
    here = Path(__file__).resolve()
    for p in here.parents:
        cand = p / ".env"
        if cand.is_file():
            return cand
    return None


_dotenv = _find_dotenv()
if _dotenv:
    load_dotenv(_dotenv, override=False)


class Settings(BaseSettings):
    # empty values (`AERIS_MAX_WORKERS=` as in .env.example) mean "not set"
    model_config = SettingsConfigDict(env_prefix="AERIS_", extra="ignore", env_ignore_empty=True)

    workspace: Path = Path.home() / "aeris-workspace"
    llm_preset: Literal["auto", "default", "openai", "free", "jev", "mini", "offline"] = "auto"
    llm_cache: Literal["on", "off"] = "on"
    max_workers: int | None = None
    max_upload_mb: int = 1024
    host: str = "127.0.0.1"
    port: int = 8765
    api_token: SecretStr | None = None
    max_features: int = 5000

    @property
    def workers(self) -> int:
        if self.max_workers:
            return max(1, self.max_workers)
        return max(1, (os.cpu_count() or 2) - 1)


class TaskConfig(BaseModel):
    target: str | None = None
    type: Literal["binary", "multiclass", "regression", "clustering"] | None = None
    primary_metric: str | None = None


class ValidationConfig(BaseModel):
    holdout_fraction: float = 0.2
    cv_folds: int = 5
    nested_cv: bool = False


Gate = Literal["framing", "data", "selection"]
ALL_GATES: tuple[Gate, ...] = ("framing", "data", "selection")


class AgentConfig(BaseModel):
    mode: Literal["auto", "assisted", "copilot", "manual"] = "auto"
    max_parallel_calls: int = 4
    max_repair_attempts: int = 2
    max_context_tokens: int = 24000
    ask_timeout_s: int = 120
    max_steps: int = 80
    knowledge: bool = True  # PLAYBOOK card + consult_knowledge (ADR-0010)
    knowledge_cards: int = 4
    # assisted mode: where the agent stops for a person's sign-off (aeris.standards.GATES)
    gates: list[Gate] = Field(default_factory=lambda: list(ALL_GATES))


class BudgetConfig(BaseModel):
    max_llm_usd: float = 1.0
    max_wall_minutes: float = 30
    max_trials: int = 60
    max_tool_errors: int = 15
    patience: int = 3
    min_delta: float = 0.002


class AllowConfig(BaseModel):
    deep_learning: bool = True
    tabpfn: bool = False
    run_python: bool = False
    run_python_auto: bool = False
    url_datasets: bool = False
    jev: bool = False  # Jev System-1 tools send row values to OpenRouter (ADR-0012)


class ModelsConfig(BaseModel):
    include: list[str] = Field(default_factory=list)
    exclude: list[str] = Field(default_factory=lambda: ["gaussian_process"])


class RoleRoute(BaseModel):
    model: str
    fallbacks: list[str] = Field(default_factory=list)


class LLMConfig(BaseModel):
    preset: Literal["auto", "default", "openai", "free", "jev", "mini", "offline"] | None = None
    roles: dict[str, RoleRoute] = Field(default_factory=dict)
    max_sample_rows: int = 5
    jev_models: list[str] = Field(default_factory=lambda: ["typesafe/jev-1.14", "typesafe/jev-1.13"])


class DeployConfig(BaseModel):
    latency_budget_ms: float = 50
    default_target: Literal["local_process", "docker_build", "bundle_zip"] = "local_process"


class TabPFNPlugin(BaseModel):
    enabled: bool = False
    checkpoint: str = "v2"


class PluginsConfig(BaseModel):
    tabpfn: TabPFNPlugin = Field(default_factory=TabPFNPlugin)


class PrivacyConfig(BaseModel):
    send_samples: bool = True


class ProjectConfig(BaseModel):
    seed: int = 42
    task: TaskConfig = Field(default_factory=TaskConfig)
    validation: ValidationConfig = Field(default_factory=ValidationConfig)
    agent: AgentConfig = Field(default_factory=AgentConfig)
    budgets: BudgetConfig = Field(default_factory=BudgetConfig)
    allow: AllowConfig = Field(default_factory=AllowConfig)
    models: ModelsConfig = Field(default_factory=ModelsConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    deploy: DeployConfig = Field(default_factory=DeployConfig)
    plugins: PluginsConfig = Field(default_factory=PluginsConfig)
    privacy: PrivacyConfig = Field(default_factory=PrivacyConfig)

    @classmethod
    def load(cls, path: Path | None) -> ProjectConfig:
        if path is None or not path.exists():
            return cls()
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        return cls.model_validate(data)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(self.model_dump(mode="json"), sort_keys=False), encoding="utf-8")


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out


@lru_cache
def get_settings() -> Settings:
    return Settings()


def reset_settings() -> None:
    get_settings.cache_clear()


PROVIDER_ENV = {
    "openai": "OPENAI_API_KEY",
    "groq": "GROQ_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
}


def provider_key(provider: str) -> SecretStr | None:
    env = PROVIDER_ENV.get(provider)
    if not env:
        return None
    val = os.environ.get(env)
    return SecretStr(val) if val else None
