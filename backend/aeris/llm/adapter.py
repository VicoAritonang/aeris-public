"""LLMClient: thin adapter over the official openai SDK (ADR-0007, docs/14 §3)."""

from __future__ import annotations

import base64
import hashlib
import json
import random
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ValidationError

from aeris.ids import new_id
from aeris.llm.policy import allowed as model_allowed
from aeris.llm.providers import (
    DEFAULT_ROUTES,
    PRESETS,
    PROVIDERS,
    model_supports_tools,
    model_supports_vision,
    parse_ref,
    supports_temperature,
)
from aeris.llm.structured import strictify
from aeris.logging import get_logger, redact_obj

log = get_logger("aeris.llm")

PRICES = yaml.safe_load((Path(__file__).parent / "prices.yaml").read_text(encoding="utf-8"))


class BudgetExhausted(Exception):
    pass


class LLMUnavailable(Exception):
    pass


QUOTA_CODES = ("insufficient_quota", "credit_balance_exhausted", "billing_hard_limit_reached")


def is_quota_error(e: Exception) -> bool:
    """Out of credits / billing limit: retrying cannot help, so the model is skipped (unlike a transient 429)."""
    return any(c in str(e) for c in QUOTA_CODES)


@dataclass
class ToolCallOut:
    id: str
    name: str
    arguments: str

    def args(self) -> dict:
        try:
            v = json.loads(self.arguments or "{}")
            return v if isinstance(v, dict) else {}
        except json.JSONDecodeError:
            return {"__malformed__": self.arguments}


@dataclass
class LLMResult:
    content: str | None
    tool_calls: list[ToolCallOut]
    parsed: Any
    model_ref: str
    provider: str
    tokens_in: int
    tokens_out: int
    cost_usd: float
    latency_ms: float
    cache_hit: bool
    raw_message: dict = field(default_factory=dict)


def price_for(provider: str, model: str) -> dict:
    if provider in ("mock", "local") or model.endswith(":free"):
        return {"input": 0.0, "cached_input": 0.0, "output": 0.0}
    table = (PRICES.get(provider) or {}).get(model)
    if table:
        return table
    if provider == "openrouter":
        from aeris.llm.catalog import caps

        c = caps(model)
        if c is not None and c.prompt_per_1m is not None and c.completion_per_1m is not None:
            return {"input": c.prompt_per_1m, "cached_input": c.prompt_per_1m, "output": c.completion_per_1m}
    return PRICES["default"]  # conservative estimate; OpenRouter responses carry the actual cost


def _strip_images(messages: list[dict]) -> tuple[list[dict], int]:
    n_img = 0
    out = []
    for m in messages:
        c = m.get("content")
        if isinstance(c, list):
            parts = []
            for p in c:
                if isinstance(p, dict) and p.get("type") == "image_url":
                    n_img += 1
                else:
                    parts.append(p)
            m = {**m, "content": parts}
        out.append(m)
    return out, n_img


def estimate_tokens(messages: list[dict], tools: list | None) -> int:
    messages, n_img = _strip_images(messages)
    try:
        import tiktoken

        enc = tiktoken.get_encoding("o200k_base")
        text = json.dumps(messages, default=str)
        n = len(enc.encode(text)) + 1100 * n_img
        if tools:
            n += len(enc.encode(json.dumps(tools)))
        return n
    except Exception:
        return len(json.dumps(messages, default=str)) // 3 + 1100 * n_img


MockFn = Callable[[str, list[dict], list[dict] | None, type[BaseModel] | None], dict]


class LLMClient:
    def __init__(self, routes: dict | None = None, preset: str = "default", cache_dir: Path | None = None,
                 budget_check: Callable[[float], None] | None = None,
                 on_call: Callable[[dict], None] | None = None, log_dir: Path | None = None,
                 mock: MockFn | None = None, cache_enabled: bool = True, timeout_s: float = 120):
        from aeris.llm.providers import resolve_preset

        preset = resolve_preset(preset) if preset == "auto" else preset
        base = PRESETS.get(preset, DEFAULT_ROUTES)
        self.routes: dict[str, dict] = {k: dict(v) for k, v in base.items()}
        for role, r in (routes or {}).items():
            self.routes[role] = {"model": r.get("model", ""), "fallbacks": r.get("fallbacks", [])}
        self.preset = preset
        self.cache_dir = cache_dir
        self.cache_enabled = cache_enabled and cache_dir is not None
        self.budget_check = budget_check
        self.on_call = on_call
        self.log_dir = log_dir
        self.mock = mock
        self.timeout_s = timeout_s
        self._clients: dict[str, Any] = {}
        self.dead: dict[str, str] = {}  # model ref -> reason (out of credits): skipped for the rest of this client
        self.total_cost = 0.0
        self.models_used: set[str] = set()
        if mock is not None:
            self.routes = {r: {"model": "mock:scripted", "fallbacks": []} for r in
                           {"planner", "critic", "vision", "summarizer", "coder", "generator", *(routes or {})}}

    # ------------------------------------------------------------------ routing
    def chain(self, role: str, need_vision: bool = False, need_tools: bool = False) -> list[str]:
        r = self.routes.get(role) or {}
        refs = [x for x in [r.get("model"), *(r.get("fallbacks") or [])] if x]
        out = []
        for ref in refs:
            prov, model = parse_ref(ref)
            p = PROVIDERS.get(prov)
            if p is None or not p.configured or not model_allowed(f"{prov}:{model}") or ref in self.dead:
                continue
            if need_vision and not model_supports_vision(prov, model):
                continue
            if need_tools and not model_supports_tools(prov, model):
                continue
            out.append(ref)
        return out

    def available(self, role: str) -> bool:
        if self.preset == "offline" and self.mock is None:
            return False
        return bool(self.chain(role, need_vision=role == "vision"))

    def _client(self, provider: str):
        if provider not in self._clients:
            from openai import OpenAI

            p = PROVIDERS[provider]
            self._clients[provider] = OpenAI(base_url=p.base_url, api_key=p.key(), timeout=self.timeout_s,
                                             max_retries=0, default_headers=p.extra_headers or None)
        return self._clients[provider]

    # ------------------------------------------------------------------ call
    def call(self, role: str, messages: list[dict], *, tools: list[dict] | None = None,
             response_model: type[BaseModel] | None = None, images: list[str | Path] | None = None,
             temperature: float | None = None, max_output_tokens: int | None = None, run_id: str | None = None,
             purpose: str | None = None, tool_choice: str | dict = "auto", parallel_tool_calls: bool = True,
             prompt_version: str | None = None) -> LLMResult:
        msgs = self._with_images(messages, images) if images else messages
        chain = self.chain(role, need_vision=bool(images), need_tools=bool(tools))
        if not chain:
            raise LLMUnavailable(f"no configured model for role {role!r}" + (" with vision" if images else ""))
        last_err: Exception | None = None
        for ref in chain:
            prov, model = parse_ref(ref)
            attempts_parse = 0
            cur_msgs = list(msgs)
            while attempts_parse < 2:
                try:
                    res = self._call_one(prov, model, role, cur_msgs, tools, response_model, temperature,
                                         max_output_tokens, run_id, purpose, tool_choice, parallel_tool_calls,
                                         prompt_version)
                except BudgetExhausted:
                    raise
                except Exception as e:
                    last_err = e
                    if is_quota_error(e):
                        self.dead[ref] = str(e)[:200]
                        log.warning("model out of credits; skipped from now on", model=ref)
                    else:
                        log.warning("llm call failed, trying fallback", model=ref, error=str(e)[:300])
                    break
                if response_model is not None:
                    try:
                        res.parsed = response_model.model_validate_json(_extract_json(res.content or ""))
                        return res
                    except (ValidationError, ValueError) as ve:
                        attempts_parse += 1
                        last_err = ve
                        cur_msgs = [*cur_msgs, {"role": "assistant", "content": res.content or ""},
                                    {"role": "user", "content": f"Your output did not validate: {str(ve)[:800]}. "
                                                                "Return ONLY valid JSON for the schema."}]
                        continue
                if tools and not res.tool_calls and tool_choice == "required":
                    attempts_parse += 1
                    cur_msgs = [*cur_msgs, {"role": "user", "content": "You must call one of the tools."}]
                    last_err = ValueError("no tool call")
                    continue
                return res
        raise LLMUnavailable(f"all models failed for role {role}: {last_err}")

    def embed(self, texts: list[str], model_ref: str = "openai:text-embedding-3-small", dimensions: int | None = None,
              batch_size: int = 128) -> tuple[list[list[float]], float]:
        """Embedding vectors for `texts` (OpenAI-compatible /embeddings). Returns (vectors, cost_usd).

        Used by the knowledge base (ADR-0010) at build time and, optionally, for query vectors at run time.
        """
        prov, model = parse_ref(model_ref)
        p = PROVIDERS.get(prov)
        if p is None or not p.configured:
            raise LLMUnavailable(f"embedding provider {prov!r} is not configured")
        if not model_allowed(f"{prov}:{model}"):
            raise LLMUnavailable(f"embedding model {prov}:{model} is not in AERIS_MODEL_ALLOWLIST")
        price = price_for(prov, model)["input"]
        out: list[list[float]] = []
        cost = 0.0
        for i in range(0, len(texts), batch_size):
            part = [t[:24000] or " " for t in texts[i:i + batch_size]]
            if self.budget_check:
                self.budget_check(sum(len(t) for t in part) / 3.5 * price / 1e6)
            kw: dict[str, Any] = {"model": model, "input": part}
            if dimensions:
                kw["dimensions"] = dimensions
            data = self._embed_with_retries(prov, kw)
            out += [d["embedding"] for d in sorted(data["data"], key=lambda d: d["index"])]
            c = int((data.get("usage") or {}).get("prompt_tokens") or 0) * price / 1e6
            cost += c
            self.total_cost += c
        return out, cost

    def _embed_with_retries(self, prov: str, kw: dict) -> dict:
        import openai

        cli = self._client(prov)
        for attempt in range(7):  # long batch jobs (knowledge builds) must survive short network outages
            try:
                return cli.embeddings.create(**kw).model_dump()
            except (openai.RateLimitError, openai.APITimeoutError, openai.APIConnectionError,
                    openai.InternalServerError):
                if attempt == 6:
                    raise
                time.sleep(min(30.0, 0.5 * (2 ** attempt)) + random.random() * 0.3)
        raise RuntimeError("unreachable")

    def _with_images(self, messages: list[dict], images: list[str | Path]) -> list[dict]:
        parts = []
        for p in images:
            b = Path(p).read_bytes()
            parts.append({"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(b).decode(),
                                                             "detail": "auto"}})
        out = list(messages)
        last = out[-1]
        content = last["content"] if isinstance(last["content"], list) else [{"type": "text", "text": last["content"]}]
        out[-1] = {**last, "content": [*content, *parts]}
        return out

    def _cache_key(self, model_ref: str, payload: dict) -> str:
        return hashlib.sha256((model_ref + json.dumps(payload, sort_keys=True, default=str)).encode()).hexdigest()

    def _call_one(self, prov, model, role, msgs, tools, response_model, temperature, max_tokens, run_id, purpose,
                  tool_choice, parallel_tool_calls, prompt_version) -> LLMResult:
        ref = f"{prov}:{model}"
        kw: dict[str, Any] = {"model": model, "messages": msgs}
        if tools:
            kw["tools"] = tools
            kw["tool_choice"] = tool_choice
            if prov == "openai":
                kw["parallel_tool_calls"] = parallel_tool_calls
        if response_model is not None:
            kw["response_format"] = {"type": "json_schema", "json_schema": {
                "name": response_model.__name__, "strict": True, "schema": strictify(response_model)}}
        if temperature is not None and supports_temperature(model):
            kw["temperature"] = temperature
        if max_tokens:
            kw["max_completion_tokens"] = max_tokens
        if prov == "openrouter":
            kw["extra_body"] = {"usage": {"include": True}}  # actual billed cost in usage.cost
        key = self._cache_key(ref, kw)
        if self.cache_enabled and self.cache_dir is not None:
            cp = self.cache_dir / f"{key}.json"
            if cp.exists():
                data = json.loads(cp.read_text(encoding="utf-8"))
                res = self._result_from(data, prov, model, 0.0, cache_hit=True)
                self._record(res, role, run_id, purpose, prompt_version, kw)
                return res
        # budget estimate
        p = price_for(prov, model)
        est_in = estimate_tokens(msgs, tools)
        est_cost = (est_in * p["input"] + (max_tokens or 1500) * p["output"]) / 1e6
        if self.budget_check:
            self.budget_check(est_cost)
        t0 = time.time()
        if prov == "mock":
            data = self.mock(role, msgs, tools, response_model)  # type: ignore[misc]
            data.setdefault("usage", {"prompt_tokens": est_in, "completion_tokens": 50})
        else:
            data = self._request_with_retries(prov, kw)
        res = self._result_from(data, prov, model, (time.time() - t0) * 1000, cache_hit=False)
        if self.cache_enabled and self.cache_dir is not None and prov != "mock":
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            (self.cache_dir / f"{key}.json").write_text(json.dumps(data), encoding="utf-8")
        self._record(res, role, run_id, purpose, prompt_version, kw)
        return res

    def _request_with_retries(self, prov: str, kw: dict) -> dict:
        import openai

        cli = self._client(prov)
        delay = 0.5
        for attempt in range(4):
            try:
                r = cli.chat.completions.create(**kw)
                return r.model_dump()
            except (openai.RateLimitError, openai.APITimeoutError, openai.APIConnectionError,
                    openai.InternalServerError) as e:
                if attempt == 3 or is_quota_error(e):
                    raise
                ra = None
                try:
                    ra = float(e.response.headers.get("retry-after")) if getattr(e, "response", None) else None  # type: ignore[union-attr,arg-type]
                except (TypeError, ValueError):
                    ra = None
                time.sleep(min(30.0, ra if ra else delay * (2 ** attempt)) + random.random() * 0.3)
            except openai.BadRequestError as e:
                # some providers reject parallel_tool_calls / strict params: retry once without them
                msg = str(e)
                if "parallel_tool_calls" in kw and "parallel" in msg:
                    kw = {k: v for k, v in kw.items() if k != "parallel_tool_calls"}
                    continue
                raise
        raise RuntimeError("unreachable")

    def _result_from(self, data: dict, prov: str, model: str, latency_ms: float, cache_hit: bool) -> LLMResult:
        choice = (data.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        tcs = [ToolCallOut(id=tc.get("id") or new_id("ev"), name=(tc.get("function") or {}).get("name", ""),
                           arguments=(tc.get("function") or {}).get("arguments", "{}"))
               for tc in (msg.get("tool_calls") or [])]
        usage = data.get("usage") or {}
        tin = int(usage.get("prompt_tokens") or 0)
        tout = int(usage.get("completion_tokens") or 0)
        cached = int(((usage.get("prompt_tokens_details") or {}) or {}).get("cached_tokens") or 0)
        p = price_for(prov, model)
        cost = 0.0 if cache_hit else ((tin - cached) * p["input"] + cached * p["cached_input"] + tout * p["output"]) / 1e6
        if not cache_hit and usage.get("cost") is not None:  # OpenRouter usage accounting: authoritative
            try:
                cost = float(usage["cost"])
            except (TypeError, ValueError):
                pass
        routed = data.get("model")
        if routed and routed != model:
            msg = {**msg, "_routed_model": routed}
        return LLMResult(content=msg.get("content"), tool_calls=tcs, parsed=None, model_ref=f"{prov}:{model}",
                         provider=prov, tokens_in=tin, tokens_out=tout, cost_usd=cost, latency_ms=latency_ms,
                         cache_hit=cache_hit, raw_message=msg)

    def _record(self, res: LLMResult, role: str, run_id: str | None, purpose: str | None,
                prompt_version: str | None, kw: dict) -> None:
        self.total_cost += res.cost_usd
        self.models_used.add(res.model_ref)
        info = {"role": role, "model": res.model_ref, "provider": res.provider, "tokens_in": res.tokens_in,
                "tokens_out": res.tokens_out, "cost_usd": round(res.cost_usd, 6), "latency_ms": round(res.latency_ms, 1),
                "cache_hit": res.cache_hit, "purpose": purpose, "prompt_version": prompt_version, "run_id": run_id,
                "routed_model": res.raw_message.get("_routed_model")}
        if self.log_dir is not None:
            try:
                self.log_dir.mkdir(parents=True, exist_ok=True)
                kw_log = {k: v for k, v in kw.items() if k != "messages"}
                msgs = []
                for m in kw.get("messages", []):
                    c = m.get("content")
                    if isinstance(c, list):
                        c = [x if x.get("type") != "image_url" else {"type": "image_url", "image_url": "<image>"} for x in c]
                    msgs.append({**m, "content": c})
                (self.log_dir / f"{int(time.time() * 1000)}_{role}.json").write_text(
                    json.dumps(redact_obj({"request": {**kw_log, "messages": msgs}, "response": res.raw_message,
                                           "meta": info}), default=str, indent=1), encoding="utf-8")
            except Exception:
                pass
        if self.on_call:
            self.on_call(info)


def _extract_json(text: str) -> str:
    t = text.strip()
    if t.startswith("```"):
        t = t.strip("`")
        if t.lower().startswith("json"):
            t = t[4:]
    s, e = t.find("{"), t.rfind("}")
    return t[s:e + 1] if s >= 0 and e > s else t
