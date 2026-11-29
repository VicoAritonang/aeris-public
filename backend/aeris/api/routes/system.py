"""System, settings and LLM provider routes (docs/11 §1)."""

from __future__ import annotations

import os
import platform
import time
from importlib.metadata import version

from fastapi import APIRouter, Depends

from aeris import __version__
from aeris.api.deps import app_ctx
from aeris.services.context import AppContext

router = APIRouter(prefix="/api", tags=["system"])


@router.get("/health")
def health():
    return {"status": "ok", "version": __version__}


def _v(p: str) -> str | None:
    try:
        return version(p)
    except Exception:
        return None


@router.get("/system")
def system(app: AppContext = Depends(app_ctx)):
    from aeris.core import accel, device
    from aeris.llm.providers import PROVIDERS
    from aeris.models.registry import all_specs, available

    dev = device.detect()
    return {
        "version": __version__, "python": platform.python_version(), "platform": platform.platform(),
        "cpu_count": os.cpu_count(), "gpu": dev.name if dev.gpu else None, "device": dev.as_dict(),
        "workspace": str(app.workspace.root), "workers": app.settings.workers,
        "libraries": {p: _v(p) for p in ("scikit-learn", "lightgbm", "xgboost", "catboost", "torch", "optuna", "shap",
                                         "polars", "onnxruntime", "openai", "fastapi")},
        "plugins": {"tabpfn": _v("tabpfn") is not None, "sentence_transformers": _v("sentence-transformers") is not None},
        "model_families": {f: available(s) for f, s in all_specs().items()},
        "native_kernels": accel.info(),
        "llm_providers": {k: {"key_present": p.configured} for k, p in PROVIDERS.items() if k != "mock"},
        "llm_preset": app.settings.llm_preset,
        "knowledge": _knowledge(app),
    }


def _knowledge(app: AppContext) -> dict:
    try:
        from aeris.knowledge.store import get_kb

        s = get_kb(app.workspace.root).stats()
        return {k: s[k] for k in ("version", "cards", "concepts", "relations", "chunks", "sources", "dense")}
    except Exception as e:
        return {"error": str(e)[:200]}


@router.get("/llm/providers")
def providers(app: AppContext = Depends(app_ctx)):
    from aeris.llm.providers import DEFAULT_ROUTES, FREE_ROUTES, PRESETS, PROVIDERS, resolve_preset

    effective = resolve_preset(app.settings.llm_preset)
    routes = PRESETS.get(effective, DEFAULT_ROUTES) if effective != "free" else FREE_ROUTES
    return {"preset": app.settings.llm_preset, "effective_preset": effective,
            "providers": [{"id": k, "base_url": p.base_url, "key_present": p.configured,
                           "supports_vision": p.supports_vision} for k, p in PROVIDERS.items() if k != "mock"],
            "routes": routes}


@router.post("/llm/providers/check")
def check_providers():
    from aeris.llm.adapter import LLMClient
    from aeris.llm.providers import PROVIDERS

    out = []
    cli = LLMClient()
    for k, p in PROVIDERS.items():
        if k in ("mock", "local") or not p.configured:
            out.append({"id": k, "ok": False, "configured": p.configured})
            continue
        t0 = time.time()
        try:
            models = [m.id for m in cli._client(k).models.list().data]
            out.append({"id": k, "ok": True, "configured": True, "latency_ms": round((time.time() - t0) * 1000),
                        "n_models": len(models), "sample_models": sorted(models)[:15]})
        except Exception as e:
            out.append({"id": k, "ok": False, "configured": True, "error": f"{type(e).__name__}: {str(e)[:200]}"})
    return out


@router.get("/settings")
def get_settings_route(app: AppContext = Depends(app_ctx)):
    s = app.settings
    return {"workspace": str(app.workspace.root), "llm_preset": s.llm_preset, "llm_cache": s.llm_cache,
            "max_workers": s.workers, "max_upload_mb": s.max_upload_mb}


@router.get("/tools")
def tools():
    from aeris.tools.registry import catalog

    return catalog()
