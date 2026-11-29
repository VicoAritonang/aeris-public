"""Third-party model families via entry point group `aeris.models` (docs/05 §5)."""

from __future__ import annotations

from importlib.metadata import entry_points


def load_plugins() -> list[str]:
    from aeris.models.registry import ModelFamilySpec, register

    loaded: list[str] = []
    try:
        eps = entry_points(group="aeris.models")
    except Exception:
        return loaded
    for ep in eps:
        try:
            obj = ep.load()
            specs = obj() if callable(obj) and not isinstance(obj, ModelFamilySpec) else obj
            for spec in specs if isinstance(specs, list) else [specs]:
                register(spec)
                loaded.append(spec.family)
        except Exception:
            continue
    return loaded
