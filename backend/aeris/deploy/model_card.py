"""Model card generation (docs/10 §3). Numbers come from data; narrative is optional."""

from __future__ import annotations

from datetime import UTC, datetime


def _fmt(v) -> str:
    if v is None:
        return "n/a"
    if isinstance(v, float):
        return f"{v:.4f}"
    return str(v)


def model_card(mv_id: str, signature: dict, trial: dict, cv: dict, holdout: dict | None, data_info: dict,
               env: dict, llm_info: dict | None = None, importance: list[dict] | None = None,
               narrative: str | None = None) -> str:
    task = signature["task_type"]
    lines = [f"# Model card: {mv_id}", "",
             f"- **Task:** {task}" + (f", target `{signature.get('target')}`" if signature.get("target") else ""),
             f"- **Model family:** {trial.get('family')}  ",
             f"- **Primary metric:** {signature.get('primary_metric')}",
             f"- **Created:** {datetime.now(UTC).isoformat(timespec='seconds')}", ""]
    if narrative:
        lines += ["## Summary", "", narrative, ""]
    lines += ["## Intended use", "",
              "Predictions for rows drawn from the same population as the training data. Not validated for "
              "out-of-distribution inputs; monitor drift (PSI) in production.", "",
              "## Training data", "",
              f"- Dataset version `{data_info.get('dataset_version_id')}`, sha256 `{str(data_info.get('sha256'))[:16]}…`",
              f"- Rows (train split): {data_info.get('n_train')}, holdout: {data_info.get('n_holdout')}",
              f"- Features ({len(signature['features'])}): " + ", ".join(f"`{f['name']}`" for f in signature["features"][:40]),
              ""]
    if signature.get("classes"):
        lines.append(f"- Classes: {signature['classes']}")
        lines.append("")
    lines += ["## Performance", "", "| Metric | CV mean ± std | Holdout | Holdout 95% CI |", "|---|---|---|---|"]
    hs = (holdout or {}).get("scores", {})
    ci = (holdout or {}).get("ci95", {})
    for m, s in cv.items():
        if not isinstance(s, dict) or s.get("mean") is None:
            continue
        lines.append(f"| {m} | {_fmt(s.get('mean'))} ± {_fmt(s.get('std'))} | {_fmt(hs.get(m))} | "
                     f"{ci.get(m) if m in ci else ''} |")
    lines.append("")
    if holdout and holdout.get("extra", {}).get("per_class"):
        lines += ["### Per-class (holdout)", "", "| Class | Precision | Recall | F1 | Support |", "|---|---|---|---|---|"]
        for r in holdout["extra"]["per_class"]:
            lines.append(f"| {r['class']} | {r['precision']:.3f} | {r['recall']:.3f} | {r['f1']:.3f} | {r['support']} |")
        lines.append("")
    if importance:
        lines += ["## Most important features (permutation importance)", ""]
        for r in importance[:10]:
            lines.append(f"- `{r['feature']}`: {r['importance']:.4f}")
        lines.append("")
    lines += ["## Limitations", "",
              "- Performance estimates have sampling uncertainty (see CI); small holdouts are noisy.",
              "- Correlated features share importance; importance is not causality.",
              "- Fairness was not audited unless stated; check sensitive attributes before use in decisions.", "",
              "## Reproducibility", ""]
    for k, v in env.items():
        lines.append(f"- {k}: {v}")
    if llm_info:
        lines += ["", "## LLM involvement", "", f"- Agent models: {llm_info.get('models')}",
                  f"- LLM cost: ${llm_info.get('cost_usd', 0):.4f}"]
    return "\n".join(lines) + "\n"
