"""Run report rendering (docs/08 §8). Numbers are rendered from data; LLM text is validated by `validate_numbers`."""

from __future__ import annotations

import base64
import re
from pathlib import Path
from typing import Any

import markdown as md

NUM_RE = re.compile(r"(?<![A-Za-z_])[-+]?\d+(?:[.,]\d+)?%?")


def _numbers_in(text: str) -> list[float]:
    out = []
    for m in NUM_RE.findall(text):
        s = m.rstrip("%").replace(",", ".")
        try:
            v = float(s)
        except ValueError:
            continue
        out.append(v / 100 if m.endswith("%") else v)
    return out


def collect_numbers(obj: Any, acc: set[float] | None = None) -> set[float]:
    acc = acc if acc is not None else set()
    if isinstance(obj, bool):
        return acc
    if isinstance(obj, int | float):
        acc.add(float(obj))
    elif isinstance(obj, str):
        for v in _numbers_in(obj):
            acc.add(v)
    elif isinstance(obj, dict):
        for v in obj.values():
            collect_numbers(v, acc)
    elif isinstance(obj, list | tuple):
        for v in obj:
            collect_numbers(v, acc)
    return acc


def validate_numbers(text: str, context: Any, rel_tol: float = 0.02) -> tuple[str, list[str]]:
    """Remove sentences containing numbers not supported by the context (docs/08 §8)."""
    allowed = collect_numbers(context)
    exact = {float(i) for i in range(0, 11)} | {100.0}  # small counts / percent base: exact match only
    ok_sentences, removed = [], []
    for sent in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", text.strip()):
        nums = _numbers_in(sent)
        bad = [n for n in nums if n not in exact and not any(
            abs(n - a) <= max(rel_tol * abs(a), 0.0051) or abs(n - 100 * a) <= max(rel_tol * abs(100 * a), 0.51)
            for a in allowed)]
        if bad:
            removed.append(sent)
        else:
            ok_sentences.append(sent)
    return " ".join(ok_sentences), removed


def _img(path: str | None, embed: bool) -> str:
    if not path or not Path(path).exists():
        return ""
    if embed:
        b64 = base64.b64encode(Path(path).read_bytes()).decode()
        return f"![plot](data:image/png;base64,{b64})"
    return f"![plot]({Path(path).as_posix()})"


def f4(v: Any) -> str:
    if v is None:
        return "n/a"
    try:
        return f"{float(v):.4f}"
    except (TypeError, ValueError):
        return str(v)


def render_markdown(d: dict, embed_images: bool = False) -> str:
    """d: report data assembled by the generate_report tool."""
    L: list[str] = []
    task = d.get("task") or {}
    L += [f"# Aeris run report: {d['project_name']}", "",
          f"Run `{d['run_id']}` · mode `{d['mode']}` · status `{d['status']}` · generated {d['generated_at']}", ""]
    L += ["## 1. Executive summary", ""]
    L.append(f"**Goal:** {d.get('goal')}")
    L.append("")
    if d.get("final"):
        fm = d["final"]
        L.append(f"**Final model:** `{fm['family']}` (trial `{fm['trial_id']}`, model version `{fm.get('model_version_id')}`)")
        if d.get("holdout"):
            h = d["holdout"]
            pm = task.get("primary_metric")
            L.append(f"**Holdout {pm}:** {f4(h['scores'].get(pm))} (95% CI {h['ci95'].get(pm)}), "
                     f"CV {f4(fm.get('cv_mean'))} ± {f4(fm.get('cv_std'))}")
        elif d.get("clustering"):
            L.append(f"**Clustering:** {d['clustering'].get('reason')}")
    L.append("")
    if d.get("narrative"):
        L += [d["narrative"], ""]
    L += ["## 2. Data overview", ""]
    p = d.get("profile") or {}
    L.append(f"- Rows × columns: {p.get('n_rows')} × {p.get('n_cols')}; duplicate rows: {p.get('duplicate_rows')}")
    if p.get("ordering"):
        L.append(f"- Ordering check: ordered={p['ordering'].get('ordered')} {p['ordering'].get('detail', '')}")
    if p.get("target"):
        t = p["target"]
        L.append(f"- Target `{t.get('name')}`: " + (f"classes {t.get('class_counts')}" if t.get("class_counts") else
                                                     f"numeric (mean {f4((t.get('numeric') or {}).get('mean'))})"))
    L += ["", "| Column | Type | Missing % | Unique |", "|---|---|---|---|"]
    for c in (p.get("columns") or [])[:40]:
        L.append(f"| {c['name']} | {c['type']} | {c['missing_pct']} | {c['unique']} |")
    L.append("")
    if d.get("findings"):
        L += ["**Data quality findings and handling:**", ""]
        for f in d["findings"]:
            L.append(f"- [{f['severity']}] {f['statement']} *(status: {f['status']}{'; ' + f['note'] if f.get('note') else ''})*")
        L.append("")
    for pl in d.get("eda_plots", [])[:6]:
        L += [f"*{pl['kind']}*: {pl.get('caption', '')}", "", _img(pl.get("png_path"), embed_images), ""]
    L += ["## 3. Task definition and validation protocol", ""]
    L.append(f"- Task: `{task.get('task_type')}`, target `{task.get('target')}`, primary metric `{task.get('primary_metric')}`")
    if d.get("split"):
        s = d["split"]
        L.append(f"- Split: holdout `{s.get('holdout_strategy')}` ({s.get('holdout_fraction')}), CV `{s.get('cv_strategy')}` "
                 f"× {s.get('cv_folds')}" + (f" × {s.get('cv_repeats')} repeats" if s.get("cv_repeats") else "") +
                 f", shuffle={s.get('shuffle')}, seed={s.get('seed')}")
    if d.get("pipeline"):
        L.append("- Preprocessing (fitted inside each CV fold):")
        for st in d["pipeline"]:
            L.append(f"  - {st}")
    L.append("")
    L += ["## 4. Decisions log", ""]
    for e in d.get("decisions", []):
        L.append(f"- **[{e['phase']}] {e['tool'] or e['kind']}**: {e['rationale'] or ''} → {e.get('result') or ''}")
    L.append("")
    L += ["## 5. Leaderboard", "", f"| # | Trial | Family | {task.get('primary_metric')} CV mean ± std | Train | Fit s | Flags |",
          "|---|---|---|---|---|---|---|"]
    for i, r in enumerate(d.get("leaderboard", [])[:15], 1):
        L.append(f"| {i} | `{r['trial_id'][-8:]}` | {r['family']} | {f4(r['cv_mean'])} ± {f4(r['cv_std'])} | "
                 f"{f4(r.get('train_score'))} | {f4(r.get('fit_time_s'))} | {', '.join(r.get('flags') or [])} |")
    L.append("")
    if d.get("comparison"):
        L += [f"Statistical comparison: {d['comparison']}", ""]
    L += ["## 6. Final model", ""]
    if d.get("final"):
        fm = d["final"]
        L.append(f"- Family `{fm['family']}`, params `{fm.get('params')}`")
        if fm.get("selection_reason"):
            L.append(f"- Selection: {fm['selection_reason']}")
        if d.get("importance"):
            L += ["", "Feature importance (permutation, CV folds):", ""]
            for r in d["importance"][:10]:
                L.append(f"- `{r['feature']}`: {f4(r['importance'])}")
        for pl in d.get("model_plots", [])[:6]:
            L += ["", f"*{pl['kind']}*: {pl.get('caption', '')}", "", _img(pl.get("png_path"), embed_images)]
    L.append("")
    L += ["## 7. Holdout results", ""]
    if d.get("holdout"):
        h = d["holdout"]
        L += ["| Metric | Holdout | 95% CI | CV mean | Gap (CV − holdout) |", "|---|---|---|---|---|"]
        for m, v in h["scores"].items():
            L.append(f"| {m} | {f4(v)} | {h['ci95'].get(m, '')} | {f4(h['cv_scores'].get(m))} | {f4(h['cv_vs_holdout_gap'].get(m))} |")
        L.append("")
        L.append(f"Gap check (tolerance {f4(h.get('gap_tolerance'))}): **{'OK' if h.get('gap_ok') else 'FLAGGED: estimate unstable or possible selection overfitting'}**")
    else:
        L.append("No holdout evaluation (clustering or run ended before FINALIZE).")
    L.append("")
    L += ["## 8. Limitations and risks", ""]
    for r in d.get("risks", []):
        L.append(f"- {r}")
    L.append("")
    L += ["## 9. Reproducibility", ""]
    for k, v in (d.get("repro") or {}).items():
        L.append(f"- {k}: `{v}`")
    checks = d.get("standards") or []
    if checks:
        L += ["", "## 10. Quality checklist", "",
              "Computed from the run record against published practice (CRISP-DM, ML Test Score, Model Cards, "
              "Datasheets for Datasets). It shows what the evidence covers; it is not a certification.", "",
              "| Stage | Check | Status | Evidence | Practice |", "|---|---|---|---|---|"]
        for c in checks:
            L.append(f"| {c['stage']} | {c['title']} | **{c['status']}** | {c['evidence']} | {'; '.join(c['refs'])} |")
    return "\n".join(L) + "\n"


CSS = """body{font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;max-width:1000px;margin:2rem auto;padding:0 1rem;
color:#1f2328;line-height:1.5}table{border-collapse:collapse;margin:.5rem 0;font-size:.9rem}td,th{border:1px solid #d0d7de;
padding:4px 8px}th{background:#f6f8fa}img{max-width:100%;border:1px solid #eee;border-radius:6px}code{background:#f6f8fa;
padding:1px 4px;border-radius:4px}h1{border-bottom:2px solid #eee}h2{margin-top:2rem;border-bottom:1px solid #eee}
@media (prefers-color-scheme: dark){body{background:#0d1117;color:#e6edf3}th{background:#161b22}code{background:#161b22}
td,th{border-color:#30363d}}"""


def render_html(markdown_text: str, title: str) -> str:
    body = md.markdown(markdown_text, extensions=["tables", "fenced_code"])
    return (f"<!doctype html><html><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,"
            f"initial-scale=1'><title>{title}</title><style>{CSS}</style></head><body>{body}</body></html>")
