"""Finalize tools (docs/07 §8): finalize_model, export_model, generate_report, deploy_model."""

from __future__ import annotations

import platform
import warnings
from datetime import UTC, datetime
from importlib.metadata import version as pkg_version
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from aeris.core.types import AerisError, ErrorCode, Phase, metric_direction
from aeris.db import models as dbm
from aeris.db.session import session_scope
from aeris.ids import new_id
from aeris.storage.workspace import read_json, write_json
from aeris.tools.base import Tool, ToolContext


def env_info() -> dict:
    out = {"python": platform.python_version(), "platform": platform.platform()}
    for p in ("scikit-learn", "lightgbm", "xgboost", "catboost", "torch", "optuna", "onnxruntime", "aeris"):
        try:
            out[p] = pkg_version(p)
        except Exception:
            pass
    lock = Path(__file__).resolve().parents[2] / "uv.lock"
    if lock.exists():
        import hashlib

        out["uv.lock sha256"] = hashlib.sha256(lock.read_bytes()).hexdigest()[:16]
    return out


# ------------------------------------------------------------------------ finalize_model
class FinalizeModelInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    trial_id: str | None = Field(None, description="defaults to the selection rule's choice (best CV, Occam among ties)")
    refit_on: Literal["train", "train_plus_holdout"] = "train"
    rationale: str


class FinalizeModelOutput(BaseModel):
    model_version_id: str
    trial_id: str
    family: str
    paths: dict[str, str]
    signature: dict
    selection_reason: str
    notes: list[str]


def select_final_trial(ctx: ToolContext) -> tuple[str, str]:
    """docs/06 §4 final selection: best CV mean among stable trials; Occam among statistical ties."""
    from aeris.eval.stats import corrected_resampled_ttest

    st = ctx.state
    task = ctx.require_task()
    if task.task_type == "clustering":
        if not st.best_trial_id:
            raise AerisError(ErrorCode.PHASE_NOT_ALLOWED, "no clustering result", hint="run cluster_search")
        return st.best_trial_id, (st.clustering_result or {}).get("reason", "recommended by cluster_search")
    nodes = [n for n in st.ok_nodes() if n.family != "dummy"]
    if not nodes:
        raise AerisError(ErrorCode.PHASE_NOT_ALLOWED, "no successful trials to finalize", hint="train candidates first",
                       retryable=False)
    d = metric_direction(task.primary_metric)
    stds = [n.cv_std for n in nodes if n.cv_std is not None]
    med = float(np.median(stds)) if stds else 0.0
    stable = [n for n in nodes if n.cv_std is None or n.cv_std <= 2 * med + 1e-12] or nodes
    stable.sort(key=lambda n: -d * (n.cv_mean or 0))
    best = stable[0]
    reason = f"best CV {task.primary_metric}={best.cv_mean:.4f}±{best.cv_std:.4f} among stable trials ({best.family})"
    if len(stable) > 1:
        bt = ctx.project.trial(best.trial_id)
        a = ((bt.cv_json or {}).get(task.primary_metric) or {}).get("per_fold") or []
        _, folds = ctx.project.split_train(st.split_id)  # type: ignore[arg-type]
        ntr, nte = (len(folds[0][0]), len(folds[0][1])) if folds else (100, 25)
        ties = []
        for n in stable[1:8]:
            t = ctx.project.trial(n.trial_id)
            b = ((t.cv_json or {}).get(task.primary_metric) or {}).get("per_fold") or []
            k = min(len(a), len(b))
            if k < 2:
                continue
            _, p = corrected_resampled_ttest([x if x is not None else np.nan for x in a[:k]],
                                             [x if x is not None else np.nan for x in b[:k]], ntr, nte)
            if p > 0.05:
                ties.append(n)
        if ties:
            def complexity(n):
                ens = 1 if n.is_ensemble else 0
                tier = {"baseline": 0, "classical": 1, "gbdt": 2, "dl": 3, "foundation": 3, "meta": 4}
                from aeris.models.registry import get_spec

                try:
                    tr = tier[get_spec(n.family).tier] if n.family != "ensemble" else 4
                except AerisError:
                    tr = 2
                return (ens, tr, n.n_features or 0, -d * (n.cv_mean or 0))

            cands = [best, *ties]
            simplest = min(cands, key=complexity)
            if simplest.trial_id != best.trial_id:
                reason = (f"Occam rule: {simplest.family} ({task.primary_metric}={simplest.cv_mean:.4f}) is statistically "
                          f"tied with the top CV trial {best.family} ({best.cv_mean:.4f}, corrected t-test p>0.05) "
                          f"and is simpler/faster")
                best = simplest
            else:
                reason += f"; also the simplest among {len(cands)} statistically tied candidates"
    return best.trial_id, reason


class FinalizeModel(Tool):
    name = "finalize_model"
    group = "finalize"
    description = ("Commit to one trial: refit its pipeline+model on the full training split, save joblib + input "
                   "signature + drift baseline. trial_id=None applies the selection rule (best stable CV; Occam "
                   "among statistically tied candidates).")
    Input = FinalizeModelInput
    Output = FinalizeModelOutput
    allowed_phases = {Phase.FINALIZE}
    side_effects = "state"
    execution = "worker"

    def validate(self, inp: FinalizeModelInput, ctx: ToolContext) -> None:
        ctx.require_task()
        if inp.trial_id:
            t = ctx.project.trial(inp.trial_id)
            if t.status != "ok":
                raise AerisError(ErrorCode.UNKNOWN_ID, f"trial {inp.trial_id} is not ok")
        if inp.refit_on == "train_plus_holdout" and not ctx.state.holdout_opened:
            raise AerisError(ErrorCode.GUARDRAIL_VIOLATION, "train_plus_holdout refit only after evaluate_holdout")

    def run(self, inp: FinalizeModelInput, ctx: ToolContext) -> FinalizeModelOutput:
        from aeris.deploy.drift import build_baseline
        from aeris.tools.fitting import build_signature, fit_trial_model, train_frame

        task = ctx.require_task()
        if inp.trial_id:
            tid, reason = inp.trial_id, inp.rationale
        else:
            tid, reason = select_final_trial(ctx)
        trial = ctx.project.trial(tid)
        mv_id = new_id("mv")
        mdir = ctx.project.paths.models / mv_id
        mdir.mkdir(parents=True, exist_ok=True)
        notes: list[str] = []
        ctx.progress(0.1, f"fitting {trial.family}")
        model = fit_trial_model(ctx, trial, mdir, include_holdout=inp.refit_on == "train_plus_holdout")
        jpath = mdir / "model.joblib"
        joblib.dump(model, jpath)
        if task.task_type == "clustering":
            ds = ctx.require_dataset()
            from aeris.tools.taskdata import feature_columns

            pdf = ctx.project.pandas(ds)
            X = pdf[feature_columns(task, list(pdf.columns))]
            preds = model.predict(X)
            if getattr(model, "surrogate_agreement", None) is not None:
                notes.append(f"transductive {model.algorithm}: deployed kNN surrogate agreement "
                             f"{model.surrogate_agreement:.3f}")
                if model.surrogate_agreement < 0.98:
                    notes.append("surrogate agreement < 0.98 (docs/10 §1): predictions for new rows are approximate")
        else:
            X, _ = train_frame(ctx)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                preds = model.predict(X)
        thr = (trial.extra_json or {}).get("threshold")
        sig = build_signature(ctx, X, trial, threshold=thr)
        write_json(mdir / "signature.json", sig)
        write_json(mdir / "drift_baseline.json", build_baseline(X, preds))
        paths = {"joblib": str(jpath), "signature": str(mdir / "signature.json"),
                 "drift_baseline": str(mdir / "drift_baseline.json")}
        (mdir / "requirements.txt").write_text("\n".join(f"{k}=={v}" for k, v in env_info().items()
                                                         if k not in ("python", "platform", "uv.lock sha256")) + "\n",
                                               encoding="utf-8")
        row = dbm.ModelVersion(id=mv_id, project_id=ctx.project.id, trial_id=tid, run_id=ctx.run_id,
                               refit_on=inp.refit_on, signature_json=sig, metrics_json=trial.cv_json or {},
                               paths_json=paths, stage="candidate")
        with session_scope(ctx.project.db_path) as s:
            s.add(row)
        ctx.state.final_model_version_id = mv_id
        write_json(mdir / "meta.json", {"trial_id": tid, "selection_reason": reason, "refit_on": inp.refit_on,
                                        "notes": notes, "env": env_info()})
        return FinalizeModelOutput(model_version_id=mv_id, trial_id=tid, family=trial.family, paths=paths,
                                   signature=sig, selection_reason=reason, notes=notes)

    def summarize(self, out: FinalizeModelOutput) -> str:
        return f"{out.model_version_id} from {out.trial_id} ({out.family}): {out.selection_reason}"


# ------------------------------------------------------------------------ export_model
class ExportModelInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model_version_id: str | None = None
    formats: list[Literal["onnx", "joblib", "torchscript"]] = Field(default_factory=lambda: ["onnx", "joblib"])  # type: ignore[arg-type]


class ExportModelOutput(BaseModel):
    artifacts: dict[str, str]
    onnx: dict | None
    model_card_path: str
    notes: list[str]


class ExportModel(Tool):
    name = "export_model"
    group = "finalize"
    description = ("Export a model version: joblib (always), ONNX with a parity check (max |Δproba| ≤ 1e-4 on 256 rows; "
                   "parity failures are kept but marked and not used for serving), and the model card.")
    Input = ExportModelInput
    Output = ExportModelOutput
    allowed_phases = {Phase.FINALIZE, Phase.REPORT, Phase.DONE}
    side_effects = "new_artifact"

    def validate(self, inp: ExportModelInput, ctx: ToolContext) -> None:
        if not (inp.model_version_id or ctx.state.final_model_version_id):
            raise AerisError(ErrorCode.PHASE_NOT_ALLOWED, "no model version", hint="finalize_model first")

    def run(self, inp: ExportModelInput, ctx: ToolContext) -> ExportModelOutput:
        from aeris.deploy.model_card import model_card
        from aeris.deploy.onnx_utils import export_onnx, parity_check
        from aeris.tools.fitting import train_frame

        mv = ctx.project.model_version(inp.model_version_id or ctx.state.final_model_version_id)  # type: ignore[arg-type]
        task = ctx.require_task()
        mdir = Path((mv.paths_json or {})["joblib"]).parent
        paths = dict(mv.paths_json or {})
        notes = []
        onnx_info = None
        model = joblib.load(paths["joblib"])
        trial = ctx.project.trial(mv.trial_id)
        if "onnx" in inp.formats:
            if task.task_type == "clustering" or trial.family == "ensemble":
                notes.append(f"ONNX export not supported for {trial.family}; joblib runtime will be used")
                onnx_info = {"ok": False, "reason": "unsupported model type"}
            else:
                try:
                    X, _ = train_frame(ctx)
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        om, types, method = export_onnx(model, X, task.task_type, str(mdir))
                        parity = parity_check(om, types, model, X, task.task_type,
                                              len(task.classes) if task.classes else None)
                    if (mv.signature_json or {}).get("threshold") is not None:
                        parity["note"] = "decision threshold is applied by the serving app on probabilities"
                    p = mdir / "model.onnx"
                    p.write_bytes(om.SerializeToString())
                    onnx_info = {"ok": parity["ok"], "method": method, "parity": parity}
                    paths["onnx"] = str(p)
                    if not parity["ok"]:
                        notes.append("ONNX parity check failed; ONNX marked parity_failed and joblib is used for serving")
                except Exception as e:
                    onnx_info = {"ok": False, "reason": f"{type(e).__name__}: {str(e)[:300]}"}
                    notes.append(f"ONNX export failed (non-fatal): {type(e).__name__}")
        if "torchscript" in inp.formats:
            from aeris.models.dl.base import TorchTabularEstimator

            est = model.steps[-1][1] if hasattr(model, "steps") else None
            if isinstance(est, TorchTabularEstimator):
                import torch

                mod = est.export_module()
                ts = torch.jit.trace(mod, torch.zeros(1, est.n_features_in_))
                tp = mdir / "model_core.torchscript.pt"
                ts.save(str(tp))
                paths["torchscript"] = str(tp)
                notes.append("torchscript contains the network only; apply the sklearn preprocessing first")
            else:
                notes.append("torchscript only applies to deep learning models")
        # model card
        holdout = ctx.state.holdout_report if ctx.state.final_model_version_id == mv.id else mv.holdout_json
        split = ctx.project.split_row(ctx.state.split_id) if ctx.state.split_id else None
        ds_row = ctx.project.dataset_row(split.dataset_version_id if split else ctx.require_dataset())
        n_train = n_hold = None
        if split:
            tr, _ = ctx.project.split_train(split.id)
            n_train = len(tr)
            n_hold = (holdout or {}).get("n_holdout")
        imp = None
        expl = [a for a in _artifacts(ctx, "explanation") if (read_json(Path(a.path)).get("trial_id") == mv.trial_id)]
        if expl:
            imp = read_json(Path(expl[-1].path)).get("permutation")
        card = model_card(mv.id, mv.signature_json or {}, {"family": trial.family}, trial.cv_json or {}, holdout,
                          {"dataset_version_id": ds_row.id, "sha256": ds_row.sha256, "n_train": n_train,
                           "n_holdout": n_hold}, env_info(),
                          {"models": sorted(ctx.state.prompt_versions), "cost_usd": ctx.state.used.llm_usd},
                          importance=imp)
        cp = mdir / "model_card.md"
        cp.write_text(card, encoding="utf-8")
        paths["model_card"] = str(cp)
        meta = read_json(mdir / "meta.json") if (mdir / "meta.json").exists() else {}
        meta["onnx"] = onnx_info
        write_json(mdir / "meta.json", meta)
        with session_scope(ctx.project.db_path) as s:
            row = s.get(dbm.ModelVersion, mv.id)
            if row:
                row.paths_json = paths
                s.add(row)
        ctx.state.exported = True
        return ExportModelOutput(artifacts=paths, onnx=onnx_info, model_card_path=str(cp), notes=notes)

    def summarize(self, out: ExportModelOutput) -> str:
        return f"exported {sorted(out.artifacts)}; onnx={out.onnx}; {out.notes}"


def _artifacts(ctx: ToolContext, kind: str) -> list[dbm.Artifact]:
    from sqlmodel import select

    with session_scope(ctx.project.db_path) as s:
        return list(s.exec(select(dbm.Artifact).where(dbm.Artifact.project_id == ctx.project.id,
                                                      dbm.Artifact.kind == kind)).all())


# ------------------------------------------------------------------------ generate_report
class GenerateReportInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    format: Literal["html", "md", "both"] = "both"
    audience: Literal["technical", "business"] = "technical"


class GenerateReportOutput(BaseModel):
    artifact_ids: dict[str, str]
    paths: dict[str, str]
    removed_unsupported_sentences: list[str]
    sections: list[str]


class GenerateReport(Tool):
    name = "generate_report"
    group = "finalize"
    description = ("Render the run report (HTML + Markdown): data overview, task/validation protocol, decisions log, "
                   "leaderboard, final model, holdout with CIs, risks, reproducibility. Numbers come from data; the "
                   "LLM narrative is validated against them.")
    Input = GenerateReportInput
    Output = GenerateReportOutput
    allowed_phases = {Phase.REPORT, Phase.FINALIZE, Phase.DONE}
    side_effects = "new_artifact"

    def run(self, inp: GenerateReportInput, ctx: ToolContext) -> GenerateReportOutput:
        from aeris.core.journal import Journal
        from aeris.eval.report import render_html, render_markdown, validate_numbers
        from aeris.prep.steps import PrepStep, step_summary

        st = ctx.state
        task = st.task
        journal = Journal(ctx.project.run_dir(st.run_id), st.run_id, ctx.project.db_path)
        entries = journal.entries()
        prof = None
        if st.profile_artifact_id:
            from aeris.data.profile import DatasetProfile, compact_profile

            prof = compact_profile(DatasetProfile.model_validate(ctx.project.load_json_artifact(st.profile_artifact_id)))
        d = metric_direction(task.primary_metric) if task else 1
        lb = sorted([n for n in st.ok_nodes() if not n.family.startswith("cluster:")], key=lambda n: -d * (n.cv_mean or 0))
        if task and task.task_type == "clustering":
            lb = sorted(st.ok_nodes(), key=lambda n: -(n.cv_mean or 0))
        final = None
        model_plots = []
        importance = None
        if st.final_model_version_id:
            mv = ctx.project.model_version(st.final_model_version_id)
            tr = ctx.project.trial(mv.trial_id)
            meta_p = Path((mv.paths_json or {})["joblib"]).parent / "meta.json"
            meta = read_json(meta_p) if meta_p.exists() else {}
            final = {"family": tr.family, "trial_id": tr.id, "model_version_id": mv.id, "params": tr.params_json,
                     "cv_mean": tr.cv_mean, "cv_std": tr.cv_std, "selection_reason": meta.get("selection_reason"),
                     "onnx": meta.get("onnx")}
            expl = [a for a in _artifacts(ctx, "explanation") if read_json(Path(a.path)).get("trial_id") == tr.id]
            if expl:
                importance = read_json(Path(expl[-1].path)).get("permutation")
        plots = []
        for pid in st.plot_ids:
            try:
                a = ctx.project.artifact(pid)
                plots.append({"kind": (a.meta_json or {}).get("kind"), "caption": (a.meta_json or {}).get("caption"),
                              "png_path": a.path})
            except AerisError:
                continue
        eda_kinds = {"target_by_index", "pairplot", "correlation_heatmap", "target_distribution", "mutual_info_bar",
                     "pca_2d", "numeric_histograms", "feature_vs_target_scatter"}
        eda_plots = [p for p in plots if p["kind"] in eda_kinds]
        model_plots = [p for p in plots if p["kind"] not in eda_kinds]
        decisions = []
        for e in entries:
            if e.kind == "tool_call" and e.actor in ("planner", "user", "executor"):
                res = next((x for x in entries if x.kind == "tool_result" and x.call_id == e.call_id), None)
                decisions.append({"phase": e.phase, "tool": e.tool, "kind": e.kind, "rationale": e.rationale,
                                  "result": (res.output_summary or (res.error or {}).get("message")) if res else None})
            elif e.kind in ("review", "phase_change", "note"):
                decisions.append({"phase": e.phase, "tool": None, "kind": e.kind, "rationale": e.text, "result": None})
        split_spec = ctx.project.split_row(st.split_id).spec_json if st.split_id else None
        pipe_steps = []
        if st.final_model_version_id:
            tr = ctx.project.trial(ctx.project.model_version(st.final_model_version_id).trial_id)
            if tr.pipeline_id:
                pipe_steps = [step_summary(PrepStep.model_validate(s)) for s in
                              ctx.project.pipeline(tr.pipeline_id, tr.pipeline_version).steps_json or []]
        risks = []
        if st.leakage_verdict and st.leakage_verdict != "clean":
            risks.append(f"Leakage check verdict: {st.leakage_verdict}")
        for f in st.findings:
            if f.severity == "critical" and f.status != "addressed":
                risks.append(f"Unaddressed critical finding: {f.statement}")
        if st.holdout_report and st.holdout_report.get("gap_ok") is False:
            risks.append("CV-vs-holdout gap exceeds tolerance: performance estimate unstable or selection overfitting")
        if prof and prof.get("n_rows", 0) < 1000:
            risks.append("Small dataset: estimates have wide confidence intervals; holdout is small")
        risks.append("Data drift after deployment can degrade performance; monitor PSI per feature")
        sens = [c["name"] for c in (prof or {}).get("columns", []) if any(k in c["name"].lower() for k in
                ("sex", "gender", "race", "ethnic", "religion", "age", "nationality"))]
        if sens:
            risks.append(f"Potentially sensitive attributes present ({sens}); fairness was not audited")
        data = {"project_name": ctx.project.project.name, "run_id": st.run_id, "mode": st.mode, "status": st.status,
                "generated_at": datetime.now(UTC).isoformat(timespec="seconds"), "goal": st.goal,
                "task": task.model_dump(mode="json") if task else {}, "profile": prof,
                "findings": [f.model_dump() for f in st.findings if f.severity != "info"][:20],
                "eda_plots": eda_plots, "model_plots": model_plots, "split": split_spec, "pipeline": pipe_steps,
                "decisions": decisions[-80:], "leaderboard": [n.model_dump() for n in lb[:15]], "final": final,
                "holdout": st.holdout_report, "importance": importance, "clustering": st.clustering_result,
                "risks": risks, "repro": {**env_info(), "seed": ctx.seed, "dataset_version": st.dataset_version_id,
                                          "split": st.split_id, "prompt_versions": st.prompt_versions,
                                          "llm_cost_usd": round(st.used.llm_usd, 4)}}
        from aeris import standards

        data["standards"] = [c.model_dump() for c in standards.for_run(ctx.project, st, entries)
                             if c.status != "na"]
        removed: list[str] = []
        if ctx.llm is not None and ctx.llm.available("summarizer"):
            try:
                ctx_obj = {k: data[k] for k in ("task", "final", "holdout", "leaderboard", "clustering", "profile")}
                import json

                from aeris.llm.prompts import data_block

                msgs = [{"role": "system", "content": (
                    "Write a concise executive summary (4-7 sentences) of this AutoML run for a "
                    f"{inp.audience} audience. Use ONLY numbers present in the data. No markdown headings. "
                    "Mention the final model, its holdout performance with uncertainty, key data issues and "
                    "limitations.")},
                        {"role": "user", "content": data_block(json.dumps(ctx_obj, default=str)[:12000])}]
                res = ctx.llm.call("summarizer", msgs, run_id=st.run_id, purpose="report_narrative")
                text, removed = validate_numbers(res.content or "", ctx_obj)
                data["narrative"] = text
            except Exception as e:
                data["narrative"] = None
                removed = [f"narrative unavailable: {type(e).__name__}"]
        rdir = ctx.project.run_dir(st.run_id)
        md_text = render_markdown(data, embed_images=False)
        paths, aids = {}, {}
        if inp.format in ("md", "both"):
            p = rdir / "report.md"
            p.write_text(md_text, encoding="utf-8")
            paths["md"] = str(p)
            aids["md"] = ctx.project.add_artifact("report", p, mime="text/markdown", run_id=st.run_id).id
        if inp.format in ("html", "both"):
            p = rdir / "report.html"
            p.write_text(render_html(render_markdown(data, embed_images=True), f"Aeris report {st.run_id}"),
                         encoding="utf-8")
            paths["html"] = str(p)
            aids["html"] = ctx.project.add_artifact("report", p, mime="text/html", run_id=st.run_id).id
        st.report_artifact_id = aids.get("html") or aids.get("md")
        sections = [line[3:] for line in md_text.splitlines() if line.startswith("## ")]
        return GenerateReportOutput(artifact_ids=aids, paths=paths, removed_unsupported_sentences=removed,
                                    sections=sections)

    def summarize(self, out: GenerateReportOutput) -> str:
        return f"report {list(out.paths)} with {len(out.sections)} sections; removed {len(out.removed_unsupported_sentences)} unsupported sentences"


# ------------------------------------------------------------------------ deploy_model
class DeployModelInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model_version_id: str | None = None
    target: Literal["local_process", "docker_build", "bundle_zip"] = "local_process"
    port: int | None = None
    runtime: Literal["auto", "onnx", "joblib"] = "auto"


class DeployModelOutput(BaseModel):
    deployment_id: str
    target: str
    status: str
    url: str | None
    image_tag: str | None
    path: str
    runtime: str
    notes: list[str]


class DeployModel(Tool):
    name = "deploy_model"
    group = "finalize"
    description = ("Generate a FastAPI inference service (/health, /metadata, /predict, /predict/batch, /metrics) for a "
                   "model version and run it as a local process, build a Docker image, or zip a bundle. Uses ONNX "
                   "runtime when parity passed, otherwise joblib.")
    Input = DeployModelInput
    Output = DeployModelOutput
    allowed_phases = {Phase.FINALIZE, Phase.REPORT, Phase.DONE}
    side_effects = "new_artifact"

    def validate(self, inp: DeployModelInput, ctx: ToolContext) -> None:
        if not (inp.model_version_id or ctx.state.final_model_version_id):
            raise AerisError(ErrorCode.PHASE_NOT_ALLOWED, "no model version", hint="finalize_model first")
        if inp.target == "docker_build":
            from aeris.deploy.service import docker_available

            if not docker_available():
                raise AerisError(ErrorCode.TOOL_DISABLED, "docker is not available", hint="start Docker or use bundle_zip",
                               retryable=False)

    def run(self, inp: DeployModelInput, ctx: ToolContext) -> DeployModelOutput:
        return deploy(ctx, inp)

    def summarize(self, out: DeployModelOutput) -> str:
        return f"{out.deployment_id} {out.target} {out.status} {out.url or out.image_tag or out.path} runtime={out.runtime}"


def deploy(ctx: ToolContext, inp: DeployModelInput) -> DeployModelOutput:
    from aeris.deploy import service as S

    mv = ctx.project.model_version(inp.model_version_id or ctx.state.final_model_version_id)  # type: ignore[arg-type]
    mdir = Path((mv.paths_json or {})["joblib"]).parent
    meta = read_json(mdir / "meta.json") if (mdir / "meta.json").exists() else {}
    onnx_ok = bool((meta.get("onnx") or {}).get("ok")) and (mdir / "model.onnx").exists()
    runtime = inp.runtime if inp.runtime != "auto" else ("onnx" if onnx_ok else "joblib")
    if runtime == "onnx" and not onnx_ok:
        raise AerisError(ErrorCode.GUARDRAIL_VIOLATION, "ONNX model missing or failed parity", hint="use runtime=joblib")
    notes = []
    if (mv.signature_json or {}).get("task_type") == "clustering":
        runtime = "joblib"
    dp_id = new_id("dp")
    out_dir = ctx.project.paths.deployments / dp_id
    S.render_service(mdir, out_dir, mv.signature_json or {}, mv.id, runtime, ctx.project.project.slug)
    url, tag, status, pid, port = None, None, "rendered", None, None
    if inp.target == "local_process":
        port = inp.port or S.free_port(8800)
        proc = S.start_local(out_dir, port, runtime)
        pid = proc.pid
        ok = S.wait_healthy(port, 90)
        status = "running" if ok else "failed"
        url = f"http://127.0.0.1:{port}"
        if not ok:
            log = (out_dir / "server.log").read_text(encoding="utf-8", errors="replace")[-1500:]
            notes.append(f"service did not become healthy; log tail: {log}")
    elif inp.target == "docker_build":
        tag = f"aeris-{ctx.project.project.slug}-{mv.id[-8:]}"
        ok, log = S.docker_build(out_dir, tag)
        status = "built" if ok else "failed"
        if not ok:
            notes.append(log[-1500:])
    else:
        z = S.zip_bundle(out_dir, ctx.project.paths.deployments / f"{dp_id}.zip")
        status = "bundled"
        notes.append(f"bundle: {z}")
    with session_scope(ctx.project.db_path) as s:
        s.add(dbm.Deployment(id=dp_id, project_id=ctx.project.id, model_version_id=mv.id, target=inp.target,
                             status=status, url=url, image_tag=tag, path=str(out_dir), port=port, pid=pid))
    return DeployModelOutput(deployment_id=dp_id, target=inp.target, status=status, url=url, image_tag=tag,
                             path=str(out_dir), runtime=runtime, notes=notes)


TOOLS = [FinalizeModel(), ExportModel(), GenerateReport(), DeployModel()]
