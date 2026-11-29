"""ContextBuilder: rebuild the planner/critic prompt from structured state every step (docs/06 §5)."""

from __future__ import annotations

import json

from aeris.agent.search_tree import families_in_top, uct_scores
from aeris.core.journal import Journal
from aeris.core.phases import PHASE_GOALS, missing_criteria
from aeris.core.state import RunState
from aeris.core.types import Phase, metric_direction
from aeris.llm.prompts import data_block, sanitize
from aeris.services.context import ProjectCtx


def _tok(s: str) -> int:
    return len(s) // 4


def run_signals(project: ProjectCtx, st: RunState) -> set[str]:
    """Taxonomy conditions that hold for this run (ADR-0010): task/state signals plus profile signals."""
    from aeris.knowledge.signals import gpu_signal, profile_signals, state_signals

    sig = state_signals(st) | gpu_signal()
    if st.profile_artifact_id:
        try:
            from aeris.data.profile import DatasetProfile

            prof = DatasetProfile.model_validate(project.load_json_artifact(st.profile_artifact_id))
            sig |= profile_signals(prof, st.task.target if st.task else None)
        except Exception:
            pass
    return sig


class ContextBuilder:
    def __init__(self, project: ProjectCtx, state: RunState, journal: Journal, max_tokens: int = 24000):
        self.project = project
        self.st = state
        self.journal = journal
        self.max_tokens = max_tokens

    def task_card(self) -> str:
        st = self.st
        b, u = st.budgets, st.used
        lines = [f"GOAL (user): {data_block(st.goal)}", f"Mode: {st.mode}. Phase: {st.phase}."]
        if st.task:
            t = st.task
            lines.append(f"Task: {t.task_type}; target={t.target}; primary_metric={t.primary_metric}; "
                         f"classes={t.classes}; time_column={t.time_column}; group_column={t.group_column}; "
                         f"evaluation_only_label={t.evaluation_only_label}; n_clusters={t.n_clusters}")
        else:
            lines.append("Task: NOT DEFINED (call set_task)")
        lines.append(f"Budgets used: trials {u.trials}/{b.max_trials}, LLM ${u.llm_usd:.3f}/${b.max_llm_usd}, "
                     f"wall {u.wall_minutes:.1f}/{b.max_wall_minutes} min, tool errors {u.tool_errors}/{b.max_tool_errors}, "
                     f"rounds without improvement {u.rounds_without_improvement}/{b.patience}")
        reqs = [r for r in st.critic_requirements if r.get("phase") == str(st.phase)]
        if reqs:
            lines.append("CRITIC REQUIRES before the next advance_phase (drop it if the journal shows it is already done): "
                         + data_block("\n".join(f"{r['tool']} {r['input_json']} because {r['rationale']}" for r in reqs)))
        if st.user_directives:
            lines.append("USER DIRECTIVES (priority over defaults): " + data_block("\n".join(st.user_directives[-5:])))
        lines.append(f"Allowed: deep_learning={st.allow.get('deep_learning', True)}, tabpfn={st.allow.get('tabpfn', False)}, "
                     f"run_python={st.allow.get('run_python', False)}, jev={st.allow.get('jev', False)}")
        return "\n".join(lines)

    def data_card(self) -> str:
        st = self.st
        if not st.dataset_version_id:
            return "DATA: none loaded."
        row = self.project.dataset_row(st.dataset_version_id)
        out = [f"DATA: dataset_version={row.id} ({row.n_rows} rows x {row.n_cols} cols)"]
        if st.profile_artifact_id:
            from aeris.data.profile import DatasetProfile, compact_profile

            p = compact_profile(DatasetProfile.model_validate(self.project.load_json_artifact(st.profile_artifact_id)))
            cols = []
            for c in p["columns"]:
                name = sanitize(c["name"], 48)
                extra = ""
                if "mean" in c:
                    extra = f" mean={c['mean']} std={c['std']} skew={c['skew']} out_iqr={c['outliers_iqr']}"
                elif "top" in c:
                    extra = " top=" + ",".join(f"{sanitize(str(v), 20)}:{n}" for v, n in c["top"][:4])
                cols.append(f"- {name}: {c['type']}, missing {c['missing_pct']}%, unique {c['unique']}{extra}")
            out.append(data_block("\n".join(cols)))
            out.append(f"duplicates={p['duplicate_rows']}, conflicting_duplicates={p['conflicting_duplicates']}, "
                       f"ordered={p['ordering']['ordered']} ({sanitize(p['ordering'].get('detail', ''), 200)}), "
                       f"suspected_ids={p['suspected_ids']}")
            if p.get("target"):
                out.append("target: " + json.dumps({k: v for k, v in p["target"].items() if k != "numeric"})[:500])
            if p.get("mutual_info"):
                out.append("mutual information with target: " + ", ".join(f"{m['feature']}={m['score']}" for m in p["mutual_info"][:8]))
            if p.get("top_correlations"):
                out.append("top |r|: " + ", ".join(f"{x['a']}~{x['b']}={x['value']}" for x in p["top_correlations"][:5]))
        else:
            cols = [s["name"] for s in (row.columns_json or [])]
            out.append("columns: " + data_block(", ".join(sanitize(c, 40) for c in cols[:80])))
        if st.findings:
            out.append("FINDINGS:")
            for f in st.findings[:25]:
                out.append(f"- [{f.severity}/{f.status}] {f.id}: {sanitize(f.statement, 220)}")
        if st.leakage_verdict:
            out.append(f"leakage verdict: {st.leakage_verdict}")
        return "\n".join(out)

    def pipeline_card(self) -> str:
        st = self.st
        parts = []
        if st.split_id:
            sp = self.project.split_row(st.split_id).spec_json or {}
            parts.append(f"SPLIT {st.split_id}: holdout={sp.get('holdout_strategy')} {sp.get('holdout_fraction')}, "
                         f"cv={sp.get('cv_strategy')} x{sp.get('cv_folds')}{' x' + str(sp.get('cv_repeats')) if sp.get('cv_repeats') else ''}, "
                         f"shuffle={sp.get('shuffle')} (holdout sealed until FINALIZE)")
        if st.current_pipeline_id:
            from aeris.prep.steps import PrepStep, step_summary

            row = self.project.pipeline(st.current_pipeline_id)
            steps = [step_summary(PrepStep.model_validate(s)) for s in row.steps_json or []]
            parts.append(f"PIPELINE {row.id} v{row.version}: " + (" | ".join(f"[{i}] {s}" for i, s in enumerate(steps))
                                                                   or "(empty; compiler auto-inserts impute/encode/scale)"))
        return "\n".join(parts) or "SPLIT/PIPELINE: none yet."

    def leaderboard_card(self, k: int = 10) -> str:
        st = self.st
        if not st.search_tree or not st.task:
            return "LEADERBOARD: no trials yet."
        m = st.task.primary_metric
        d = metric_direction(m)
        ok = sorted(st.ok_nodes(), key=lambda n: -d * (n.cv_mean or 0))
        lines = [f"LEADERBOARD ({m}, CV mean±std; train score = overfit gap):"]
        for n in ok[:k]:
            p = {kk: (round(v, 4) if isinstance(v, float) else v) for kk, v in list(n.params.items())[:6]} if n.params else {}
            if n.is_ensemble:
                p = {"members": [x.get("family") for x in n.params.get("members", [])], "method": n.params.get("method")}
            lines.append(f"- {n.trial_id} {n.family} {m}={n.cv_mean:.4f}±{(n.cv_std or 0):.4f}"
                         + (f" train={n.train_score:.4f}" if n.train_score is not None else "")
                         + f" fit={n.fit_time_s or 0:.1f}s flags={n.flags} op={n.operator} params={json.dumps(p)[:160]}")
        failed = [n for n in st.search_tree if n.status != "ok"][-5:]
        if failed:
            lines.append("Recent failed trials:")
            for n in failed:
                tr = self.project.trial(n.trial_id)
                e = (tr.extra_json or {}).get("error") or {}
                lines.append(f"- {n.trial_id} {n.family} {n.status}: {e.get('code')} {str(e.get('message'))[:120]} hint={e.get('hint')}")
        if st.phase in (Phase.SEARCH, Phase.REFINE):
            sc = uct_scores(st)[:3]
            if sc:
                lines.append("UCT suggests expanding: " + ", ".join(f"{n.trial_id} ({n.family}, score {s:.2f})" for n, s in sc))
            lines.append(f"Families in top-5: {sorted(families_in_top(st))}")
        if st.dummy_score is not None:
            lines.append(f"dummy baseline {m}={st.dummy_score:.4f}")
        return "\n".join(lines)

    def journal_tail(self, n: int = 12) -> str:
        entries = self.journal.entries()
        if not entries:
            return "JOURNAL: empty."
        lines = ["JOURNAL (most recent last):"]
        for e in entries[-n * 2:]:
            if e.kind == "tool_call":
                lines.append(f"#{e.seq} {e.actor} called {e.tool}" + (f" because: {sanitize(e.rationale, 160)}" if e.rationale else ""))
            elif e.kind == "tool_result":
                if e.ok:
                    lines.append(f"#{e.seq}   -> ok: {sanitize(e.output_summary or '', 420)}")
                else:
                    er = e.error or {}
                    lines.append(f"#{e.seq}   -> ERROR {er.get('code')}: {sanitize(er.get('message', ''), 200)}; hint: {sanitize(str(er.get('hint')), 260)}")
            elif e.kind in ("review", "phase_change", "note", "decision", "message"):
                lines.append(f"#{e.seq} {e.actor} {e.kind}: {sanitize(e.text or '', 400)}")
        return "\n".join(lines[-(n * 2 + 1):])

    def phase_card(self) -> str:
        st = self.st
        miss = missing_criteria(st)
        return (f"PHASE {st.phase}: {PHASE_GOALS.get(st.phase, '')}\n"
                f"Exit criteria still missing: {miss or 'none (you may advance_phase)'}")

    def knowledge_card(self) -> str:
        """PLAYBOOK: practice cards whose conditions hold for this run and phase (deterministic, no LLM call)."""
        cfg = self.project.config.agent
        if not cfg.knowledge or cfg.knowledge_cards <= 0:
            return ""
        try:
            from aeris.knowledge.store import get_kb

            kb = get_kb(self.project.app.workspace.root)
        except Exception:
            return ""
        if not kb.cards:
            return ""
        sig = run_signals(self.project, self.st)
        query = f"{self.st.goal} {PHASE_GOALS.get(self.st.phase, '')}"
        cards = kb.for_context(str(self.st.phase), sig, k=cfg.knowledge_cards, query=query)
        if not cards:
            return ""
        lines = [f"PLAYBOOK (professional practice for {self.st.phase}; signals: {', '.join(sorted(sig)) or 'none'}; "
                 "apply when relevant, cite card ids in rationale, call consult_knowledge for more):"]
        lines += [f"- [{c.id}] ({c.severity}) {c.title}: {c.guidance}" for c in cards]
        return "\n".join(lines)

    def planner_user_message(self) -> str:
        parts = [self.task_card(), self.data_card(), self.pipeline_card(), self.leaderboard_card()]
        if self.st.story_so_far:
            parts.append("STORY SO FAR: " + self.st.story_so_far)
        playbook = self.knowledge_card()
        parts += [self.journal_tail(), self.phase_card()]
        if playbook:
            parts.append(playbook)
        text = "\n\n".join(parts)
        # truncate in reverse priority: playbook first, then journal tail, then leaderboard depth
        if _tok(text) > self.max_tokens and playbook:
            parts.pop()
            text = "\n\n".join(parts)
        if _tok(text) > self.max_tokens:
            parts[-2] = self.journal_tail(5)
            parts[3] = self.leaderboard_card(5)
            text = "\n\n".join(parts)
        if _tok(text) > self.max_tokens:
            text = text[: self.max_tokens * 4]
        return text
