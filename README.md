<p align="center"><img src="frontend/public/logo.png" alt="Aeris" width="120"></p>

<h1 align="center">Aeris</h1>
<p align="center"><b>An autonomous data scientist you can audit.</b><br>
Autonomous Experimentation, Research, Inference &amp; Science</p>

<p align="center">
<a href="LICENSE"><img alt="License: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-blue"></a>
<img alt="Python 3.12+" src="https://img.shields.io/badge/python-3.12%2B-blue">
<a href="#quick-start-docker"><img alt="Docker" src="https://img.shields.io/badge/docker-compose-2496ED"></a>
<img alt="Windows | Linux | macOS" src="https://img.shields.io/badge/os-Windows%20%7C%20Linux%20%7C%20macOS-lightgrey">
<a href="https://colab.research.google.com/github/VicoAritonang/aeris-public/blob/main/notebooks/aeris_colab.ipynb"><img alt="Open in Colab" src="https://colab.research.google.com/assets/colab-badge.svg"></a>
</p>

Give Aeris a table and a goal in plain language ("predict churn; recall matters"). An LLM agent then works like a
senior data scientist on top of a **deterministic, typed ML engine**: it profiles the data, reads the EDA plots,
checks for leakage, designs the validation, cleans and engineers features, trains and tunes 26 model families (linear
models, gradient boosting, tabular deep learning), compares candidates statistically, explains the winner, exports
ONNX and deploys a REST service.

Unlike black-box AutoML, **every step is a typed tool call with a rationale** that you can inspect, edit, approve and
replay. Unlike agents that write free-form code, the numbers in the report always come from the engine, never from
LLM text.

## Why Aeris

- **A professional playbook built in.** A knowledge graph + RAG of data-science practice (about 2,400 practice cards,
  4,600 concepts, 6,000 relations and 1,300 cited passages from scikit-learn, LightGBM, XGBoost, CatBoost,
  imbalanced-learn, Fairlearn, Google's ML guides, the Deep Learning Tuning Playbook and Wikipedia). The agent sees
  the practices that apply to *your* data at every phase (imbalance, grouped rows, time order, leakage risk, ...)
  and can look up more. Add your team's own playbooks with one command.
- **Honest numbers.** A sealed holdout opened once, preprocessing fitted inside each CV fold, bootstrap confidence
  intervals, corrected resampled t-tests and an Occam rule among tied models.
- **GPU when it pays off.** XGBoost and CatBoost use NVIDIA CUDA automatically on large data; the PyTorch tabular
  models use CUDA or AMD ROCm builds of PyTorch. One GPU fit at a time, CPU fallback, and models that never need a
  GPU to serve. Rust kernels make profiling and evaluation up to 25x faster on CPU.
- **Your LLM, or none.** OpenAI, OpenRouter, Groq or any OpenAI-compatible local server (Ollama, vLLM, LM Studio).
  The `auto` preset picks whatever key you have. Manual mode and an offline heuristic planner need no key.
- **Three ways to work.** `auto` (hands off, with budgets), `copilot` (approve or edit each step) and `manual`
  (call the tools yourself from the UI, CLI or API).
- **From data to deployment.** Model cards, ONNX with a parity check, a generated FastAPI service, Docker builds and
  drift monitoring (PSI/KS).
- **Made to be changed.** Apache-2.0, plugin entry points for model families and preprocessing steps, editable agent
  prompts, user knowledge bases.

## Quick start (Docker)

The fastest way to run AERIS on your own machine. You need [Docker](https://docs.docker.com/get-docker/) (Docker
Desktop on Windows/macOS) and about 8 GB of free disk for the image.

```bash
git clone https://github.com/VicoAritonang/aeris-public.git
cd aeris-public
cp .env.example .env        # set AERIS_API_TOKEN to any long random string; add an LLM key if you have one
docker compose up -d        # the first start builds the image (about 10 minutes)
```

Open **http://localhost:8765/?token=YOUR_AERIS_API_TOKEN** once; the browser remembers the token (you can also paste
it under Settings → API token). Then create a project, upload a CSV/Parquet/Excel file or use the built-in Iris
demo, and start a run.

| Task | Command |
|---|---|
| Logs | `docker compose logs -f` |
| Stop / start | `docker compose stop` / `docker compose start` |
| Upgrade | `git pull && docker compose up -d --build` (your workspace stays in the `aeris-data` volume) |
| CLI inside the container | `docker compose exec aeris uv run --no-sync aeris doctor` |
| Back up the workspace | `docker run --rm -v aeris-public_aeris-data:/data -v "$PWD":/out alpine tar czf /out/aeris-data.tgz -C /data .` |
| NVIDIA GPU | uncomment the `deploy:` block in `docker-compose.yml` (needs the NVIDIA Container Toolkit) |

No LLM key? Set `AERIS_LLM_PRESET=offline` in `.env` to use the built-in heuristic planner, or use manual mode.
The port is bound to `127.0.0.1` only; every API call needs the token. Before exposing it to a network, put it behind
HTTPS (a reverse proxy) and keep the token secret.

## Windows app

A desktop app with everything bundled: no Python, no Docker, no terminal.

1. Download `Aeris_x.y.z_x64-setup.exe` from the [latest release](https://github.com/VicoAritonang/aeris-public/releases/latest)
   (about 400 MB).
2. Run it. It installs for your user only, so it needs no administrator rights. The installer is not code-signed yet,
   so Windows SmartScreen shows "Windows protected your PC": click **More info → Run anyway**.
3. Start **Aeris** from the Start menu. The first start takes a few seconds longer; the window then
   opens the same web UI as the other editions.

| | |
|---|---|
| Your data | projects, runs, models and reports live in `%USERPROFILE%eris-workspace` (menu: Open workspace folder). Set the `AERIS_WORKSPACE` environment variable to use another folder |
| LLM key | optional. Set it as a user environment variable, e.g. `setx OPENAI_API_KEY "sk-..."` in a terminal (or `GROQ_API_KEY` for the free tier, `OPENROUTER_API_KEY`), then restart the app. Settings → LLM providers shows whether a key is found. Without a key, use manual mode or the offline planner |
| Network | the engine listens on `127.0.0.1` only and stops when you close the app |
| GPU | the bundled PyTorch is the CPU build; for GPU deep learning use the Python package or Docker |
| Upgrade | install the newer release over the old one; your workspace is kept |
| Uninstall | Settings → Apps → Installed apps → Aeris. The workspace folder is left in place |

## Other ways to install

| You are... | Use |
|---|---|
| A data scientist / developer | `pipx install "aeris-ml[dl]"` ([PyPI](https://pypi.org/project/aeris-ml/)) or from source (below), then `aeris serve --open` |
| On Windows and prefer an app | the [Windows app](#windows-app) installer |
| On a server | `docker run -p 8765:8765 -v aeris-data:/data -e AERIS_API_TOKEN=change-me -e OPENAI_API_KEY=... ghcr.io/vicoaritonang/aeris-public` |
| Without a GPU at home | the [Colab notebook](notebooks/aeris_colab.ipynb) (free T4 GPU) |

Add an LLM key to the environment or a `.env` file (`OPENAI_API_KEY`, `OPENROUTER_API_KEY` or `GROQ_API_KEY`). Then:

```bash
aeris doctor                                                  # libraries, GPU, Rust kernels, knowledge base, LLM keys
aeris run churn --data churn.csv --goal "predict churn; recall matters" --max-usd 1
aeris run demo --builtin titanic --goal "predict survival" --preset offline   # no LLM, no cost
aeris knowledge search "validation when customers repeat across rows" --cards
aeris serve --open                                            # web UI + API on http://127.0.0.1:8765 (API docs at /api/docs)
```

### GPU acceleration
| Hardware | What is accelerated | What you need |
|---|---|---|
| NVIDIA | XGBoost, CatBoost (and PyTorch models with a CUDA build) | an NVIDIA driver; for deep learning `pip install torch --index-url https://download.pytorch.org/whl/cu128` |
| AMD Radeon RX 7000/9000, Ryzen AI 300/Max | PyTorch tabular models | a ROCm build of PyTorch (AMD preview on Windows, stable on Linux) |
| Apple Silicon | PyTorch tabular models (MPS) | nothing extra |
| CPU only | everything, multi-process, Rust kernels | `pip install "aeris-ml[dl,native]"` builds the kernels when Rust is installed |

`AERIS_DEVICE=auto` (default) uses the GPU only for large data, where it is faster; `gpu` forces it and `cpu`
disables it. Models trained on a GPU are saved portably and serve on CPU.

## From source

```bash
git clone https://github.com/VicoAritonang/aeris-public && cd aeris-public
cd frontend && pnpm install && pnpm build     # builds the web UI into backend/aeris/web/static
cd ../backend && uv sync --extra dl           # add --extra native with a Rust toolchain
uv run aeris serve --open
cd ../frontend && pnpm dev                    # optional: UI development with hot reload on :5173
```
Windows shortcut: `.\start.ps1` installs the environment on first run, starts the server and opens the browser.

## The run notebook

A run is a live notebook, not a chat. The agent writes it cell by cell (one typed tool call per cell, with its
rationale, input and a rich output: profile tables, plots, leakage scores, CV scores with error bars, holdout
scores with 95% CIs, feature importance) in sections that follow CRISP-DM. It also drives the workspace: the
notebook follows its cursor, and it opens the side panel (data, plots, findings, pipeline, models, quality,
report) that shows what it just produced. Scroll and you take over; one click follows it again.

- **Assisted mode (default in the wizard).** The agent does the routine, standardized work on its own and stops for
  your sign-off at three checkpoints: problem framing, data readiness, and model selection (before the single-use
  holdout is opened). Each gate shows the evidence and the checklist for the phase; sign off, pick another model,
  or request changes with a comment the agent must address.
- **Quality checklist.** Every run is scored, from its record and never from LLM text, against published practice:
  CRISP-DM, Google's ML Test Score, Model Cards, Datasheets for Datasets, leakage auditing and human oversight. It
  appears beside the notebook, in each gate and as a section of the report. It is a checklist, not a certification.
- **Work alongside the agent.** Instruct it, ask about a decision, add a markdown note, or pause it and run a tool
  cell yourself (re-run any cell with edited input). Download the run as an `.ipynb` that replays every step.
- **Model allowlist.** `AERIS_MODEL_ALLOWLIST=openai:gpt-4o-mini,openrouter:typesafe/jev*` restricts every request
  (chat, embeddings, Jev decisions) to those models; `AERIS_LLM_PRESET=mini` routes all roles to gpt-4o-mini with
  the Jev router as fallback.

## How a run works

`UNDERSTAND → EDA → PREPARE → BASELINE → SEARCH → REFINE → FINALIZE → REPORT`. A planner LLM picks typed tool calls,
an executor validates and runs them in worker processes, a critic LLM reviews every phase transition against the
evidence and the PLAYBOOK, and a vision model reads the EDA plots. Phase exit criteria, budgets and guardrails (no
holdout access before FINALIZE, fold-safe preprocessing, leakage checks) are enforced by the engine, not by prompts.

## Status

| Area | State |
|---|---|
| Engine (profiling, 16 EDA plots, cleaning, leakage checks, splits, prep compiler, 26 model families incl. PyTorch tabular DL, CV/HPO/ensembles/clustering, evaluation, SHAP, ONNX export with parity) | done, tested |
| Agent (33 typed tools, planner/critic/vision, offline heuristic planner, budgets, copilot approvals, journal, resume, replay) | done; live OpenAI run on Iris: holdout F1 1.0 for $0.34; Titanic: detected and dropped the leaky `alive` column, holdout ROC-AUC 0.839 |
| Knowledge graph + RAG | done: PLAYBOOK context, `consult_knowledge`, Knowledge page, `aeris knowledge` CLI, user knowledge bases |
| GPU acceleration | done: per-trial device plan, GPU slot, CPU fallback, portable models |
| Jev System-1 | done, opt-in: semantic column audit, text/category → numeric features, zero-shot baseline + label-noise suspects + teacher prior, fold-safe generate→verify minority augmentation |
| Rust kernels | done, optional: profiling 200k×40 56 s → 2 s, holdout CIs 16 s → 2 s |
| Deploy (FastAPI service, local/Docker/zip, model card, drift) | done |
| Web UI, REST + WebSocket API, CLI | done; Playwright e2e green |
| Desktop (Tauri v2 + PyInstaller sidecar, NSIS installer) | done |
| Tests | backend `uv run pytest` (105 offline tests + `-m live`), frontend `pnpm test`, `pnpm e2e` |

## Editions

AERIS follows an open-core model, like n8n or Zep.

| | Community Edition (this repository) | AERIS Cloud |
|---|---|---|
| Status | available | planned, not available yet |
| License | Apache-2.0, free for any use | hosted service, terms announced at launch |
| Runs on | your machine or server (Docker, pip, Windows app, Colab) | managed hosting |
| Features | everything in the current version: agent, engine, knowledge base, web UI, CLI, REST API, deployment | the same engine plus team workspaces, managed compute and hosted endpoints |

The Community Edition is not a demo: it is the full product, and code released here stays available under Apache-2.0.

## Privacy

Your data stays on your machine. In auto/copilot mode the agent sends compact profiles (column names, statistics, a
few category values) and EDA plot images to the LLM provider you configured; use `--preset offline` or a local model
when that is not acceptable. The opt-in Jev tools (`--allow-jev`) send row values to OpenRouter/TypeSafe. Keys are never logged or shown in the UI.

## Feedback and security

Bugs and ideas: [GitHub issues](https://github.com/VicoAritonang/aeris-public/issues). Please report security problems
privately through [a security advisory](https://github.com/VicoAritonang/aeris-public/security/advisories/new), not in
a public issue.

## License

Apache License 2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE). Knowledge-base passages keep the licenses of their
sources (BSD/MIT/Apache/CC BY/CC BY-SA), listed in NOTICE. As section 6 of the license says, it does not grant rights
to the AERIS name or logo beyond describing where the software comes from.
