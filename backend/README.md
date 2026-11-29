# Aeris: an autonomous data scientist you can audit

**Aeris** (Autonomous Experimentation, Research, Inference & Science) is a local-first platform where an LLM agent
works like a senior data scientist on top of a deterministic, typed ML engine. Give it a table and a goal in plain
language; it profiles the data, reads the EDA plots, checks for leakage, designs the validation, trains and tunes
23 model families (linear to gradient boosting to tabular deep learning), compares them statistically, explains the
winner, exports ONNX and deploys a FastAPI service. Every step is a typed tool call with a rationale you can inspect,
edit and replay.

```bash
pipx install "aeris-ml[dl]"     # or: uv tool install "aeris-ml[dl]"
aeris serve --open              # web UI on http://127.0.0.1:8765
aeris run my-project --data churn.csv --goal "predict churn; recall matters"
```

- **Professional playbook built in:** a knowledge graph + RAG of data-science practice (validation design, leakage,
  metrics, imbalance, tuning, calibration, fairness, statistics) that the agent consults at every phase.
  Add your team's own playbooks with `aeris knowledge add`.
- **GPU when it pays off:** XGBoost and CatBoost use NVIDIA CUDA automatically on large data; the PyTorch tabular
  models use CUDA or AMD ROCm builds of PyTorch. `AERIS_DEVICE=auto|cpu|gpu`.
- **Works with your LLM:** OpenAI, OpenRouter, Groq, or any OpenAI-compatible local server (Ollama, vLLM). Manual mode
  and an offline planner need no key at all.
- **Honest numbers:** sealed holdout, preprocessing fitted inside CV folds, bootstrap confidence intervals, and
  report numbers that come from data, never from LLM text.

Docker setup, desktop installer (Windows), Colab notebook and the full overview:
https://github.com/VicoAritonang/aeris-public · License: Apache-2.0
