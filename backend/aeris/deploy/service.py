"""Render the serving app, run it as a local process, build Docker images, zip bundles (docs/10 §2)."""

from __future__ import annotations

import json
import keyword
import os
import shutil
import socket
import subprocess
import sys
import time
import zipfile
from datetime import UTC, datetime
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined

TEMPLATE_DIR = Path(__file__).parent / "serving_template"
AERIS_PKG = Path(__file__).resolve().parents[1]

ONNX_REQS = ["fastapi>=0.115", "uvicorn[standard]>=0.32", "pydantic>=2.9", "numpy>=2.1", "pandas>=2.2",
             "onnxruntime>=1.20", "python-multipart>=0.0.12", "pyarrow>=18"]


def _joblib_reqs() -> list[str]:
    from importlib.metadata import version

    pins = []
    for pkg in ("scikit-learn", "imbalanced-learn", "lightgbm", "xgboost", "catboost", "numpy", "pandas", "scipy",
                "joblib", "pyarrow", "fastapi", "uvicorn", "pydantic", "python-multipart", "polars", "torch"):
        try:
            pins.append(f"{pkg}=={version(pkg)}")
        except Exception:
            continue
    return pins


def _ident(name: str) -> str:
    s = name if name.isidentifier() else "f_" + "".join(ch if ch.isalnum() else "_" for ch in name)
    if keyword.iskeyword(s) or s.startswith("model_") or s in ("json", "dict", "copy", "schema", "construct", "validate"):
        s = f"f_{s}"
    return s


def render_service(model_dir: Path, out_dir: Path, signature: dict, model_version_id: str, runtime: str,
                   project_slug: str) -> Path:
    env = Environment(loader=FileSystemLoader(str(TEMPLATE_DIR)), undefined=StrictUndefined, keep_trailing_newline=True)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    (out_dir / "app" / "model").mkdir(parents=True)
    feats = []
    example = {}
    for f in signature["features"]:
        if f["dtype"] == "number":
            pytype = "float | None"
        else:
            pytype = "str | None"
        feats.append({"name": f["name"], "ident": _ident(f["name"]), "pytype": pytype,
                      "default": "None" if f.get("nullable") or True else "...",
                      "description": (f"one of {f['categories'][:10]}" if f.get("categories") else
                                      f"range [{f.get('min')}, {f.get('max')}]").replace('"', "'")})
        example[f["name"]] = f.get("example")
    image_tag = f"aeris-{project_slug}-{model_version_id[-8:]}"
    ctx = {"model_version_id": model_version_id, "family": signature.get("family"), "task_type": signature["task_type"],
           "runtime": runtime, "features": feats, "target": signature.get("target"), "image_tag": image_tag,
           "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
           "example_json": json.dumps({"instances": [example]}).replace("'", "\\u0027")}
    (out_dir / "app" / "__init__.py").write_text("", encoding="utf-8")
    (out_dir / "app" / "main.py").write_text(env.get_template("main.py.j2").render(**ctx), encoding="utf-8")
    (out_dir / "app" / "schemas.py").write_text(env.get_template("schemas.py.j2").render(**ctx), encoding="utf-8")
    (out_dir / "Dockerfile").write_text(env.get_template("Dockerfile.j2").render(**ctx), encoding="utf-8")
    (out_dir / "README.md").write_text(env.get_template("README.md.j2").render(**ctx), encoding="utf-8")
    (out_dir / ".dockerignore").write_text("prediction_log.jsonl\nfeedback.jsonl\n__pycache__\n", encoding="utf-8")
    for fn in ("signature.json", "drift_baseline.json", "model_card.md"):
        if (model_dir / fn).exists():
            shutil.copy2(model_dir / fn, out_dir / "app" / "model" / fn)
    if runtime == "onnx":
        shutil.copy2(model_dir / "model.onnx", out_dir / "app" / "model" / "model.onnx")
        reqs = ONNX_REQS
    else:
        shutil.copy2(model_dir / "model.joblib", out_dir / "app" / "model" / "model.joblib")
        reqs = _joblib_reqs()
        vendor = out_dir / "vendor" / "aeris"
        shutil.copytree(AERIS_PKG, vendor, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "web", "builtin",
                                                                        "serving_template"))
    (out_dir / "requirements.txt").write_text("\n".join(reqs) + "\n", encoding="utf-8")
    return out_dir


def free_port(start: int = 8800) -> int:
    for p in range(start, start + 200):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", p)) != 0:
                return p
    raise RuntimeError("no free port")


def start_local(service_dir: Path, port: int, runtime: str) -> subprocess.Popen:
    env = dict(os.environ)
    env["AERIS_RUNTIME"] = runtime
    paths = [str(service_dir)]
    if runtime == "joblib":
        paths.insert(0, str(service_dir / "vendor"))
    env["PYTHONPATH"] = os.pathsep.join(paths)
    log = (service_dir / "server.log").open("ab")
    flags = subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform == "win32" else 0  # type: ignore[attr-defined]
    if getattr(sys, "frozen", False):
        # desktop build: sys.executable is the bundled aeris engine, not a Python interpreter
        cmd = [sys.executable, "serve-model", str(service_dir), "--port", str(port)]
    else:
        cmd = [sys.executable, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", str(port)]
    proc = subprocess.Popen(cmd, cwd=str(service_dir), env=env, stdout=log, stderr=subprocess.STDOUT, creationflags=flags)
    return proc


def wait_healthy(port: int, timeout_s: float = 60) -> bool:
    import httpx

    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            r = httpx.get(f"http://127.0.0.1:{port}/health", timeout=2)
            if r.status_code == 200:
                return True
        except Exception:
            pass
        time.sleep(0.5)
    return False


def stop_pid(pid: int) -> None:
    try:
        if sys.platform == "win32":
            subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True, check=False)
        else:
            os.kill(pid, 15)
    except Exception:
        pass


def docker_available() -> bool:
    try:
        return subprocess.run(["docker", "info"], capture_output=True, timeout=20).returncode == 0
    except Exception:
        return False


def docker_build(service_dir: Path, tag: str) -> tuple[bool, str]:
    r = subprocess.run(["docker", "build", "-t", tag, "."], cwd=str(service_dir), capture_output=True, text=True,
                       timeout=1800)
    return r.returncode == 0, (r.stdout + r.stderr)[-4000:]


def zip_bundle(service_dir: Path, dest: Path) -> Path:
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as z:
        for p in service_dir.rglob("*"):
            if p.is_file() and p.name not in ("server.log", "prediction_log.jsonl") and "__pycache__" not in p.parts:
                z.write(p, p.relative_to(service_dir))
    return dest
