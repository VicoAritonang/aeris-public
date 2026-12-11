"""Compute device detection and per-trial GPU policy (ADR-0011, docs/05 §3b).

Engine code asks this module, never the libraries, whether a trial may use a GPU:

- `detect()` reports what this machine can do (NVIDIA CUDA, AMD ROCm via a ROCm PyTorch build, Apple MPS).
- `plan(family, n_rows, n_features)` decides per trial: GPU only when the family supports it here, the setting
  allows it (`AERIS_DEVICE=auto|cpu|gpu`) and, in `auto`, the data is big enough to amortize the transfer cost.
- `apply(est, family, use_gpu)` sets the library parameters; `gpu_slot()` serializes GPU fits across worker
  processes so parallel trials never fight over GPU memory (other workers keep training on CPU).
- Fitted models are switched back to CPU prediction (`to_cpu`), so bundles and deployments never need a GPU.
"""

from __future__ import annotations

import contextlib
import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

Backend = Literal["cuda", "rocm", "mps", "cpu"]
DL_FAMILIES = {"mlp", "resnet_mlp", "realmlp", "tabm", "ft_transformer"}
GBDT_GPU_FAMILIES = {"xgboost", "catboost", "lightgbm"}
# `auto` thresholds in cells (rows x features): below them CPU is usually as fast (transfer + kernel launch overhead)
GBDT_MIN_CELLS = 2_000_000
DL_MIN_CELLS = 200_000


@dataclass(frozen=True)
class DeviceInfo:
    backend: Backend
    name: str | None
    memory_gb: float | None
    torch_device: str | None  # torch device string for DL families ("cuda" also covers ROCm builds)
    xgboost_gpu: bool
    catboost_gpu: bool
    lightgbm_gpu: bool
    setting: str

    @property
    def gpu(self) -> bool:
        return self.backend != "cpu"

    def as_dict(self) -> dict[str, Any]:
        return {**asdict(self), "gpu": self.gpu, "families": sorted(gpu_families(self))}


def setting() -> str:
    v = (os.environ.get("AERIS_DEVICE") or "auto").strip().lower()
    return v if v in ("auto", "cpu", "gpu") else "auto"


@lru_cache(maxsize=1)
def nvidia_gpu() -> tuple[str, float] | None:
    """(name, memory GB) of the first NVIDIA GPU via nvidia-smi; cheap and does not import torch."""
    if os.environ.get("CUDA_VISIBLE_DEVICES", None) in ("", "-1"):
        return None
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        out = subprocess.run([exe, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=5, check=True).stdout.strip().splitlines()
    except (OSError, subprocess.SubprocessError):
        return None
    if not out:
        return None
    name, _, mem = out[0].partition(",")
    try:
        return name.strip(), round(float(mem) / 1024, 1)
    except ValueError:
        return name.strip(), 0.0


@lru_cache(maxsize=1)
def torch_device() -> tuple[str, Backend, str | None, float | None]:
    """(torch device, backend, name, memory GB). Only imports torch when it is installed."""
    if importlib.util.find_spec("torch") is None:
        return "cpu", "cpu", None, None
    import torch

    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        backend: Backend = "rocm" if getattr(torch.version, "hip", None) else "cuda"
        return "cuda", backend, props.name, round(props.total_memory / 1024**3, 1)
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps", "mps", "Apple MPS", None
    return "cpu", "cpu", None, None


@lru_cache(maxsize=1)
def xgboost_gpu() -> bool:
    if nvidia_gpu() is None or importlib.util.find_spec("xgboost") is None:
        return False
    try:
        import xgboost

        return bool(xgboost.build_info().get("USE_CUDA"))
    except Exception:
        return False


@lru_cache(maxsize=1)
def catboost_gpu() -> bool:
    if nvidia_gpu() is None or importlib.util.find_spec("catboost") is None:
        return False
    try:
        from catboost.utils import get_gpu_device_count

        return get_gpu_device_count() > 0
    except Exception:
        return False


def lightgbm_gpu() -> bool:
    # PyPI wheels are CPU-only (verified 2026-10-30); a custom OpenCL/CUDA build opts in explicitly
    return os.environ.get("AERIS_LIGHTGBM_GPU", "") == "1"


def detect(include_torch: bool = True) -> DeviceInfo:
    nv = nvidia_gpu()
    tdev, tback, tname, tmem = torch_device() if include_torch else ("cpu", "cpu", None, None)
    backend: Backend = tback if tback != "cpu" else ("cuda" if nv else "cpu")
    name = tname or (nv[0] if nv else None)
    mem = tmem or (nv[1] if nv else None)
    return DeviceInfo(backend=backend, name=name, memory_gb=mem, torch_device=tdev if tdev != "cpu" else None,
                      xgboost_gpu=xgboost_gpu(), catboost_gpu=catboost_gpu(), lightgbm_gpu=lightgbm_gpu(),
                      setting=setting())


def gpu_families(info: DeviceInfo) -> set[str]:
    fams = set()
    if info.xgboost_gpu:
        fams.add("xgboost")
    if info.catboost_gpu:
        fams.add("catboost")
    if info.lightgbm_gpu:
        fams.add("lightgbm")
    if info.torch_device:
        fams |= DL_FAMILIES
    return fams


def family_gpu_available(family: str) -> bool:
    if family == "xgboost":
        return xgboost_gpu()
    if family == "catboost":
        return catboost_gpu()
    if family == "lightgbm":
        return lightgbm_gpu()
    if family in DL_FAMILIES:
        return torch_device()[0] != "cpu"
    return False


def plan(family: str, n_rows: int | None, n_features: int | None) -> bool:
    """True when this trial should train on the GPU."""
    mode = setting()
    if mode == "cpu" or (family not in GBDT_GPU_FAMILIES and family not in DL_FAMILIES):
        return False
    if not family_gpu_available(family):
        return False
    if mode == "gpu":
        return True
    cells = (n_rows or 0) * max(1, n_features or 1)
    return cells >= (DL_MIN_CELLS if family in DL_FAMILIES else GBDT_MIN_CELLS)


def gpu_params(family: str) -> dict[str, Any]:
    if family == "xgboost":
        return {"device": "cuda"}
    if family == "catboost":
        return {"task_type": "GPU", "devices": "0"}
    if family == "lightgbm":
        return {"device_type": "gpu"}
    return {}


def apply(est: Any, family: str, use_gpu: bool) -> Any:
    """Set the device on a freshly built estimator (before any wrapper is added)."""
    if family in DL_FAMILIES and hasattr(est, "device"):
        est.set_params(device=torch_device()[0] if use_gpu else "cpu")
    elif use_gpu and family in GBDT_GPU_FAMILIES and hasattr(est, "estimator"):
        est.estimator.set_params(**gpu_params(family))
    return est


def uses_gpu(est: Any) -> bool:
    """Whether a (possibly wrapped) estimator or pipeline is configured to train on a GPU."""
    for obj in _walk(est):
        p = obj.get_params(deep=False) if hasattr(obj, "get_params") else {}
        if p.get("device") in ("cuda", "mps") or p.get("task_type") == "GPU" or p.get("device_type") == "gpu":
            return True
    return False


def to_cpu(est: Any) -> Any:
    """Make every GPU-configured component of a pipeline train/predict on CPU (fallback after a GPU failure)."""
    for obj in _walk(est):
        p = obj.get_params(deep=False) if hasattr(obj, "get_params") else {}
        if p.get("device") in ("cuda", "mps"):
            obj.set_params(device="cpu")
        if p.get("task_type") == "GPU":
            obj.set_params(task_type="CPU", devices=None)
        if p.get("device_type") == "gpu":
            obj.set_params(device_type="cpu")
    return est


def _walk(est: Any) -> Iterator[Any]:
    seen: set[int] = set()
    stack = [est]
    while stack:
        o = stack.pop()
        if o is None or id(o) in seen:
            continue
        seen.add(id(o))
        yield o
        if hasattr(o, "steps"):
            stack += [s for _, s in o.steps]
        for attr in ("estimator", "regressor", "base_estimator"):
            sub = getattr(o, attr, None)
            if sub is not None and hasattr(sub, "get_params"):
                stack.append(sub)


@contextlib.contextmanager
def gpu_slot(enabled: bool = True, timeout_s: float = 900.0) -> Iterator[bool]:
    """Cross-process exclusive GPU lock (one GPU fit at a time). Yields False when the slot was not obtained
    within `timeout_s`; callers then train on CPU instead."""
    if not enabled:
        yield False
        return
    path = Path(tempfile.gettempdir()) / "aeris-gpu-0.lock"
    f = path.open("a+b")
    got = False
    t0 = time.time()
    try:
        while True:
            got = _try_lock(f)
            if got or time.time() - t0 > timeout_s:
                break
            time.sleep(0.2)
        yield got
    finally:
        if got:
            _unlock(f)
        f.close()


def _try_lock(f: Any) -> bool:
    try:
        if sys.platform == "win32":  # a platform check mypy narrows on, unlike os.name
            import msvcrt

            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError:
        return False


def _unlock(f: Any) -> None:
    try:
        if sys.platform == "win32":  # a platform check mypy narrows on, unlike os.name
            import msvcrt

            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(f.fileno(), fcntl.LOCK_UN)
    except OSError:
        pass
