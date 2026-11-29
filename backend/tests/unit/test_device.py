"""GPU device policy (ADR-0011): planning, parameter application, CPU fallback and the cross-process GPU slot."""

from __future__ import annotations

import threading

import numpy as np
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from aeris.core import device


@pytest.fixture()
def fake_gpu(monkeypatch):
    monkeypatch.setattr(device, "family_gpu_available", lambda family: family in ("xgboost", "catboost", "mlp"))
    monkeypatch.delenv("AERIS_DEVICE", raising=False)


def test_plan_respects_setting_and_size(fake_gpu, monkeypatch):
    assert not device.plan("xgboost", 1000, 10)  # auto: too small for the GPU to pay off
    assert device.plan("xgboost", 100_000, 40)
    assert device.plan("mlp", 10_000, 30)  # DL threshold is lower
    assert not device.plan("lightgbm", 10**6, 100)  # not GPU-capable here
    assert not device.plan("random_forest", 10**6, 100)
    monkeypatch.setenv("AERIS_DEVICE", "gpu")
    assert device.plan("xgboost", 100, 4)
    monkeypatch.setenv("AERIS_DEVICE", "cpu")
    assert not device.plan("xgboost", 10**7, 100)


def test_build_estimator_applies_gpu_params(fake_gpu, monkeypatch):
    from aeris.models.build import build_estimator

    monkeypatch.setenv("AERIS_DEVICE", "gpu")
    est, used = build_estimator("xgboost", "binary", {}, 0, 2, n_rows=100, n_features=4)
    assert est.estimator.get_params()["device"] == "cuda" and "device" not in used
    assert device.uses_gpu(Pipeline([("s", StandardScaler()), ("m", est)]))
    cat, _ = build_estimator("catboost", "regression", {}, 0, None, n_rows=100, n_features=4)
    assert cat.estimator.get_params()["task_type"] == "GPU"
    device.to_cpu(cat)
    assert cat.estimator.get_params()["task_type"] == "CPU" and not device.uses_gpu(cat)
    monkeypatch.setenv("AERIS_DEVICE", "cpu")
    est2, _ = build_estimator("xgboost", "binary", {}, 0, 2, n_rows=10**6, n_features=100)
    assert est2.estimator.get_params().get("device") in (None, "cpu")


def test_dl_device_is_explicit(fake_gpu, monkeypatch):
    pytest.importorskip("torch")
    from aeris.models.build import build_estimator
    from aeris.models.dl.base import _device

    est, _ = build_estimator("mlp", "binary", {}, 0, 2, n_rows=100, n_features=4)
    assert est.get_params()["device"] == "cpu"  # small data in auto mode: never grab the GPU implicitly
    import torch

    if not torch.cuda.is_available():
        assert str(_device("cuda")) == "cpu"  # GPU-trained model loaded on a CPU-only machine


class _FlakyGPU(BaseEstimator, ClassifierMixin):
    """Raises when asked to train on the GPU, like an out-of-memory error."""

    def __init__(self, device="cuda"):
        self.device = device

    def fit(self, X, y):
        if self.device == "cuda":
            raise RuntimeError("CUDA out of memory")
        self.classes_ = np.unique(y)
        return self

    def predict(self, X):
        return np.zeros(len(X), dtype=int)


def test_fit_on_device_falls_back_to_cpu():
    from aeris.train.cv_runner import _fit_on_device

    pipe = Pipeline([("m", _FlakyGPU())])
    flags: list[str] = []
    _fit_on_device(pipe, np.zeros((10, 2)), np.array([0, 1] * 5), flags)
    assert flags == ["gpu_fallback"] and pipe.steps[-1][1].device == "cpu"
    flags2: list[str] = []
    _fit_on_device(Pipeline([("m", _FlakyGPU(device="cpu"))]), np.zeros((4, 2)), np.array([0, 1, 0, 1]), flags2)
    assert flags2 == []


def test_gpu_slot_is_exclusive():
    held, release = threading.Event(), threading.Event()

    def holder():
        with device.gpu_slot() as got:
            assert got
            held.set()
            release.wait(5)

    t = threading.Thread(target=holder)
    t.start()
    held.wait(5)
    with device.gpu_slot(timeout_s=0.3) as got2:
        assert got2 is False
    release.set()
    t.join()
    with device.gpu_slot(timeout_s=2) as got3:
        assert got3 is True
    with device.gpu_slot(enabled=False) as got4:
        assert got4 is False


def test_detect_reports_cpu_machine(monkeypatch):
    monkeypatch.setenv("AERIS_DEVICE", "auto")
    info = device.detect(include_torch=False)
    d = info.as_dict()
    assert set(d) >= {"backend", "gpu", "families", "setting"} and d["setting"] == "auto"
    assert info.lightgbm_gpu is False  # PyPI wheels are CPU-only unless AERIS_LIGHTGBM_GPU=1
