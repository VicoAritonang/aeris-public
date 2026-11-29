"""sklearn-compatible PyTorch tabular estimator (docs/05 §3)."""

from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.model_selection import train_test_split


def _device(pref: str = "auto"):
    import torch

    if pref == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")  # a GPU-trained model loaded on a CPU-only machine
    if pref == "mps" and not (getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()):
        return torch.device("cpu")
    if pref != "auto":
        return torch.device(pref)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class TorchTabularEstimator(BaseEstimator):
    def __init__(self, arch: str = "mlp", arch_params: dict | None = None, lr: float = 1e-3,
                 weight_decay: float = 1e-5, batch_size: int | None = None, max_epochs: int = 200,
                 patience: int = 16, label_smoothing: float = 0.0, is_classifier: bool = True,
                 random_state: int = 42, device: str = "auto", threads: int = 1, max_time_s: float | None = None,
                 balanced: bool = False):
        self.arch = arch
        self.arch_params = arch_params
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.label_smoothing = label_smoothing
        self.is_classifier = is_classifier
        self.random_state = random_state
        self.device = device
        self.threads = threads
        self.max_time_s = max_time_s
        self.balanced = balanced

    # ----------------------------------------------------------------- build
    def _build(self, d_in: int, d_out: int):
        from aeris.models.dl import nets

        ap = dict(self.arch_params or {})
        cls = {"mlp": nets.MLP, "resnet_mlp": nets.ResNetMLP, "realmlp": nets.RealMLP, "tabm": nets.TabM,
               "ft_transformer": nets.FTTransformer}[self.arch]
        return cls(d_in, d_out, **ap)

    def fit(self, X, y):
        import time

        import torch
        from torch import nn

        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)
        torch.set_num_threads(max(1, self.threads))
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception:
            pass
        X = np.asarray(X, dtype=np.float32)
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        y = np.asarray(y)
        n, d = X.shape
        self.n_features_in_ = d
        # input standardization (robust to unscaled inputs; stored as buffers for ONNX)
        self.x_mean_ = X.mean(0)
        self.x_std_ = X.std(0) + 1e-6
        Xs = (X - self.x_mean_) / self.x_std_
        if self.is_classifier:
            self.classes_ = np.unique(y)
            yi = np.searchsorted(self.classes_, y).astype(np.int64)
            d_out = len(self.classes_)
        else:
            yf = y.astype(np.float32)
            self.y_mean_, self.y_std_ = float(yf.mean()), float(yf.std() + 1e-8)
            yi = ((yf - self.y_mean_) / self.y_std_).astype(np.float32)
            d_out = 1
        dev = _device(self.device)
        strat = yi if self.is_classifier and np.bincount(yi.astype(np.int64)).min() >= 2 else None
        n_val = max(1, int(round(0.1 * n)))
        if self.is_classifier and strat is not None:
            n_val = max(n_val, len(self.classes_))
        tr, va = train_test_split(np.arange(n), test_size=n_val, random_state=self.random_state, stratify=strat)
        model = self._build(d, d_out).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        bs = self.batch_size or int(min(256, max(32, n // 10)))
        steps_per_epoch = max(1, math.ceil(len(tr) / bs))
        total = steps_per_epoch * self.max_epochs
        warm = max(1, int(0.05 * total))
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
        if self.is_classifier:
            weight = None
            if self.balanced:
                cnt = np.bincount(yi[tr], minlength=d_out).astype(np.float32)
                weight = torch.tensor(cnt.sum() / (d_out * np.maximum(cnt, 1)), device=dev)
            loss_fn: Any = nn.CrossEntropyLoss(weight=weight, label_smoothing=self.label_smoothing)
        else:
            loss_fn = nn.MSELoss()
        Xt = torch.tensor(Xs[tr], device=dev)
        yt = torch.tensor(yi[tr], device=dev)
        Xv = torch.tensor(Xs[va], device=dev)
        yv = torch.tensor(yi[va], device=dev)
        is_tabm = self.arch == "tabm"
        best, best_state, bad = float("inf"), None, 0
        g = torch.Generator(device="cpu").manual_seed(self.random_state)
        t0 = time.time()
        self.n_epochs_ = 0
        for _epoch in range(self.max_epochs):
            model.train()
            perm = torch.randperm(len(tr), generator=g)
            for i in range(0, len(tr), bs):
                b = perm[i:i + bs]
                if len(b) < 2:
                    continue
                opt.zero_grad()
                if is_tabm:
                    out = model.forward_members(Xt[b])  # B,k,d_out: train each member on the loss
                    k = out.shape[1]
                    if self.is_classifier:
                        loss = loss_fn(out.reshape(-1, d_out), yt[b].repeat_interleave(k))
                    else:
                        loss = loss_fn(out.squeeze(-1), yt[b][:, None].expand(-1, k))
                else:
                    out = model(Xt[b])
                    loss = loss_fn(out, yt[b]) if self.is_classifier else loss_fn(out.squeeze(-1), yt[b])
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
                sched.step()
            model.eval()
            with torch.no_grad():
                ov = model(Xv)
                if self.is_classifier:
                    vl = float(nn.functional.cross_entropy(ov, yv))
                else:
                    vl = float(nn.functional.mse_loss(ov.squeeze(-1), yv))
            self.n_epochs_ += 1
            if vl < best - 1e-5:
                best, bad = vl, 0
                best_state = copy.deepcopy(model.state_dict())
            else:
                bad += 1
                if bad >= self.patience:
                    break
            if self.max_time_s and time.time() - t0 > self.max_time_s:
                break
        if best_state is not None:
            model.load_state_dict(best_state)
        model.eval()
        self.model_ = model.cpu()
        self.best_val_loss_ = best
        return self

    def _forward(self, X) -> np.ndarray:
        import torch

        X = np.asarray(X, dtype=np.float32)
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        Xs = (X - self.x_mean_) / self.x_std_
        outs = []
        with torch.no_grad():
            for i in range(0, len(Xs), 4096):
                outs.append(self.model_(torch.tensor(Xs[i:i + 4096])).numpy())
        return np.concatenate(outs) if outs else np.zeros((0, 1))

    def export_module(self):
        """nn.Module including input standardization (and softmax / de-standardization) for ONNX export."""
        import torch
        from torch import nn

        est = self

        class Wrapped(nn.Module):
            def __init__(self):
                super().__init__()
                self.m = est.model_
                self.register_buffer("mu", torch.tensor(est.x_mean_, dtype=torch.float32))
                self.register_buffer("sd", torch.tensor(est.x_std_, dtype=torch.float32))

            def forward(self, x):
                o = self.m((x - self.mu) / self.sd)
                if est.is_classifier:
                    return torch.softmax(o, dim=-1)
                return o * est.y_std_ + est.y_mean_

        return Wrapped().eval()


class TorchTabularClassifier(ClassifierMixin, TorchTabularEstimator):
    def predict_proba(self, X):
        import torch

        logits = self._forward(X)
        return torch.softmax(torch.tensor(logits), dim=-1).numpy()

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class TorchTabularRegressor(RegressorMixin, TorchTabularEstimator):
    def predict(self, X):
        return self._forward(X).ravel() * self.y_std_ + self.y_mean_
