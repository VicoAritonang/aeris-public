"""Deep learning + foundation model families (docs/05 §1, §3)."""

from __future__ import annotations

from aeris.models.registry import ModelFamilySpec, register
from aeris.models.specs import LIN, SUP, p, s

_COMMON = [p("lr", "float", 1e-3, 1e-5, 1), p("weight_decay", "float", 1e-5, 0, 1),
           p("batch_size", "int_or_none", None, 16, 4096), p("max_epochs", "int", 200, 5, 2000),
           p("patience", "int", 16, 3, 100), p("label_smoothing", "float", 0.0, 0, 0.3),
           p("max_time_s", "float", 600, 5, 36000)]


def _builder(arch: str, arch_keys: list[str]):
    def build(task, prm, seed, n_classes):
        from aeris.models.dl.base import TorchTabularClassifier, TorchTabularRegressor

        ap = {k: prm[k] for k in arch_keys if prm.get(k) is not None}
        cls = TorchTabularClassifier if task in ("binary", "multiclass") else TorchTabularRegressor
        return cls(arch=arch, arch_params=ap, lr=prm["lr"], weight_decay=prm["weight_decay"],
                   batch_size=prm["batch_size"], max_epochs=prm["max_epochs"], patience=prm["patience"],
                   label_smoothing=prm["label_smoothing"] if task != "regression" else 0.0,
                   is_classifier=task != "regression", random_state=seed, max_time_s=prm["max_time_s"])

    return build


register(ModelFamilySpec(
    "mlp", "MLP (PyTorch)", SUP, "dl", LIN, "no",
    [p("n_layers", "int", 2, 1, 8), p("width", "int", 256, 8, 4096), p("dropout", "float", 0.1, 0, 0.7),
     p("activation", "str", "relu", choices=["relu", "selu", "gelu", "mish"]), *_COMMON],
    [s("n_layers", "int", 1, 4), s("width", "int", 64, 1024, log=True), s("dropout", "float", 0, 0.5),
     s("lr", "float", 1e-4, 3e-3, log=True), s("weight_decay", "float", 1e-6, 1e-2, log=True),
     s("batch_size", "categorical", choices=[64, 128, 256, 512])],
    _builder("mlp", ["n_layers", "width", "dropout", "activation"]), requires="torch", supports_gpu=True, est_cost=2.0))

register(ModelFamilySpec(
    "resnet_mlp", "ResNet-MLP (PyTorch)", SUP, "dl", LIN, "no",
    [p("n_blocks", "int", 3, 1, 8), p("width", "int", 256, 16, 2048), p("dropout", "float", 0.1, 0, 0.7), *_COMMON],
    [s("n_blocks", "int", 1, 4), s("width", "int", 64, 512, log=True), s("dropout", "float", 0, 0.5),
     s("lr", "float", 1e-4, 3e-3, log=True), s("weight_decay", "float", 1e-6, 1e-2, log=True)],
    _builder("resnet_mlp", ["n_blocks", "width", "dropout"]), requires="torch", supports_gpu=True, est_cost=2.5))

register(ModelFamilySpec(
    "realmlp", "RealMLP-style (PyTorch)", SUP, "dl", LIN, "no",
    [p("n_layers", "int", 3, 1, 6), p("width", "int", 256, 32, 1024), p("dropout", "float", 0.15, 0, 0.5),
     p("plr_sigma", "float", 0.1, 0.01, 1.0), *[x for x in _COMMON if x.name != "lr"],
     p("lr", "float", 0.04, 1e-4, 1)],
    [s("lr", "float", 2e-3, 0.1, log=True), s("n_layers", "int", 1, 4), s("width", "categorical", choices=[256, 512]),
     s("dropout", "categorical", choices=[0.0, 0.15, 0.3]), s("weight_decay", "categorical", choices=[0.0, 0.02]),
     s("plr_sigma", "float", 0.05, 0.5, log=True)],
    _builder("realmlp", ["n_layers", "width", "dropout", "plr_sigma"]), requires="torch", supports_gpu=True, est_cost=3.0,
    notes="strong defaults with little tuning (Holzmüller et al. 2024)"))

register(ModelFamilySpec(
    "tabm", "TabM (PyTorch)", SUP, "dl", LIN, "no",
    [p("n_blocks", "int", 3, 1, 6), p("d_block", "int", 256, 32, 1024), p("dropout", "float", 0.1, 0, 0.5),
     p("k", "int", 32, 2, 64), p("num_emb", "str", "periodic", choices=["none", "periodic"]),
     p("plr_sigma", "float", 0.1, 0.01, 1.0), *_COMMON],
    [s("n_blocks", "int", 1, 4), s("d_block", "int", 64, 1024, log=True), s("dropout", "float", 0, 0.5),
     s("lr", "float", 1e-4, 5e-3, log=True), s("weight_decay", "float", 1e-6, 1e-1, log=True),
     s("num_emb", "categorical", choices=["none", "periodic"])],
    _builder("tabm", ["n_blocks", "d_block", "dropout", "k", "num_emb", "plr_sigma"]), requires="torch", supports_gpu=True, est_cost=4.0,
    notes="parameter-efficient ensemble of MLPs; strong DL default"))

register(ModelFamilySpec(
    "ft_transformer", "FT-Transformer (PyTorch)", SUP, "dl", LIN, "no",
    [p("n_blocks", "int", 3, 1, 6), p("d_token", "int", 96, 16, 512), p("n_heads", "int", 8, 1, 16),
     p("attn_dropout", "float", 0.2, 0, 0.5), p("ffn_dropout", "float", 0.1, 0, 0.5),
     *[x for x in _COMMON if x.name != "lr"], p("lr", "float", 1e-4, 1e-6, 1e-2)],
    [s("n_blocks", "int", 1, 4), s("d_token", "categorical", choices=[64, 96, 128, 192]),
     s("attn_dropout", "float", 0, 0.5), s("ffn_dropout", "float", 0, 0.5), s("lr", "float", 1e-5, 1e-3, log=True),
     s("weight_decay", "float", 1e-6, 1e-3, log=True)],
    _builder("ft_transformer", ["n_blocks", "d_token", "n_heads", "attn_dropout", "ffn_dropout"]), requires="torch", supports_gpu=True,
    est_cost=8.0, notes="slow on CPU; best with GPU and medium/large data"))


def b_tabpfn(task, prm, seed, n_classes):
    from tabpfn import TabPFNClassifier, TabPFNRegressor  # optional plugin aeris[tabpfn]

    if task in ("binary", "multiclass"):
        return TabPFNClassifier(n_estimators=prm["n_estimators"], random_state=seed)
    return TabPFNRegressor(n_estimators=prm["n_estimators"], random_state=seed)


register(ModelFamilySpec(
    "tabpfn", "TabPFN (foundation model, plugin)", SUP, "foundation",
    LIN.__class__("trees", handles_missing=True, needs_scaling=False), "native",
    [p("n_estimators", "int", 4, 1, 32)], [], b_tabpfn, max_rows_hint=10_000, requires="tabpfn", est_cost=2.0,
    onnx_export="no", notes="opt-in; weights >=2.5 are non-commercial (ADR-0003)"))
