"""ONNX conversion of fitted inference pipelines (docs/10 §1).

Contract of the produced graph:
- one input per raw feature column, shape [None, 1]; float for numeric columns, string for others
- classifiers: outputs "label" (int64 class index) and "probabilities" (float [N, n_classes])
- regressors: output "variable" (float [N, 1])
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd

_registered = False


def _register_custom_converters() -> None:
    global _registered
    if _registered:
        return
    from skl2onnx import update_registered_converter
    from skl2onnx.algebra.onnx_ops import OnnxClip, OnnxIdentity
    from skl2onnx.common.data_types import FloatTensorType, StringTensorType

    from aeris.prep.transformers import OutlierClipper, ToStringCategorical

    def shape_identity(operator):
        inp = operator.inputs[0].type
        N = inp.shape[0] if inp.shape else None
        cls = StringTensorType if isinstance(inp, StringTensorType) else FloatTensorType
        operator.outputs[0].type = cls([N, inp.shape[1] if inp.shape and len(inp.shape) > 1 else None])

    def conv_identity(scope, operator, container):
        op = OnnxIdentity(operator.inputs[0], op_version=container.target_opset, output_names=operator.outputs[:1])
        op.add_to(scope, container)

    update_registered_converter(ToStringCategorical, "AerisToStringCategorical", shape_identity, conv_identity)

    def shape_clip(operator):
        inp = operator.inputs[0].type
        operator.outputs[0].type = FloatTensorType([inp.shape[0] if inp.shape else None,
                                                    inp.shape[1] if inp.shape and len(inp.shape) > 1 else None])

    def conv_clip(scope, operator, container):
        est = operator.raw_operator
        lo = np.asarray(est.lower_, dtype=np.float32)
        hi = np.asarray(est.upper_, dtype=np.float32)
        from skl2onnx.algebra.onnx_ops import OnnxMax, OnnxMin

        op = OnnxMin(OnnxMax(operator.inputs[0], lo, op_version=container.target_opset), hi,
                     op_version=container.target_opset, output_names=operator.outputs[:1])
        op.add_to(scope, container)

    update_registered_converter(OutlierClipper, "AerisOutlierClipper", shape_clip, conv_clip)

    from skl2onnx.algebra.onnx_ops import OnnxArrayFeatureExtractor, OnnxConcat, OnnxLabelEncoder, OnnxReshape

    from aeris.prep.transformers import StringImputer

    def shape_str(operator):
        inp = operator.inputs[0].type
        operator.outputs[0].type = StringTensorType([inp.shape[0] if inp.shape else None, len(operator.raw_operator.fill_)])

    def conv_str(scope, operator, container):
        est = operator.raw_operator
        opv = container.target_opset
        cols = []
        for i, c in enumerate(est.feature_names_in_):
            col = OnnxArrayFeatureExtractor(operator.inputs[0], np.array([i], dtype=np.int64), op_version=opv)
            flat = OnnxReshape(col, np.array([-1], dtype=np.int64), op_version=opv)
            cats = list(est.categories_[c])
            enc = OnnxLabelEncoder(flat, keys_strings=cats, values_strings=cats, default_string=est.fill_[c],
                                   op_version=2)
            cols.append(OnnxReshape(enc, np.array([-1, 1], dtype=np.int64), op_version=opv))
        out = (OnnxConcat(*cols, axis=1, op_version=opv, output_names=operator.outputs[:1]) if len(cols) > 1
               else OnnxIdentity(cols[0], op_version=opv, output_names=operator.outputs[:1]))
        out.add_to(scope, container)

    update_registered_converter(StringImputer, "AerisStringImputer", shape_str, conv_str)
    _ = OnnxClip

    # LightGBM / XGBoost via onnxmltools
    try:
        import lightgbm as lgb
        from onnxmltools.convert.lightgbm.operator_converters.LightGbm import convert_lightgbm
        from skl2onnx.common.shape_calculator import (
            calculate_linear_classifier_output_shapes,
            calculate_linear_regressor_output_shapes,
        )

        update_registered_converter(lgb.LGBMClassifier, "LightGbmLGBMClassifier", calculate_linear_classifier_output_shapes,
                                    convert_lightgbm, options={"nocl": [True, False], "zipmap": [True, False, "columns"]})
        update_registered_converter(lgb.LGBMRegressor, "LightGbmLGBMRegressor", calculate_linear_regressor_output_shapes,
                                    convert_lightgbm, options={"split": None})
    except Exception:
        pass
    try:
        import xgboost as xgb
        from onnxmltools.convert.xgboost.operator_converters.XGBoost import convert_xgboost
        from skl2onnx.common.shape_calculator import (
            calculate_linear_classifier_output_shapes,
            calculate_linear_regressor_output_shapes,
        )

        update_registered_converter(xgb.XGBClassifier, "XGBoostXGBClassifier", calculate_linear_classifier_output_shapes,
                                    convert_xgboost, options={"nocl": [True, False], "zipmap": [True, False, "columns"]})
        update_registered_converter(xgb.XGBRegressor, "XGBoostXGBRegressor", calculate_linear_regressor_output_shapes,
                                    convert_xgboost)
    except Exception:
        pass
    _registered = True


def input_types(X: pd.DataFrame) -> list[tuple[str, Any]]:
    from skl2onnx.common.data_types import FloatTensorType, StringTensorType

    out = []
    for c in X.columns:
        if pd.api.types.is_numeric_dtype(X[c]) and not pd.api.types.is_bool_dtype(X[c]):
            out.append((c, FloatTensorType([None, 1])))
        else:
            out.append((c, StringTensorType([None, 1])))
    return out


def onnx_feed(X: pd.DataFrame, types: list[tuple[str, Any]]) -> dict[str, np.ndarray]:
    from skl2onnx.common.data_types import StringTensorType

    feed = {}
    for name, t in types:
        col = X[name]
        if isinstance(t, StringTensorType):
            vals = col.astype(object).where(col.notna(), "nan").astype(str).to_numpy().reshape(-1, 1)
            feed[name] = vals
        else:
            feed[name] = col.astype(np.float32).to_numpy().reshape(-1, 1)
    return feed


def _unwrapped_pipeline(pipe):
    """Replace aeris wrappers by their fitted inner estimators."""
    from sklearn.pipeline import Pipeline

    from aeris.models.wrappers import BalancedWeights, GBDTEarlyStopping

    steps = []
    for name, st in pipe.steps:
        if isinstance(st, GBDTEarlyStopping | BalancedWeights):
            st = st.model_
        steps.append((name, st))
    return Pipeline(steps)


def convert_sklearn_pipeline(pipe, X_sample: pd.DataFrame, task: str):
    """Convert a full sklearn inference pipeline (prep + standard estimator) with skl2onnx."""
    from skl2onnx import convert_sklearn

    _register_custom_converters()
    p = _unwrapped_pipeline(pipe)
    types = input_types(X_sample)
    options = {}
    est = p.steps[-1][1]
    if task != "regression":
        options[id(est)] = {"zipmap": False}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = convert_sklearn(p, initial_types=types, options=options, target_opset={"": 17, "ai.onnx.ml": 3})
    return _normalize_outputs(model, task), types


def convert_prep(prep, X_sample: pd.DataFrame):
    from skl2onnx import convert_sklearn

    _register_custom_converters()
    types = input_types(X_sample)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return convert_sklearn(prep, initial_types=types, target_opset={"": 17, "ai.onnx.ml": 3}), types


def _normalize_outputs(model, task: str):
    """Rename outputs to the contract (label/probabilities | variable)."""
    import onnx

    outs = [o.name for o in model.graph.output]
    if task != "regression":
        mapping = {outs[0]: "label"}
        if len(outs) > 1:
            mapping[outs[1]] = "probabilities"
    else:
        mapping = {outs[0]: "variable"}
    for node in model.graph.node:
        for i, o in enumerate(node.output):
            if o in mapping:
                node.output[i] = mapping[o]
    for o in model.graph.output:
        if o.name in mapping:
            o.name = mapping[o.name]
    onnx.checker.check_model(model)
    return model


def torch_model_onnx(est, n_features: int, path_tmp: str):
    import torch

    mod = est.export_module()
    dummy = torch.zeros(1, n_features, dtype=torch.float32)
    torch.onnx.export(mod, (dummy,), path_tmp, input_names=["features"], output_names=["out"],
                      dynamic_axes={"features": {0: "N"}, "out": {0: "N"}}, opset_version=17, dynamo=False)
    import onnx

    return onnx.load(path_tmp)


def catboost_model_onnx(cb_model, path_tmp: str):
    import onnx
    from onnx import helper

    cb_model.save_model(path_tmp, format="onnx")
    m = onnx.load(path_tmp)
    zm = [n for n in m.graph.node if n.op_type == "ZipMap"]
    if zm:
        z = zm[0]
        src, dst = z.input[0], z.output[0]
        m.graph.node.remove(z)
        for o in list(m.graph.output):
            if o.name == dst:
                m.graph.output.remove(o)
                m.graph.output.append(helper.make_tensor_value_info(src, onnx.TensorProto.FLOAT, [None, None]))
    return m


def compose_prep_and_model(prep_onnx, model_onnx, task: str, model_kind: str):
    """Merge prep graph (output float tensor) with a model graph taking one float input."""
    import onnx
    from onnx import compose, helper, version_converter

    prep_out = prep_onnx.graph.output[0].name
    m_in = model_onnx.graph.input[0].name
    # align opsets / IR
    target = 17
    try:
        model_onnx = version_converter.convert_version(model_onnx, target)
    except Exception:
        pass
    ir = min(max(prep_onnx.ir_version, model_onnx.ir_version, 7), 10)
    for m in (prep_onnx, model_onnx):
        m.ir_version = ir
    # ensure ai.onnx.ml opset present in both
    def opsets(m):
        return {o.domain: o.version for o in m.opset_import}

    po, mo = opsets(prep_onnx), opsets(model_onnx)
    for dom in set(po) | set(mo):
        v = max(po.get(dom, 0), mo.get(dom, 0))
        for m in (prep_onnx, model_onnx):
            if dom in opsets(m):
                for o in m.opset_import:
                    if o.domain == dom:
                        o.version = v
            else:
                m.opset_import.append(helper.make_opsetid(dom, v))
    model_onnx = compose.add_prefix(model_onnx, prefix="m_")
    prep_onnx = compose.add_prefix(prep_onnx, prefix="p_", rename_inputs=False)
    prep_out = "p_" + prep_out
    # cast prep output to float32 if needed: insert Cast node
    cast_name = "prep_out_f32"
    prep_onnx.graph.node.append(helper.make_node("Cast", [prep_out], [cast_name], to=onnx.TensorProto.FLOAT))
    del prep_onnx.graph.output[:]
    prep_onnx.graph.output.append(helper.make_tensor_value_info(cast_name, onnx.TensorProto.FLOAT, [None, None]))
    merged = compose.merge_models(prep_onnx, model_onnx, io_map=[(cast_name, "m_" + m_in)])
    outs = [o.name for o in merged.graph.output]
    if model_kind == "torch":
        if task != "regression":
            merged.graph.node.append(helper.make_node("Identity", [outs[0]], ["probabilities"]))
            merged.graph.node.append(helper.make_node("ArgMax", ["probabilities"], ["label"], axis=1, keepdims=0))
            del merged.graph.output[:]
            merged.graph.output.extend([
                helper.make_tensor_value_info("label", onnx.TensorProto.INT64, [None]),
                helper.make_tensor_value_info("probabilities", onnx.TensorProto.FLOAT, [None, None])])
        else:
            merged.graph.node.append(helper.make_node("Identity", [outs[0]], ["variable"]))
            del merged.graph.output[:]
            merged.graph.output.append(helper.make_tensor_value_info("variable", onnx.TensorProto.FLOAT, [None, 1]))
    else:  # catboost: outputs label, probabilities
        if task != "regression":
            merged.graph.node.append(helper.make_node("Cast", [outs[0]], ["label"], to=onnx.TensorProto.INT64))
            merged.graph.node.append(helper.make_node("Identity", [outs[1]], ["probabilities"]))
            del merged.graph.output[:]
            merged.graph.output.extend([
                helper.make_tensor_value_info("label", onnx.TensorProto.INT64, [None]),
                helper.make_tensor_value_info("probabilities", onnx.TensorProto.FLOAT, [None, None])])
        else:
            merged.graph.node.append(helper.make_node("Identity", [outs[0]], ["variable"]))
            del merged.graph.output[:]
            merged.graph.output.append(helper.make_tensor_value_info("variable", onnx.TensorProto.FLOAT, [None, 1]))
    onnx.checker.check_model(merged)
    return merged


def export_onnx(inference_pipe, X_sample: pd.DataFrame, task: str, tmp_dir: str):
    """Best-effort ONNX export. Returns (onnx_model, input_types, method)."""
    from aeris.models.dl.base import TorchTabularEstimator
    from aeris.models.wrappers import GBDTEarlyStopping

    est = inference_pipe.steps[-1][1]
    inner = est.model_ if isinstance(est, GBDTEarlyStopping) else est
    prep = inference_pipe[:-1]
    if isinstance(inner, TorchTabularEstimator):
        prep_onnx, types = convert_prep(prep, X_sample)
        n_feat = int(np.asarray(prep.transform(X_sample.iloc[:2])).shape[1])
        model_onnx = torch_model_onnx(inner, n_feat, f"{tmp_dir}/_torch.onnx")
        return compose_prep_and_model(prep_onnx, model_onnx, task, "torch"), types, "skl2onnx+torch.onnx"
    if type(inner).__module__.startswith("catboost"):
        prep_onnx, types = convert_prep(prep, X_sample)
        model_onnx = catboost_model_onnx(inner, f"{tmp_dir}/_cat.onnx")
        return compose_prep_and_model(prep_onnx, model_onnx, task, "catboost"), types, "skl2onnx+catboost"
    model, types = convert_sklearn_pipeline(inference_pipe, X_sample, task)
    return model, types, "skl2onnx"


def parity_check(onnx_model, types, inference_pipe, X: pd.DataFrame, task: str, n_classes: int | None) -> dict:
    import onnxruntime as ort

    from aeris.eval.metrics import predict_outputs

    sess = ort.InferenceSession(onnx_model.SerializeToString(), providers=["CPUExecutionProvider"])
    Xs = X.iloc[: min(256, len(X))]
    res = sess.run(None, onnx_feed(Xs, types))
    names = [o.name for o in sess.get_outputs()]
    out = dict(zip(names, res, strict=True))
    pred, proba = predict_outputs(inference_pipe, Xs, task, n_classes)
    if task == "regression":
        o = np.asarray(out["variable"]).ravel()
        denom = np.maximum(np.abs(pred), 1.0)
        diff = float(np.max(np.abs(o - pred) / denom))
        return {"ok": bool(diff <= 1e-4), "max_rel_diff": diff, "n_rows": len(Xs)}
    op = np.asarray(out.get("probabilities"))
    label_match = float((np.asarray(out["label"]).ravel().astype(int) == pred).mean())
    diff = float(np.max(np.abs(op - proba))) if proba is not None and op.shape == proba.shape else float("inf")
    return {"ok": bool(diff <= 1e-4 or (diff <= 1e-3 and label_match == 1.0)), "max_abs_diff_proba": diff,
            "label_agreement": label_match, "n_rows": len(Xs)}
