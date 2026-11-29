//! `aeris_native`: optional Rust kernels for the Aeris engine (ADR-0009).
//!
//! Imported only through `aeris.core.accel`, which owns the NumPy/sklearn fallbacks and the input
//! normalization (dtype, contiguity). Every heavy call releases the GIL and parallelizes with rayon
//! (`RAYON_NUM_THREADS` caps the pool).

use numpy::{
    IntoPyArray, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

mod bootstrap;
mod cluster;
mod corr;
mod ensemble;
mod metrics;
mod mi;
mod stats;

use metrics::{ClsMetric, Proba, RegMetric};

fn slices<'a>(arrays: &'a [PyReadonlyArray1<'_, f64>]) -> PyResult<Vec<&'a [f64]>> {
    arrays
        .iter()
        .map(|a| a.as_slice().map_err(|e| PyValueError::new_err(e.to_string())))
        .collect()
}

/// Per column: None (no finite values) or
/// [n, mean, std, min, p01, p25, p50, p75, p99, max, skew, kurtosis, zeros, outliers_iqr, outliers_z].
#[pyfunction]
fn numeric_stats_many(py: Python<'_>, cols: Vec<PyReadonlyArray1<'_, f64>>) -> PyResult<Vec<Option<Vec<f64>>>> {
    let cols = slices(&cols)?;
    Ok(py.detach(|| {
        cols.par_iter()
            .map(|c| {
                stats::numeric_summary(c).map(|s| {
                    let q = s.quantiles;
                    vec![
                        s.n as f64,
                        s.mean,
                        s.std,
                        s.min,
                        q[0],
                        q[1],
                        q[2],
                        q[3],
                        q[4],
                        s.max,
                        s.skew,
                        s.kurtosis,
                        s.zeros as f64,
                        s.outliers_iqr as f64,
                        s.outliers_z as f64,
                    ]
                })
            })
            .collect()
    }))
}

/// Per column: (eligible, monotonic, lag1_autocorr).
#[pyfunction]
fn ordering_signals_many(py: Python<'_>, cols: Vec<PyReadonlyArray1<'_, f64>>) -> PyResult<Vec<(bool, bool, f64)>> {
    let cols = slices(&cols)?;
    Ok(py.detach(|| cols.par_iter().map(|c| stats::ordering_signals(c)).collect()))
}

/// Pairwise-complete correlation matrix of equally long columns; method "pearson" or "spearman".
#[pyfunction]
fn corr_matrix<'py>(
    py: Python<'py>,
    cols: Vec<PyReadonlyArray1<'py, f64>>,
    method: &str,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let spearman = match method {
        "pearson" => false,
        "spearman" => true,
        _ => return Err(PyValueError::new_err(format!("unsupported method {method:?}"))),
    };
    let cols = slices(&cols)?;
    let p = cols.len();
    if cols.iter().any(|c| c.len() != cols[0].len()) {
        return Err(PyValueError::new_err("columns must have equal length"));
    }
    let flat = py.detach(|| corr::corr_matrix(&cols, spearman));
    let arr = flat.into_pyarray(py);
    arr.reshape([p, p])
}

/// Classification metric (sklearn semantics); None = not covered, caller uses sklearn.
#[pyfunction]
#[pyo3(signature = (metric, y_true, pred, proba=None, n_classes=None, pos_index=1))]
fn score_classification(
    py: Python<'_>,
    metric: &str,
    y_true: PyReadonlyArray1<'_, i64>,
    pred: PyReadonlyArray1<'_, i64>,
    proba: Option<PyReadonlyArray2<'_, f64>>,
    n_classes: Option<usize>,
    pos_index: i64,
) -> PyResult<Option<f64>> {
    let Some(m) = ClsMetric::parse(metric) else { return Ok(None) };
    let y = y_true.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?;
    let pr = pred.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?;
    let pb = match &proba {
        Some(a) => {
            let shape = a.shape();
            let data = a.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?;
            Some(Proba { data, n: shape[0], c: shape[1] })
        }
        None => None,
    };
    Ok(py.detach(|| metrics::score_cls(m, y, pr, pb, n_classes, pos_index)))
}

/// Regression metric (sklearn semantics); None = not covered.
#[pyfunction]
fn score_regression(
    py: Python<'_>,
    metric: &str,
    y_true: PyReadonlyArray1<'_, f64>,
    pred: PyReadonlyArray1<'_, f64>,
) -> PyResult<Option<f64>> {
    let Some(m) = RegMetric::parse(metric) else { return Ok(None) };
    let y = y_true.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?;
    let pr = pred.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(py.detach(|| metrics::score_reg(m, y, pr)))
}

/// Greedy Caruana selection counts. `members` is (k, n, c) C-contiguous (c = 1 for regression).
/// Returns None when the metric/target layout is not covered natively.
#[pyfunction]
#[pyo3(signature = (members, metric, direction, iterations, y_cls=None, y_reg=None, n_classes=None, pos_index=1))]
#[allow(clippy::too_many_arguments)]
fn caruana_select(
    py: Python<'_>,
    members: PyReadonlyArray3<'_, f64>,
    metric: &str,
    direction: f64,
    iterations: usize,
    y_cls: Option<PyReadonlyArray1<'_, i64>>,
    y_reg: Option<PyReadonlyArray1<'_, f64>>,
    n_classes: Option<usize>,
    pos_index: i64,
) -> PyResult<Option<Vec<f64>>> {
    let m = if y_reg.is_some() {
        match RegMetric::parse(metric) {
            Some(m) => ensemble::Metric::Reg(m),
            None => return Ok(None),
        }
    } else {
        match ClsMetric::parse(metric) {
            Some(m) => ensemble::Metric::Cls(m),
            None => return Ok(None),
        }
    };
    let shape = members.shape();
    let (k, n, c) = (shape[0], shape[1], shape[2]);
    if k == 0 || iterations == 0 {
        return Ok(None);
    }
    let data = members.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?;
    let blocks: Vec<&[f64]> = data.chunks_exact(n * c).collect();
    let yc = match &y_cls {
        Some(a) => Some(a.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?),
        None => None,
    };
    let yr = match &y_reg {
        Some(a) => Some(a.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?),
        None => None,
    };
    let target = ensemble::Target { cls: yc, reg: yr, n_classes, pos_index };
    Ok(py.detach(|| ensemble::caruana(&blocks, n, c, m, &target, iterations, direction)))
}

fn slices_i64<'a>(arrays: &'a [PyReadonlyArray1<'_, i64>]) -> PyResult<Vec<&'a [i64]>> {
    arrays
        .iter()
        .map(|a| a.as_slice().map_err(|e| PyValueError::new_err(e.to_string())))
        .collect()
}

/// Mutual information of continuous `conts[i]` with discrete codes `codes[i]` (sklearn `_compute_mi_cd`
/// on already scaled/noised inputs); NaN where sklearn would fail.
#[pyfunction]
#[pyo3(signature = (conts, codes, n_neighbors=3))]
fn mutual_info_cd_many(
    py: Python<'_>,
    conts: Vec<PyReadonlyArray1<'_, f64>>,
    codes: Vec<PyReadonlyArray1<'_, i64>>,
    n_neighbors: usize,
) -> PyResult<Vec<f64>> {
    if conts.len() != codes.len() {
        return Err(PyValueError::new_err("conts and codes must pair up"));
    }
    let cs = slices(&conts)?;
    let ds = slices_i64(&codes)?;
    Ok(py.detach(|| cs.par_iter().zip(ds.par_iter()).map(|(c, d)| mi::mi_cd(c, d, n_neighbors)).collect()))
}

/// Mutual information of continuous pairs (sklearn `_compute_mi_cc` on scaled/noised inputs).
#[pyfunction]
#[pyo3(signature = (xs, ys, n_neighbors=3))]
fn mutual_info_cc_many(
    py: Python<'_>,
    xs: Vec<PyReadonlyArray1<'_, f64>>,
    ys: Vec<PyReadonlyArray1<'_, f64>>,
    n_neighbors: usize,
) -> PyResult<Vec<f64>> {
    if xs.len() != ys.len() {
        return Err(PyValueError::new_err("xs and ys must pair up"));
    }
    let a = slices(&xs)?;
    let b = slices(&ys)?;
    Ok(py.detach(|| a.par_iter().zip(b.par_iter()).map(|(x, y)| mi::mi_cc(x, y, n_neighbors)).collect()))
}

/// Metric values on bootstrap resamples: `idx` is (b, m) row indices into the n evaluation rows.
/// Pass `y_cls`/`pred_cls` (+ `proba`) for classification or `y_reg`/`pred_reg` for regression.
/// Returns out[metric][resample]; None = not covered natively (unknown metric or edge case).
#[pyfunction]
#[pyo3(signature = (metrics, idx, y_cls=None, pred_cls=None, proba=None, y_reg=None, pred_reg=None, n_classes=None, pos_index=1))]
#[allow(clippy::too_many_arguments)]
fn bootstrap_scores(
    py: Python<'_>,
    metrics: Vec<String>,
    idx: PyReadonlyArray2<'_, i64>,
    y_cls: Option<PyReadonlyArray1<'_, i64>>,
    pred_cls: Option<PyReadonlyArray1<'_, i64>>,
    proba: Option<PyReadonlyArray2<'_, f64>>,
    y_reg: Option<PyReadonlyArray1<'_, f64>>,
    pred_reg: Option<PyReadonlyArray1<'_, f64>>,
    n_classes: Option<usize>,
    pos_index: i64,
) -> PyResult<Vec<Vec<Option<f64>>>> {
    let err = |e: numpy::AsSliceError| PyValueError::new_err(e.to_string());
    let regression = y_reg.is_some();
    let parsed: Vec<Option<ensemble::Metric>> = metrics
        .iter()
        .map(|s| {
            if regression {
                RegMetric::parse(s).map(ensemble::Metric::Reg)
            } else {
                ClsMetric::parse(s).map(ensemble::Metric::Cls)
            }
        })
        .collect();
    let yc = y_cls.as_ref().map(|a| a.as_slice()).transpose().map_err(err)?;
    let pc = pred_cls.as_ref().map(|a| a.as_slice()).transpose().map_err(err)?;
    let yr = y_reg.as_ref().map(|a| a.as_slice()).transpose().map_err(err)?;
    let pr = pred_reg.as_ref().map(|a| a.as_slice()).transpose().map_err(err)?;
    let n = match (yc, yr) {
        (Some(y), None) => y.len(),
        (None, Some(y)) => y.len(),
        _ => return Err(PyValueError::new_err("pass exactly one of y_cls / y_reg")),
    };
    if pc.is_some_and(|p| p.len() != n) || pr.is_some_and(|p| p.len() != n) {
        return Err(PyValueError::new_err("predictions and targets must have equal length"));
    }
    let pb = match &proba {
        Some(a) => {
            let shape = a.shape();
            if shape[0] != n {
                return Err(PyValueError::new_err("proba must have one row per target"));
            }
            Some(Proba { data: a.as_slice().map_err(err)?, n: shape[0], c: shape[1] })
        }
        None => None,
    };
    let shape = idx.shape();
    let m = shape[1];
    let ix = idx.as_slice().map_err(err)?;
    if ix.iter().any(|&i| i < 0 || i as usize >= n) {
        return Err(PyValueError::new_err("resample index out of range"));
    }
    if shape[0] == 0 || m == 0 {
        return Ok(vec![vec![None; shape[0]]; metrics.len()]);
    }
    let target = ensemble::Target { cls: yc, reg: yr, n_classes, pos_index };
    let preds = bootstrap::Preds { cls: pc, reg: pr, proba: pb };
    Ok(py.detach(|| bootstrap::bootstrap_scores(&parsed, &target, &preds, ix, m)))
}

/// sklearn `silhouette_score` (euclidean) of row-major `x` (n, d) with label codes 0..k.
/// None = sklearn would raise (label count outside 2..n-1, non-finite values).
#[pyfunction]
fn silhouette(py: Python<'_>, x: PyReadonlyArray2<'_, f64>, labels: PyReadonlyArray1<'_, i64>) -> PyResult<Option<f64>> {
    let shape = x.shape();
    let (n, d) = (shape[0], shape[1]);
    let data = x.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?;
    let codes = labels.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?;
    if codes.len() != n || codes.iter().any(|&c| c < 0) {
        return Ok(None);
    }
    let lab: Vec<usize> = codes.iter().map(|&c| c as usize).collect();
    let k = lab.iter().max().map_or(0, |&m| m + 1);
    Ok(py.detach(|| cluster::silhouette(data, n, d, &lab, k)))
}

#[pyfunction]
fn num_threads() -> usize {
    rayon::current_num_threads()
}

#[pymodule]
fn aeris_native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_function(wrap_pyfunction!(numeric_stats_many, m)?)?;
    m.add_function(wrap_pyfunction!(ordering_signals_many, m)?)?;
    m.add_function(wrap_pyfunction!(corr_matrix, m)?)?;
    m.add_function(wrap_pyfunction!(score_classification, m)?)?;
    m.add_function(wrap_pyfunction!(score_regression, m)?)?;
    m.add_function(wrap_pyfunction!(caruana_select, m)?)?;
    m.add_function(wrap_pyfunction!(mutual_info_cd_many, m)?)?;
    m.add_function(wrap_pyfunction!(mutual_info_cc_many, m)?)?;
    m.add_function(wrap_pyfunction!(bootstrap_scores, m)?)?;
    m.add_function(wrap_pyfunction!(silhouette, m)?)?;
    m.add_function(wrap_pyfunction!(num_threads, m)?)?;
    Ok(())
}
