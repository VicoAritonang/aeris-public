//! Bootstrap resample scoring for `aeris.eval.stats.bootstrap_metric_cis` (docs/08 §5).
//!
//! Python draws the resample indices (same RNG stream as the reference `bootstrap_ci`), this kernel
//! gathers each resample and scores every requested metric with the `metrics` kernels. Resamples are
//! scored in parallel. A value is None where the metric kernel says "not covered"; the caller scores
//! those cells with the Python reference, so the confidence intervals are identical on both paths.

use rayon::prelude::*;

use crate::ensemble::{Metric, Target};
use crate::metrics::{score_cls, score_reg, Proba};

/// Predictions on the full evaluation set (n rows). `proba` is row-major (n, c).
pub struct Preds<'a> {
    pub cls: Option<&'a [i64]>,
    pub reg: Option<&'a [f64]>,
    pub proba: Option<Proba<'a>>,
}

fn score_resample(metric: Option<Metric>, t: &Target, p: &Preds, rows: &[i64]) -> Option<f64> {
    match metric? {
        Metric::Reg(m) => {
            let (y, pr) = (t.reg?, p.reg?);
            let yb: Vec<f64> = rows.iter().map(|&i| y[i as usize]).collect();
            let pb: Vec<f64> = rows.iter().map(|&i| pr[i as usize]).collect();
            score_reg(m, &yb, &pb)
        }
        Metric::Cls(m) => {
            let (y, pr) = (t.cls?, p.cls?);
            let yb: Vec<i64> = rows.iter().map(|&i| y[i as usize]).collect();
            let pb: Vec<i64> = rows.iter().map(|&i| pr[i as usize]).collect();
            let gathered: Option<Vec<f64>> = match p.proba {
                Some(src) if m.needs_proba() => {
                    let mut out = Vec::with_capacity(rows.len() * src.c);
                    for &i in rows {
                        let i = i as usize;
                        out.extend_from_slice(&src.data[i * src.c..(i + 1) * src.c]);
                    }
                    Some(out)
                }
                _ => None,
            };
            let proba = match (&gathered, p.proba) {
                (Some(data), Some(src)) => Some(Proba { data, n: rows.len(), c: src.c }),
                _ => None,
            };
            score_cls(m, &yb, &pb, proba, t.n_classes, t.pos_index)
        }
    }
}

/// `idx` holds `b` resamples of `m` row indices each (row-major, already bounds-checked).
/// Returns out[metric][resample].
pub fn bootstrap_scores(
    metrics: &[Option<Metric>],
    target: &Target,
    preds: &Preds,
    idx: &[i64],
    m: usize,
) -> Vec<Vec<Option<f64>>> {
    let per_resample: Vec<Vec<Option<f64>>> = idx
        .par_chunks_exact(m.max(1))
        .map(|rows| metrics.iter().map(|&mt| score_resample(mt, target, preds, rows)).collect())
        .collect();
    (0..metrics.len()).map(|j| per_resample.iter().map(|r| r[j]).collect()).collect()
}
