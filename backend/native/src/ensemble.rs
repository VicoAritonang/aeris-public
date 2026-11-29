//! Greedy Caruana ensemble selection with replacement (docs/07 build_ensemble).
//!
//! Same selection rule as the Python reference in `aeris.train.ensemble.build`: start from the best
//! single member, then repeatedly add the member whose inclusion maximizes the direction-adjusted
//! primary metric (first index wins ties; non-finite scores count as -inf). Blends are kept as a
//! running sum, so each candidate costs O(n*c) instead of re-blending all k members, and the k
//! candidates of an iteration are scored in parallel.

use rayon::prelude::*;

use crate::metrics::{argmax_rows, score_cls, score_reg, ClsMetric, Proba, RegMetric};

#[derive(Clone, Copy)]
pub enum Metric {
    Cls(ClsMetric),
    Reg(RegMetric),
}

pub struct Target<'a> {
    pub cls: Option<&'a [i64]>,
    pub reg: Option<&'a [f64]>,
    pub n_classes: Option<usize>,
    pub pos_index: i64,
}

/// Score a blend (n*c values; c == 1 for regression). None = metric not covered natively.
fn blend_score(metric: Metric, t: &Target, blend: &[f64], c: usize, pred: &mut [i64], direction: f64) -> Option<f64> {
    let v = match metric {
        Metric::Reg(m) => score_reg(m, t.reg?, blend)?,
        Metric::Cls(m) => {
            let p = Proba { data: blend, n: pred.len(), c };
            argmax_rows(p, pred);
            score_cls(m, t.cls?, pred, Some(p), t.n_classes, t.pos_index)?
        }
    };
    Some(if v.is_finite() { direction * v } else { f64::NEG_INFINITY })
}

/// First index of the strictly greatest value starting from -inf (Python `if v > best_v` loop).
fn first_best(vals: &[f64]) -> Option<usize> {
    let mut best: Option<usize> = None;
    let mut best_v = f64::NEG_INFINITY;
    for (j, &v) in vals.iter().enumerate() {
        if v > best_v {
            best = Some(j);
            best_v = v;
        }
    }
    best
}

/// `members`: k blocks of n*c values (row-major). Returns selection counts per member.
pub fn caruana(
    members: &[&[f64]],
    n: usize,
    c: usize,
    metric: Metric,
    target: &Target,
    iterations: usize,
    direction: f64,
) -> Option<Vec<f64>> {
    let k = members.len();
    let len = n * c;
    let scores = |sum: Option<&[f64]>, total: f64| -> Option<Vec<f64>> {
        (0..k)
            .into_par_iter()
            .map_init(
                || (vec![0.0f64; len], vec![0i64; n]),
                |(buf, pred), j| {
                    let m = members[j];
                    match sum {
                        Some(s) => {
                            let inv = 1.0 / (total + 1.0);
                            for i in 0..len {
                                buf[i] = (s[i] + m[i]) * inv;
                            }
                        }
                        None => buf.copy_from_slice(m),
                    }
                    blend_score(metric, target, buf, c, pred, direction)
                },
            )
            .collect()
    };

    let mut counts = vec![0.0f64; k];
    let single = scores(None, 0.0)?;
    // np.argmax: first maximum (all -inf -> 0)
    let mut j0 = 0usize;
    for j in 1..k {
        if single[j] > single[j0] {
            j0 = j;
        }
    }
    counts[j0] += 1.0;
    let mut sum: Vec<f64> = members[j0].to_vec();
    let mut total = 1.0f64;
    for _ in 1..iterations {
        let vals = scores(Some(&sum), total)?;
        match first_best(&vals) {
            Some(j) => {
                counts[j] += 1.0;
                for (s, &m) in sum.iter_mut().zip(members[j]) {
                    *s += m;
                }
                total += 1.0;
            }
            None => {
                // Python's `counts[None] += 1` increments every member
                for (j, cnt) in counts.iter_mut().enumerate() {
                    *cnt += 1.0;
                    for (s, &m) in sum.iter_mut().zip(members[j]) {
                        *s += m;
                    }
                }
                total += k as f64;
            }
        }
    }
    Some(counts)
}
