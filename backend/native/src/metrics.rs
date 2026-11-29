//! Metric kernels with scikit-learn semantics for `aeris.eval.metrics.score` (docs/08 §2).
//!
//! Contract: `Some(v)` is exactly what the Python reference returns (including NaN where sklearn
//! raises and the caller maps the error to NaN); `None` means "not covered here, use the sklearn
//! path" (unusual label layouts, degenerate edge cases). Parity is enforced by tests/unit/test_native.py.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClsMetric {
    Accuracy,
    BalancedAccuracy,
    F1,
    F1Macro,
    F1Weighted,
    Mcc,
    RocAuc,
    PrAuc,
    RocAucOvr,
    LogLoss,
}

impl ClsMetric {
    pub fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "accuracy" => Self::Accuracy,
            "balanced_accuracy" => Self::BalancedAccuracy,
            "f1" => Self::F1,
            "f1_macro" => Self::F1Macro,
            "f1_weighted" => Self::F1Weighted,
            "mcc" => Self::Mcc,
            "roc_auc" => Self::RocAuc,
            "pr_auc" => Self::PrAuc,
            "roc_auc_ovr" => Self::RocAucOvr,
            "log_loss" => Self::LogLoss,
            _ => return None,
        })
    }

    pub fn needs_proba(self) -> bool {
        matches!(self, Self::RocAuc | Self::PrAuc | Self::RocAucOvr | Self::LogLoss)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RegMetric {
    Rmse,
    Mae,
    R2,
    Mape,
    Rmsle,
}

impl RegMetric {
    pub fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "rmse" => Self::Rmse,
            "mae" => Self::Mae,
            "r2" => Self::R2,
            "mape" => Self::Mape,
            "rmsle" => Self::Rmsle,
            _ => return None,
        })
    }
}

/// Row-major (n, c) probability matrix.
#[derive(Clone, Copy)]
pub struct Proba<'a> {
    pub data: &'a [f64],
    pub n: usize,
    pub c: usize,
}

impl Proba<'_> {
    #[inline]
    fn row(&self, i: usize) -> &[f64] {
        &self.data[i * self.c..(i + 1) * self.c]
    }
    fn column(&self, j: usize) -> Vec<f64> {
        (0..self.n).map(|i| self.data[i * self.c + j]).collect()
    }
}

/// Row-wise argmax, first maximum wins (np.argmax).
pub fn argmax_rows(p: Proba, out: &mut [i64]) {
    for (i, o) in out.iter_mut().enumerate().take(p.n) {
        let r = p.row(i);
        let mut best = 0usize;
        for j in 1..r.len() {
            if r[j] > r[best] {
                best = j;
            }
        }
        *o = best as i64;
    }
}

const MAX_LABELS: usize = 100_000;

/// Dense confusion matrix (rows = true, cols = predicted) over labels 0..size.
struct Confusion {
    size: usize,
    m: Vec<f64>,
    rows: Vec<f64>,
    cols: Vec<f64>,
}

impl Confusion {
    fn new(y: &[i64], pred: &[i64], min_size: usize) -> Option<Self> {
        let mut size = min_size;
        for &v in y.iter().chain(pred) {
            if v < 0 {
                return None;
            }
            size = size.max(v as usize + 1);
        }
        if size > MAX_LABELS {
            return None;
        }
        let mut m = vec![0.0; size * size];
        for (&t, &p) in y.iter().zip(pred) {
            m[t as usize * size + p as usize] += 1.0;
        }
        let mut rows = vec![0.0; size];
        let mut cols = vec![0.0; size];
        for t in 0..size {
            for p in 0..size {
                let v = m[t * size + p];
                rows[t] += v;
                cols[p] += v;
            }
        }
        Some(Confusion { size, m, rows, cols })
    }
    #[inline]
    fn tp(&self, l: usize) -> f64 {
        if l < self.size {
            self.m[l * self.size + l]
        } else {
            0.0
        }
    }
    fn row(&self, l: usize) -> f64 {
        self.rows.get(l).copied().unwrap_or(0.0)
    }
    fn col(&self, l: usize) -> f64 {
        self.cols.get(l).copied().unwrap_or(0.0)
    }
    /// sklearn F1 with zero_division=0
    fn f1(&self, l: usize) -> f64 {
        let tp = self.tp(l);
        let den = self.row(l) + self.col(l); // 2tp + fp + fn
        if den > 0.0 {
            2.0 * tp / den
        } else {
            0.0
        }
    }
    /// labels appearing in y_true or y_pred (sklearn unique_labels)
    fn present(&self) -> Vec<usize> {
        (0..self.size).filter(|&l| self.rows[l] > 0.0 || self.cols[l] > 0.0).collect()
    }
}

/// Binary ROC AUC via the rank-sum (Mann-Whitney) identity, ties get average ranks; equals sklearn's
/// trapezoidal ROC AUC. Returns NaN when only one class is present (sklearn raises).
fn auc_binary(pos: &[bool], s: &[f64]) -> f64 {
    let n = s.len();
    let n_pos = pos.iter().filter(|&&b| b).count();
    let n_neg = n - n_pos;
    if n_pos == 0 || n_neg == 0 {
        return f64::NAN;
    }
    let mut idx: Vec<u32> = (0..n as u32).collect();
    idx.sort_unstable_by(|&a, &b| s[a as usize].total_cmp(&s[b as usize]));
    let mut rank_sum = 0.0;
    let mut i = 0usize;
    while i < n {
        let v = s[idx[i] as usize];
        let mut e = i + 1;
        while e < n && s[idx[e] as usize] == v {
            e += 1;
        }
        let r = (i + 1 + e) as f64 / 2.0;
        let k = idx[i..e].iter().filter(|&&j| pos[j as usize]).count();
        rank_sum += r * k as f64;
        i = e;
    }
    let np = n_pos as f64;
    (rank_sum - np * (np + 1.0) / 2.0) / (np * n_neg as f64)
}

/// sklearn average_precision_score for a binary target; None when y has no positives.
fn average_precision(pos: &[bool], s: &[f64]) -> Option<f64> {
    let n = s.len();
    let n_pos = pos.iter().filter(|&&b| b).count();
    if n_pos == 0 {
        return None;
    }
    let mut idx: Vec<u32> = (0..n as u32).collect();
    idx.sort_unstable_by(|&a, &b| s[b as usize].total_cmp(&s[a as usize]));
    let (mut tps, mut fps, mut prev_recall, mut ap) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    let mut i = 0usize;
    while i < n {
        let v = s[idx[i] as usize];
        let mut e = i;
        while e < n && s[idx[e] as usize] == v {
            if pos[idx[e] as usize] {
                tps += 1.0;
            } else {
                fps += 1.0;
            }
            e += 1;
        }
        let recall = tps / n_pos as f64;
        let precision = tps / (tps + fps);
        ap += (recall - prev_recall) * precision;
        prev_recall = recall;
        i = e;
    }
    Some(ap)
}

fn allclose_one(s: f64) -> bool {
    (1.0 - s).abs() <= 1e-8 + 1e-5 * s.abs()
}

/// `roc_auc_ovr` exactly as `aeris.eval.metrics.score` computes it (macro one-vs-rest, renormalized
/// over the present classes when some are missing from y_true).
fn roc_auc_ovr(y: &[i64], p: Proba, n_classes: Option<usize>) -> Option<f64> {
    if y.iter().any(|&v| v < 0) {
        return None;
    }
    let mut present: Vec<i64> = y.to_vec();
    present.sort_unstable();
    present.dedup();
    if present.len() < 2 {
        return Some(f64::NAN);
    }
    let subset = present.len() < p.c;
    let k = if subset { present.len() } else { p.c };
    if k == 2 {
        return None; // sklearn takes its binary branch here; not mirrored
    }
    // columns used and the label each column stands for
    let (cols, labels): (Vec<usize>, Vec<i64>) = if subset {
        if present.iter().any(|&l| l as usize >= p.c) {
            return Some(f64::NAN);
        }
        (present.iter().map(|&l| l as usize).collect(), present.clone())
    } else {
        if n_classes != Some(p.c) {
            return None;
        }
        if present.iter().any(|&l| l as usize >= p.c) {
            return Some(f64::NAN); // y_true has labels outside `labels`
        }
        ((0..p.c).collect(), (0..p.c as i64).collect())
    };
    let mut m = vec![0.0f64; p.n * k];
    for i in 0..p.n {
        let r = p.row(i);
        let mut s = 0.0;
        for (t, &c) in cols.iter().enumerate() {
            m[i * k + t] = r[c];
            s += r[c];
        }
        if subset {
            for t in 0..k {
                m[i * k + t] /= s;
            }
            s = m[i * k..(i + 1) * k].iter().sum();
        }
        if !s.is_finite() || m[i * k..(i + 1) * k].iter().any(|v| !v.is_finite()) || !allclose_one(s) {
            return Some(f64::NAN);
        }
    }
    let mat = Proba { data: &m, n: p.n, c: k };
    let mut total = 0.0;
    for (t, &l) in labels.iter().enumerate() {
        let pos: Vec<bool> = y.iter().map(|&v| v == l).collect();
        total += auc_binary(&pos, &mat.column(t));
    }
    Some(total / k as f64)
}

fn log_loss(y: &[i64], p: Proba, n_classes: Option<usize>) -> Option<f64> {
    let nc = n_classes?;
    if nc < 2 || nc != p.c {
        return None;
    }
    if y.iter().any(|&v| v < 0 || v as usize >= nc) {
        return Some(f64::NAN);
    }
    let eps = f64::EPSILON;
    let mut total = 0.0;
    for (i, &t) in y.iter().enumerate() {
        let r = p.row(i);
        // aeris clip to [1e-15, 1] + row renormalization, then sklearn's clip to [eps, 1 - eps]
        let s: f64 = r.iter().map(|v| v.clamp(1e-15, 1.0)).sum();
        let q = (r[t as usize].clamp(1e-15, 1.0) / s).clamp(eps, 1.0 - eps);
        total -= q.ln();
    }
    Some(total / y.len() as f64)
}

pub fn score_cls(
    metric: ClsMetric,
    y: &[i64],
    pred: &[i64],
    proba: Option<Proba>,
    n_classes: Option<usize>,
    pos_index: i64,
) -> Option<f64> {
    let n = y.len();
    if n == 0 || pred.len() != n {
        return None;
    }
    if metric.needs_proba() {
        let p = match proba {
            Some(p) => p,
            None => return Some(f64::NAN),
        };
        if p.n != n || p.c == 0 {
            return None;
        }
        if p.data.iter().any(|v| v.is_nan()) {
            return Some(f64::NAN); // sklearn check_array rejects NaN
        }
        return match metric {
            ClsMetric::RocAuc | ClsMetric::PrAuc => {
                if pos_index < 0 || pos_index as usize >= p.c {
                    return Some(f64::NAN);
                }
                let s = p.column(pos_index as usize);
                if s.iter().any(|v| !v.is_finite()) {
                    return Some(f64::NAN);
                }
                let pos: Vec<bool> = y.iter().map(|&v| v == pos_index).collect();
                if metric == ClsMetric::RocAuc {
                    Some(auc_binary(&pos, &s))
                } else {
                    average_precision(&pos, &s)
                }
            }
            ClsMetric::RocAucOvr => roc_auc_ovr(y, p, n_classes),
            ClsMetric::LogLoss => log_loss(y, p, n_classes),
            _ => unreachable!(),
        };
    }
    let cm = Confusion::new(y, pred, n_classes.unwrap_or(0))?;
    Some(match metric {
        ClsMetric::Accuracy => (0..cm.size).map(|l| cm.tp(l)).sum::<f64>() / n as f64,
        ClsMetric::BalancedAccuracy => {
            let rec: Vec<f64> = (0..cm.size).filter(|&l| cm.rows[l] > 0.0).map(|l| cm.tp(l) / cm.rows[l]).collect();
            rec.iter().sum::<f64>() / rec.len() as f64
        }
        ClsMetric::F1 => {
            let present = cm.present();
            let has_pos = pos_index >= 0 && present.contains(&(pos_index as usize));
            if present.len() > 2 || (!has_pos && present.len() >= 2) {
                f64::NAN // sklearn raises for average="binary"
            } else if has_pos {
                cm.f1(pos_index as usize)
            } else {
                0.0
            }
        }
        ClsMetric::F1Macro | ClsMetric::F1Weighted => {
            let labels: Vec<usize> = match n_classes {
                Some(k) if k > 0 => (0..k).collect(),
                _ => cm.present(),
            };
            if metric == ClsMetric::F1Macro {
                labels.iter().map(|&l| cm.f1(l)).sum::<f64>() / labels.len() as f64
            } else {
                let w: f64 = labels.iter().map(|&l| cm.row(l)).sum();
                if w == 0.0 {
                    0.0
                } else {
                    labels.iter().map(|&l| cm.f1(l) * cm.row(l)).sum::<f64>() / w
                }
            }
        }
        ClsMetric::Mcc => {
            let ns = n as f64;
            let correct: f64 = (0..cm.size).map(|l| cm.tp(l)).sum();
            let tp_dot: f64 = cm.rows.iter().zip(&cm.cols).map(|(a, b)| a * b).sum();
            let pp: f64 = cm.cols.iter().map(|a| a * a).sum();
            let tt: f64 = cm.rows.iter().map(|a| a * a).sum();
            let cov_ytyp = correct * ns - tp_dot;
            let cov_ypyp = ns * ns - pp;
            let cov_ytyt = ns * ns - tt;
            if cov_ypyp * cov_ytyt == 0.0 {
                0.0
            } else {
                cov_ytyp / (cov_ytyt * cov_ypyp).sqrt()
            }
        }
        _ => unreachable!(),
    })
}

pub fn score_reg(metric: RegMetric, y: &[f64], pred: &[f64]) -> Option<f64> {
    let n = y.len();
    if pred.len() != n {
        return None;
    }
    if n == 0 || y.iter().chain(pred).any(|v| !v.is_finite()) {
        return Some(f64::NAN);
    }
    let nf = n as f64;
    Some(match metric {
        RegMetric::Rmse => (y.iter().zip(pred).map(|(a, b)| (a - b) * (a - b)).sum::<f64>() / nf).sqrt(),
        RegMetric::Mae => y.iter().zip(pred).map(|(a, b)| (a - b).abs()).sum::<f64>() / nf,
        RegMetric::R2 => {
            if n < 2 {
                return Some(f64::NAN);
            }
            let mean = y.iter().sum::<f64>() / nf;
            let num: f64 = y.iter().zip(pred).map(|(a, b)| (a - b) * (a - b)).sum();
            let den: f64 = y.iter().map(|a| (a - mean) * (a - mean)).sum();
            if den == 0.0 {
                if num == 0.0 {
                    1.0
                } else {
                    0.0
                }
            } else {
                1.0 - num / den
            }
        }
        RegMetric::Mape => {
            if y.contains(&0.0) {
                return Some(f64::NAN);
            }
            y.iter().zip(pred).map(|(a, b)| (b - a).abs() / a.abs().max(f64::EPSILON)).sum::<f64>() / nf
        }
        RegMetric::Rmsle => {
            if y.iter().any(|&a| a < 0.0) || pred.iter().any(|&b| b < -1.0) {
                return Some(f64::NAN);
            }
            let s: f64 = y
                .iter()
                .zip(pred)
                .map(|(a, b)| {
                    let d = a.ln_1p() - b.max(0.0).ln_1p();
                    d * d
                })
                .sum();
            (s / nf).sqrt()
        }
    })
}
