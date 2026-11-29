//! Column statistics for the dataset profiler (docs/04 §2): numeric summaries and ordering checks.
//! Semantics mirror the NumPy/SciPy reference in `aeris.core.accel` (linear quantiles, biased skew,
//! Fisher kurtosis, lag-1 Pearson autocorrelation).

/// Summary of the finite values of one column. Fields follow `aeris.data.profile.NumericStats`.
pub struct NumericSummary {
    pub n: usize,
    pub mean: f64,
    pub std: f64, // ddof = 1
    pub min: f64,
    pub quantiles: [f64; 5], // p01, p25, p50, p75, p99
    pub max: f64,
    pub skew: f64,     // NaN when undefined (scipy semantics)
    pub kurtosis: f64, // Fisher; NaN when undefined
    pub zeros: usize,
    pub outliers_iqr: usize,
    pub outliers_z: usize,
}

const QS: [f64; 5] = [0.01, 0.25, 0.5, 0.75, 0.99];
// numpy.finfo(float64).resolution, used by scipy.stats.skew/kurtosis to detect a degenerate variance
const RESOLUTION: f64 = 1e-15;

/// numpy's `_lerp` (method="linear"), including its t >= 0.5 branch for bit-level agreement.
fn lerp(a: f64, b: f64, t: f64) -> f64 {
    let d = b - a;
    if t >= 0.5 {
        b - d * (1.0 - t)
    } else {
        a + d * t
    }
}

/// Linear-interpolated quantile of an ascending slice (numpy default method).
pub fn quantile_sorted(sorted: &[f64], q: f64) -> f64 {
    let n = sorted.len();
    let virt = q * (n as f64 - 1.0);
    let lo = virt.floor();
    let t = virt - lo;
    let i = (lo as usize).min(n - 1);
    let j = (i + 1).min(n - 1);
    lerp(sorted[i], sorted[j], t)
}

pub fn numeric_summary(x: &[f64]) -> Option<NumericSummary> {
    let mut v: Vec<f64> = x.iter().copied().filter(|a| a.is_finite()).collect();
    let n = v.len();
    if n == 0 {
        return None;
    }
    let nf = n as f64;
    let mean = v.iter().sum::<f64>() / nf;
    let (mut m2, mut m3, mut m4) = (0.0, 0.0, 0.0);
    let mut zeros = 0usize;
    for &a in &v {
        let d = a - mean;
        let d2 = d * d;
        m2 += d2;
        m3 += d2 * d;
        m4 += d2 * d2;
        zeros += (a == 0.0) as usize;
    }
    let std = if n > 1 { (m2 / (nf - 1.0)).sqrt() } else { 0.0 };
    let (c2, c3, c4) = (m2 / nf, m3 / nf, m4 / nf);
    let degenerate = c2 <= (RESOLUTION * mean).powi(2);
    let skew = if degenerate { f64::NAN } else { c3 / c2.powf(1.5) };
    let kurtosis = if degenerate { f64::NAN } else { c4 / (c2 * c2) - 3.0 };
    let outliers_z = if std > 0.0 { v.iter().filter(|&&a| ((a - mean) / std).abs() > 3.0).count() } else { 0 };

    v.sort_unstable_by(f64::total_cmp);
    let quantiles = QS.map(|q| quantile_sorted(&v, q));
    let iqr = quantiles[3] - quantiles[1];
    let (lo, hi) = (quantiles[1] - 1.5 * iqr, quantiles[3] + 1.5 * iqr);
    // v is sorted: count the tails with binary searches instead of a full pass
    let below = v.partition_point(|&a| a < lo);
    let above = n - v.partition_point(|&a| a <= hi);
    Some(NumericSummary {
        n,
        mean,
        std,
        min: v[0],
        quantiles,
        max: v[n - 1],
        skew,
        kurtosis,
        zeros,
        outliers_iqr: below + above,
        outliers_z,
    })
}

/// Pearson correlation of x[:-1] and x[1:] (np.corrcoef semantics, clipped to [-1, 1]).
fn lag1_autocorr(x: &[f64]) -> f64 {
    let m = x.len() - 1;
    let a = &x[..m];
    let b = &x[1..];
    let mf = m as f64;
    let ma = a.iter().sum::<f64>() / mf;
    let mb = b.iter().sum::<f64>() / mf;
    let (mut sab, mut saa, mut sbb) = (0.0, 0.0, 0.0);
    for i in 0..m {
        let da = a[i] - ma;
        let db = b[i] - mb;
        sab += da * db;
        saa += da * da;
        sbb += db * db;
    }
    let den = (saa * sbb).sqrt();
    if den == 0.0 {
        return f64::NAN;
    }
    (sab / den).clamp(-1.0, 1.0)
}

/// Ordering signals of one column for `ordering_check`.
/// Returns (eligible, monotonic, lag1_autocorr). A column is eligible when every value is finite
/// and it is not constant; the autocorrelation is only computed for non-monotonic columns.
pub fn ordering_signals(x: &[f64]) -> (bool, bool, f64) {
    if x.len() < 2 || !x.iter().all(|a| a.is_finite()) || x.iter().all(|&a| a == x[0]) {
        return (false, false, f64::NAN);
    }
    let (mut up, mut down) = (true, true);
    for w in x.windows(2) {
        let d = w[1] - w[0];
        up &= d >= 0.0;
        down &= d <= 0.0;
        if !up && !down {
            break;
        }
    }
    if up || down {
        return (true, true, f64::NAN);
    }
    (true, false, lag1_autocorr(x))
}
