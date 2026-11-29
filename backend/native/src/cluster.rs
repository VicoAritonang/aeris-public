//! Silhouette coefficient with scikit-learn `silhouette_score(X, labels)` semantics (euclidean, docs/08 §2).
//!
//! sklearn builds chunked pairwise-distance matrices through BLAS; here every row sums its distances
//! per cluster directly (no n x n buffer), rows in parallel. Distances are computed as differences, not
//! with the dot-product expansion, so values agree with sklearn up to float rounding.

use rayon::prelude::*;

/// `x` is row-major (n, d), `labels` are codes 0..k. None = sklearn raises (fewer than 2 or more than
/// n - 1 labels, non-finite input): the caller runs sklearn to get its error.
pub fn silhouette(x: &[f64], n: usize, d: usize, labels: &[usize], k: usize) -> Option<f64> {
    if n == 0 || labels.len() != n || x.len() != n * d || k < 2 || k >= n {
        return None;
    }
    if x.iter().any(|v| !v.is_finite()) || labels.iter().any(|&l| l >= k) {
        return None;
    }
    let mut counts = vec![0.0f64; k];
    for &l in labels {
        counts[l] += 1.0;
    }
    let total: f64 = (0..n)
        .into_par_iter()
        .map_init(
            || vec![0.0f64; k],
            |sums, i| {
                sums.fill(0.0);
                let xi = &x[i * d..(i + 1) * d];
                for (j, &lj) in labels.iter().enumerate() {
                    let xj = &x[j * d..(j + 1) * d];
                    let mut s = 0.0;
                    for t in 0..d {
                        let diff = xi[t] - xj[t];
                        s += diff * diff;
                    }
                    sums[lj] += s.sqrt();
                }
                let li = labels[i];
                // own cluster of size 1: sklearn divides 0/0 and maps the NaN to 0
                let intra = sums[li] / (counts[li] - 1.0);
                let inter = (0..k)
                    .filter(|&l| l != li && counts[l] > 0.0)
                    .map(|l| sums[l] / counts[l])
                    .fold(f64::INFINITY, f64::min);
                let s = (inter - intra) / intra.max(inter);
                if s.is_finite() {
                    s
                } else {
                    0.0
                }
            },
        )
        .sum();
    Some(total / n as f64)
}
