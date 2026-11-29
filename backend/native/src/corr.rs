//! Pairwise-complete Pearson/Spearman correlation matrices with pandas `DataFrame.corr` semantics
//! (finite-value mask per pair, average ranks for ties, Spearman ranks recomputed on the pair's
//! complete rows). Pairs are computed in parallel; Spearman avoids per-pair sorting by walking each
//! column's pre-sorted order and skipping rows the partner column is missing.

use rayon::prelude::*;

struct Column<'a> {
    x: &'a [f64],
    finite: Vec<bool>,
    all_finite: bool,
    order: Vec<u32>, // indices of finite values, ascending by value (Spearman only)
}

impl<'a> Column<'a> {
    fn new(x: &'a [f64], need_order: bool) -> Self {
        let finite: Vec<bool> = x.iter().map(|a| a.is_finite()).collect();
        let all_finite = finite.iter().all(|&f| f);
        let order = if need_order {
            let mut o: Vec<u32> = (0..x.len() as u32).filter(|&i| finite[i as usize]).collect();
            o.sort_by(|&a, &b| x[a as usize].total_cmp(&x[b as usize]));
            o
        } else {
            Vec::new()
        };
        Column { x, finite, all_finite, order }
    }
}

/// Welford pass over rows where both columns are finite (pandas `nancorr`).
fn pearson_pair(a: &Column, b: &Column) -> f64 {
    let both = a.all_finite && b.all_finite;
    let (mut nobs, mut mx, mut my, mut sxx, mut syy, mut sxy) = (0.0f64, 0.0, 0.0, 0.0, 0.0, 0.0);
    for i in 0..a.x.len() {
        if !both && !(a.finite[i] && b.finite[i]) {
            continue;
        }
        let (vx, vy) = (a.x[i], b.x[i]);
        nobs += 1.0;
        let dx = vx - mx;
        let dy = vy - my;
        mx += dx / nobs;
        my += dy / nobs;
        sxx += (vx - mx) * dx;
        syy += (vy - my) * dy;
        sxy += (vx - mx) * dy;
    }
    if nobs < 1.0 {
        return f64::NAN;
    }
    let div = (sxx * syy).sqrt();
    if div != 0.0 {
        sxy / div
    } else {
        f64::NAN
    }
}

/// Write average ranks (1-based) of `col` restricted to rows where `keep` holds into `out[row]`.
/// Returns the number of ranked rows.
fn ranks_on_subset(col: &Column, keep: &[bool], keep_all: bool, out: &mut [f64]) -> usize {
    let x = col.x;
    let mut sub: Vec<u32> = Vec::with_capacity(col.order.len());
    if keep_all {
        sub.extend_from_slice(&col.order);
    } else {
        sub.extend(col.order.iter().copied().filter(|&i| keep[i as usize]));
    }
    let m = sub.len();
    let mut s = 0usize;
    while s < m {
        let v = x[sub[s] as usize];
        let mut e = s + 1;
        while e < m && x[sub[e] as usize] == v {
            e += 1;
        }
        let r = (s + 1 + e) as f64 / 2.0; // mean of ranks s+1..=e
        for &i in &sub[s..e] {
            out[i as usize] = r;
        }
        s = e;
    }
    m
}

fn spearman_pair(a: &Column, b: &Column, ra: &mut [f64], rb: &mut [f64]) -> f64 {
    let m = ranks_on_subset(a, &b.finite, b.all_finite, ra);
    ranks_on_subset(b, &a.finite, a.all_finite, rb);
    if m == 0 {
        return f64::NAN;
    }
    let mean = (m as f64 + 1.0) / 2.0;
    let both = a.all_finite && b.all_finite;
    let (mut sxy, mut sxx, mut syy) = (0.0, 0.0, 0.0);
    for i in 0..a.x.len() {
        if !both && !(a.finite[i] && b.finite[i]) {
            continue;
        }
        let vx = ra[i] - mean;
        let vy = rb[i] - mean;
        sxy += vx * vy;
        sxx += vx * vx;
        syy += vy * vy;
    }
    let div = (sxx * syy).sqrt();
    if div != 0.0 {
        sxy / div
    } else {
        f64::NAN
    }
}

/// Symmetric p x p correlation matrix (row-major). `cols` must all have the same length.
pub fn corr_matrix(cols: &[&[f64]], spearman: bool) -> Vec<f64> {
    let p = cols.len();
    let n = cols.first().map_or(0, |c| c.len());
    let prepared: Vec<Column> = cols.par_iter().map(|c| Column::new(c, spearman)).collect();
    let pairs: Vec<(usize, usize)> = (0..p).flat_map(|i| (0..=i).map(move |j| (i, j))).collect();
    let vals: Vec<f64> = if spearman {
        pairs
            .par_iter()
            .map_init(
                || (vec![0.0f64; n], vec![0.0f64; n]),
                |(ra, rb), &(i, j)| spearman_pair(&prepared[i], &prepared[j], ra, rb),
            )
            .collect()
    } else {
        pairs.par_iter().map(|&(i, j)| pearson_pair(&prepared[i], &prepared[j])).collect()
    };
    let mut out = vec![f64::NAN; p * p];
    for (&(i, j), v) in pairs.iter().zip(vals) {
        out[i * p + j] = v;
        out[j * p + i] = v;
    }
    out
}
