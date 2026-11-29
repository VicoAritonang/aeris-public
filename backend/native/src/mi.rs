//! k-NN mutual information estimators with scikit-learn semantics (`feature_selection._mutual_info`):
//! Ross (2014) for continuous x discrete and Kraskov et al. (2004) for continuous x continuous.
//! The caller applies sklearn's scaling and noise first, so inputs are the exact arrays sklearn sees.
//! Neighbor radii use `nextafter(r_k, 0)` and the radius counts use the same comparisons as sklearn's
//! KDTree (squared distances for the Euclidean 1-D case, absolute differences for Chebyshev).

use rayon::prelude::*;

/// Digamma via recurrence to x >= 10 and the asymptotic series (|error| < 1e-16 there).
pub fn digamma(mut x: f64) -> f64 {
    let mut r = 0.0;
    while x < 10.0 {
        r -= 1.0 / x;
        x += 1.0;
    }
    let f = 1.0 / (x * x);
    let t = f
        * (-1.0 / 12.0
            + f * (1.0 / 120.0
                + f * (-1.0 / 252.0 + f * (1.0 / 240.0 + f * (-1.0 / 132.0 + f * (691.0 / 32760.0 - f / 12.0))))));
    r + x.ln() - 0.5 / x + t
}

fn mean_digamma(v: impl Iterator<Item = f64>) -> f64 {
    let (mut s, mut n) = (0.0, 0usize);
    for a in v {
        s += digamma(a);
        n += 1;
    }
    s / n as f64
}

/// np.nextafter(r, 0) for r >= 0
fn next_down(r: f64) -> f64 {
    if r > 0.0 {
        f64::from_bits(r.to_bits() - 1)
    } else {
        r
    }
}

/// k-th smallest |v[p] - v[j]|, j != p, on an ascending slice (k <= len - 1).
fn kth_gap_sorted(v: &[f64], p: usize, k: usize) -> f64 {
    let (mut l, mut r) = (p as isize - 1, p + 1);
    let mut d = 0.0;
    for _ in 0..k {
        let dl = if l >= 0 { v[p] - v[l as usize] } else { f64::INFINITY };
        let dr = if r < v.len() { v[r] - v[p] } else { f64::INFINITY };
        if dl <= dr {
            d = dl;
            l -= 1;
        } else {
            d = dr;
            r += 1;
        }
    }
    d
}

/// k-th neighbor distance as sklearn's brute-force `kneighbors()` reports it: Euclidean ArgKmin on
/// ||x||^2 - 2 x.y + ||y||^2 (not exact), k+1 nearest by (distance, index), the query itself removed
/// (else the last), then sqrt(max(d2, 0)).
fn brute_kth(c: &[f64], g: &[u32], p: usize, k: usize) -> f64 {
    let x = c[g[p] as usize];
    let mut d: Vec<(f64, usize)> = g
        .iter()
        .enumerate()
        .map(|(j, &gi)| {
            let y = c[gi as usize];
            ((-2.0 * (x * y) + y * y) + x * x, j)
        })
        .collect();
    d.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    d.truncate(k + 1);
    match d.iter().position(|&(_, j)| j == p) {
        Some(pos) => {
            d.remove(pos);
        }
        None => {
            d.pop();
        }
    }
    d[k - 1].0.max(0.0).sqrt()
}

/// MI between continuous `c` and discrete codes `d` (0..n_labels). NaN when sklearn would fail.
pub fn mi_cd(c: &[f64], d: &[i64], k: usize) -> f64 {
    let n = c.len();
    if n == 0 || d.len() != n || d.iter().any(|&v| v < 0) {
        return f64::NAN;
    }
    let n_labels = d.iter().max().map_or(0, |&m| m as usize + 1);
    let mut groups: Vec<Vec<u32>> = vec![Vec::new(); n_labels];
    for (i, &l) in d.iter().enumerate() {
        groups[l as usize].push(i as u32);
    }
    let mut radius = vec![0.0f64; n];
    let mut k_all = vec![0.0f64; n];
    let mut counts = vec![0.0f64; n];
    for g in groups.iter_mut().filter(|g| !g.is_empty()) {
        let m = g.len();
        for &i in g.iter() {
            counts[i as usize] = m as f64;
        }
        if m < 2 {
            continue;
        }
        let kl = k.min(m - 1);
        if kl >= m / 2 {
            // sklearn's NearestNeighbors picks brute force here (n_neighbors >= n_samples // 2)
            for (p, &i) in g.iter().enumerate() {
                radius[i as usize] = next_down(brute_kth(c, g, p, kl));
                k_all[i as usize] = kl as f64;
            }
            continue;
        }
        g.sort_unstable_by(|&a, &b| c[a as usize].total_cmp(&c[b as usize]));
        let v: Vec<f64> = g.iter().map(|&i| c[i as usize]).collect();
        for (p, &i) in g.iter().enumerate() {
            radius[i as usize] = next_down(kth_gap_sorted(&v, p, kl));
            k_all[i as usize] = kl as f64;
        }
    }
    let keep: Vec<usize> = (0..n).filter(|&i| counts[i] > 1.0).collect();
    if keep.is_empty() {
        return f64::NAN;
    }
    let mut sorted: Vec<f64> = keep.iter().map(|&i| c[i]).collect();
    sorted.sort_unstable_by(f64::total_cmp);
    let m_all: Vec<f64> = keep
        .par_iter()
        .map(|&i| {
            let (ci, rr) = (c[i], radius[i] * radius[i]);
            let lo = sorted.partition_point(|&v| v < ci && (ci - v) * (ci - v) > rr);
            let hi = sorted.partition_point(|&v| v < ci || (ci - v) * (ci - v) <= rr);
            (hi - lo) as f64
        })
        .collect();
    let ns = keep.len() as f64;
    let mi = digamma(ns) + mean_digamma(keep.iter().map(|&i| k_all[i]))
        - mean_digamma(keep.iter().map(|&i| counts[i]))
        - mean_digamma(m_all.into_iter());
    mi.max(0.0)
}

const LEAF: usize = 12;

/// Static 2-D kd-tree (implicit, median splits) for Chebyshev k-NN.
struct KdTree<'a> {
    x: &'a [f64],
    y: &'a [f64],
    idx: Vec<u32>,
}

impl<'a> KdTree<'a> {
    fn new(x: &'a [f64], y: &'a [f64]) -> Self {
        let mut t = KdTree { x, y, idx: (0..x.len() as u32).collect() };
        let n = t.idx.len();
        t.build(0, n, 0);
        t
    }
    #[inline]
    fn coord(&self, i: u32, axis: usize) -> f64 {
        if axis == 0 {
            self.x[i as usize]
        } else {
            self.y[i as usize]
        }
    }
    fn build(&mut self, lo: usize, hi: usize, depth: usize) {
        if hi - lo <= LEAF {
            return;
        }
        let mid = lo + (hi - lo) / 2;
        let axis = depth % 2;
        let (x, y) = (self.x, self.y);
        let key = |i: &u32| if axis == 0 { x[*i as usize] } else { y[*i as usize] };
        self.idx[lo..hi].select_nth_unstable_by(mid - lo, |a, b| key(a).total_cmp(&key(b)));
        self.build(lo, mid, depth + 1);
        self.build(mid + 1, hi, depth + 1);
    }
    #[inline]
    fn push(best: &mut Vec<f64>, k: usize, d: f64) {
        if best.len() == k {
            if d >= best[k - 1] {
                return;
            }
            best.pop();
        }
        let pos = best.partition_point(|&b| b <= d);
        best.insert(pos, d);
    }
    #[inline]
    fn dist(&self, q: u32, j: u32) -> f64 {
        let dx = (self.x[q as usize] - self.x[j as usize]).abs();
        let dy = (self.y[q as usize] - self.y[j as usize]).abs();
        dx.max(dy)
    }
    fn knn(&self, lo: usize, hi: usize, depth: usize, q: u32, k: usize, best: &mut Vec<f64>) {
        if hi - lo <= LEAF {
            for &j in &self.idx[lo..hi] {
                if j != q {
                    Self::push(best, k, self.dist(q, j));
                }
            }
            return;
        }
        let mid = lo + (hi - lo) / 2;
        let axis = depth % 2;
        let j = self.idx[mid];
        if j != q {
            Self::push(best, k, self.dist(q, j));
        }
        let diff = self.coord(q, axis) - self.coord(j, axis);
        let (near, far) = if diff < 0.0 { ((lo, mid), (mid + 1, hi)) } else { ((mid + 1, hi), (lo, mid)) };
        self.knn(near.0, near.1, depth + 1, q, k, best);
        if best.len() < k || diff.abs() < best[k - 1] {
            self.knn(far.0, far.1, depth + 1, q, k, best);
        }
    }
}

/// #{j : |v_j - q| <= r} on an ascending slice (sklearn Chebyshev KDTree.query_radius count).
fn count_within(sorted: &[f64], q: f64, r: f64) -> usize {
    let lo = sorted.partition_point(|&v| v < q && (q - v).abs() > r);
    let hi = sorted.partition_point(|&v| v < q || (q - v).abs() <= r);
    hi - lo
}

/// MI between two continuous variables (Kraskov estimator 1). NaN when sklearn would fail.
pub fn mi_cc(x: &[f64], y: &[f64], k: usize) -> f64 {
    let n = x.len();
    if y.len() != n || k == 0 || k >= n {
        return f64::NAN;
    }
    let tree = KdTree::new(x, y);
    let mut xs = x.to_vec();
    let mut ys = y.to_vec();
    xs.sort_unstable_by(f64::total_cmp);
    ys.sort_unstable_by(f64::total_cmp);
    let (sx, sy): (f64, f64) = (0..n as u32)
        .into_par_iter()
        .map_init(
            || Vec::with_capacity(k + 1),
            |best, i| {
                best.clear();
                tree.knn(0, n, 0, i, k, best);
                let r = next_down(best[k - 1]);
                let cx = count_within(&xs, x[i as usize], r) as f64; // nx + 1
                let cy = count_within(&ys, y[i as usize], r) as f64;
                (digamma(cx), digamma(cy))
            },
        )
        .reduce(|| (0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1));
    let nf = n as f64;
    let mi = digamma(nf) + digamma(k as f64) - sx / nf - sy / nf;
    mi.max(0.0)
}
