"""Clustering search (docs/07 cluster_search, docs/08 §2 composite score)."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
from sklearn.metrics import adjusted_rand_score

from aeris.eval.metrics import clustering_scores

INDUCTIVE = {"kmeans", "minibatch_kmeans", "gmm", "birch"}
DENSITY = {"dbscan", "hdbscan"}


@dataclass
class ClusterCandidate:
    algorithm: str
    params: dict
    k: int
    labels: np.ndarray
    scores: dict
    bic: float | None = None
    stability_ari: float | None = None
    composite: float | None = None
    model: object | None = None
    notes: list[str] = field(default_factory=list)


def make_clusterer(algo: str, k: int | None, seed: int, params: dict | None = None):
    from sklearn import cluster, mixture

    params = params or {}
    if algo == "kmeans":
        return cluster.KMeans(n_clusters=k, n_init=10, random_state=seed)
    if algo == "minibatch_kmeans":
        return cluster.MiniBatchKMeans(n_clusters=k, n_init=10, random_state=seed)
    if algo == "gmm":
        return mixture.GaussianMixture(n_components=k, covariance_type=params.get("covariance_type", "full"),
                                       random_state=seed, n_init=3)
    if algo == "agglomerative":
        return cluster.AgglomerativeClustering(n_clusters=k, linkage=params.get("linkage", "ward"))
    if algo == "spectral":
        return cluster.SpectralClustering(n_clusters=k, random_state=seed, assign_labels="cluster_qr",
                                          affinity="nearest_neighbors", n_neighbors=10)
    if algo == "birch":
        return cluster.Birch(n_clusters=k)
    if algo == "dbscan":
        return cluster.DBSCAN(eps=params.get("eps", 0.5), min_samples=params.get("min_samples", 5))
    if algo == "hdbscan":
        return cluster.HDBSCAN(min_cluster_size=params.get("min_cluster_size", 5), copy=True)
    raise ValueError(f"unknown clustering algorithm {algo}")


def _fit_labels(model, X) -> np.ndarray:
    if hasattr(model, "fit_predict"):
        return np.asarray(model.fit_predict(X))
    model.fit(X)
    return np.asarray(model.predict(X))


def _dbscan_eps(X: np.ndarray, k: int = 5) -> float:
    from sklearn.neighbors import NearestNeighbors

    nn = NearestNeighbors(n_neighbors=min(k + 1, len(X))).fit(X)
    d, _ = nn.kneighbors(X)
    return float(np.quantile(d[:, -1], 0.9))


def stability(algo: str, X: np.ndarray, k: int | None, labels: np.ndarray, seed: int, params: dict,
              n_boot: int = 5, frac: float = 0.8) -> float:
    rng = np.random.default_rng(seed)
    aris = []
    for b in range(n_boot):
        idx = rng.choice(len(X), int(frac * len(X)), replace=False)
        try:
            m = make_clusterer(algo, k, seed + b + 1, params)
            lb = _fit_labels(m, X[idx])
            aris.append(adjusted_rand_score(labels[idx], lb))
        except Exception:
            continue
    return float(np.mean(aris)) if aris else 0.0


def _rank(vals: list[float | None], higher_better: bool) -> np.ndarray:
    arr = np.array([(-np.inf if v is None else v) * (1 if higher_better else -1) for v in vals], dtype=float)
    order = arr.argsort().argsort().astype(float)
    return order / max(1, len(arr) - 1)


def search(X: np.ndarray, algorithms: list[str], k_range: list[int], seed: int = 42,
           true_labels: np.ndarray | None = None, max_rows_spectral: int = 10000) -> list[ClusterCandidate]:
    cands: list[ClusterCandidate] = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for algo in algorithms:
            if algo == "spectral" and len(X) > max_rows_spectral:
                continue
            if algo == "minibatch_kmeans" and len(X) < 50_000 and "kmeans" in algorithms:
                continue
            if algo in DENSITY:
                params = {"eps": _dbscan_eps(X)} if algo == "dbscan" else {"min_cluster_size": max(5, len(X) // 50)}
                m = make_clusterer(algo, None, seed, params)
                labels = _fit_labels(m, X)
                k = len(set(labels) - {-1})
                if k < 2:
                    continue
                sc = clustering_scores(X, labels, true_labels)
                c = ClusterCandidate(algo, params, k, labels, sc, model=m)
                c.stability_ari = stability(algo, X, None, labels, seed, params)
                cands.append(c)
                continue
            for k in k_range:
                if k >= len(X):
                    continue
                params = {"covariance_type": "full"} if algo == "gmm" else {}
                m = make_clusterer(algo, k, seed, params)
                try:
                    labels = _fit_labels(m, X)
                except Exception:
                    continue
                if len(set(labels)) < 2:
                    continue
                sc = clustering_scores(X, labels, true_labels)
                c = ClusterCandidate(algo, params, k, labels, sc, model=m)
                if algo == "gmm":
                    c.bic = float(m.bic(X))
                c.stability_ari = stability(algo, X, k, labels, seed, params)
                cands.append(c)
    if not cands:
        return cands
    r_sil = _rank([c.scores.get("silhouette") for c in cands], True)
    r_db = _rank([c.scores.get("davies_bouldin") for c in cands], False)
    r_st = _rank([c.stability_ari for c in cands], True)
    for i, c in enumerate(cands):
        c.composite = float(0.5 * r_sil[i] + 0.25 * r_db[i] + 0.25 * r_st[i])
    return cands


def recommend(cands: list[ClusterCandidate]) -> tuple[ClusterCandidate, str]:
    best = max(cands, key=lambda c: (c.composite or 0, c.scores.get("silhouette") or 0))
    gmm = [c for c in cands if c.algorithm == "gmm" and c.bic is not None]
    reason = (f"highest composite score (0.5·rank silhouette + 0.25·rank(−Davies–Bouldin) + 0.25·rank stability): "
              f"{best.algorithm} k={best.k}, silhouette={best.scores.get('silhouette'):.3f}, "
              f"stability ARI={best.stability_ari:.3f}")
    if gmm:
        bg = min(gmm, key=lambda c: c.bic if c.bic is not None else float("inf"))
        reason += f"; GMM BIC prefers k={bg.k}"
    reason += ". Internal indices measure geometric separation and may disagree with domain 'ground truth'."
    return best, reason


class SurrogateClusterer:
    """Inductive surrogate (kNN) for transductive algorithms (docs/10 §1)."""

    def __init__(self, k: int = 15):
        from sklearn.neighbors import KNeighborsClassifier

        self.knn = KNeighborsClassifier(n_neighbors=k)

    def fit(self, X, labels):
        self.knn.fit(X, labels)
        self.agreement_ = float((self.knn.predict(X) == labels).mean())
        return self

    def predict(self, X):
        return self.knn.predict(X)


class ClusterModel:
    """Inference wrapper for clustering: prep + (inductive clusterer | kNN surrogate)."""

    def __init__(self, prep, clusterer, algorithm: str, k: int, surrogate_agreement: float | None = None):
        self.prep = prep
        self.clusterer = clusterer
        self.algorithm = algorithm
        self.k = k
        self.surrogate_agreement = surrogate_agreement

    def predict(self, X):
        Xt = np.asarray(self.prep.transform(X), dtype=float)
        return np.asarray(self.clusterer.predict(Xt))
