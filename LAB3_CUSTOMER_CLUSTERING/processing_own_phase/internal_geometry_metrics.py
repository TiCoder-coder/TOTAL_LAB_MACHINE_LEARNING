from __future__ import annotations

from typing import Dict, Optional, Tuple

import matplotlib.cm as cm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.spatial.distance import cdist
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_samples,
    silhouette_score,
)

__all__ = [
    "rate_silhouette",
    "rate_davies_bouldin",
    "rate_calinski_harabasz",
    "evaluate_cohesion",
    "evaluate_separation",
    "plot_silhouette",
    "plot_separation_heatmap",
    "plot_cohesion_bars",
    "outlier_analysis_per_cluster",
    "geometry_evaluation_report",
    "SILHOUETTE_RATING_THRESHOLDS",
    "DAVIES_BOULDIN_RATING_THRESHOLDS",
    "CALINSKI_HARABASZ_RATING_THRESHOLDS",
]

SILHOUETTE_RATING_THRESHOLDS = {
    "rat_te": "S < 0 (rat te, structure khong ton tai)",
    "kem": "0 < S <= 0.25 (kem)",
    "trung_binh": "0.25 < S <= 0.5 (trung binh)",
    "tot": "0.5 < S <= 0.75 (tot)",
    "rat_tot": "S > 0.75 (rat tot)",
}


DAVIES_BOULDIN_RATING_THRESHOLDS = {
    "rat_tot": "DB < 0.5 (rat tot)",
    "tot": "0.5 <= DB < 1.0 (tot)",
    "trung_binh": "1.0 <= DB < 1.5 (trung binh)",
    "kem": "1.5 <= DB < 2.0 (kem)",
    "rat_te": "DB >= 2.0 (rat te)",
}


CALINSKI_HARABASZ_RATING_THRESHOLDS = {
    "rat_tot": "CH/n_samples > 1.0 (rat tot)",
    "tot": "0.5 < CH/n_samples <= 1.0 (tot)",
    "trung_binh": "0.2 < CH/n_samples <= 0.5 (trung binh)",
    "kem": "0.1 < CH/n_samples <= 0.2 (kem)",
    "rat_te": "CH/n_samples <= 0.1 (rat te)",
}


def rate_silhouette(s: float) -> str:
    if pd.isna(s):
        return "unknown"
    if s < 0:
        return "rat_te (S<0)"
    if s <= 0.25:
        return "kem (0<S<=0.25)"
    if s <= 0.5:
        return "trung_binh (0.25<S<=0.5)"
    if s <= 0.75:
        return "tot (0.5<S<=0.75)"
    return "rat_tot (S>0.75)"


def rate_davies_bouldin(db: float) -> str:
    if pd.isna(db):
        return "unknown"
    if db < 0.5:
        return "rat_tot (DB<0.5)"
    if db < 1.0:
        return "tot (0.5<=DB<1.0)"
    if db < 1.5:
        return "trung_binh (1.0<=DB<1.5)"
    if db < 2.0:
        return "kem (1.5<=DB<2.0)"
    return "rat_te (DB>=2.0)"


def rate_calinski_harabasz(ch: float, n_samples: int, n_clusters: int) -> str:
    """5-tier rating cho Calinski-Harabasz (higher = better, normalized by n)."""
    if pd.isna(ch) or n_samples <= 0:
        return "unknown"
    relative = ch / float(n_samples)
    if relative > 1.0:
        return "rat_tot (CH/n>1.0)"
    if relative > 0.5:
        return "tot (0.5<CH/n<=1.0)"
    if relative > 0.2:
        return "trung_binh (0.2<CH/n<=0.5)"
    if relative > 0.1:
        return "kem (0.1<CH/n<=0.2)"
    return "rat_te (CH/n<=0.1)"

def _min_inter_sample_distance(X: np.ndarray, labels: np.ndarray,
                                cluster_a: int, cluster_b: int,
                                max_pairs: int = 50_000) -> float:
    pa = X[labels == cluster_a]
    pb = X[labels == cluster_b]
    if len(pa) == 0 or len(pb) == 0:
        return np.nan

    if len(pa) * len(pb) > max_pairs:
        rng = np.random.default_rng(42)
        if len(pa) > 1000:
            pa = pa[rng.choice(len(pa), 1000, replace=False)]
        if len(pb) > 1000:
            pb = pb[rng.choice(len(pb), 1000, replace=False)]

    dists = cdist(pa, pb, metric="euclidean")
    return float(dists.min())


def evaluate_cohesion(X: np.ndarray, labels: np.ndarray,
                      metric: str = "euclidean"
                      ) -> Tuple[pd.DataFrame, pd.DataFrame]:
    unique_labels = sorted(set(int(l) for l in labels))
    unique_labels_no_noise = [c for c in unique_labels if c != -1]

    sil_samples = silhouette_samples(X, labels, metric=metric)
    sil_samples_df = pd.DataFrame({
        "sample_index": np.arange(len(labels)),
        "cluster": labels,
        "silhouette_sample": sil_samples,
    })

    rows = []
    for c in unique_labels_no_noise:
        mask = labels == c
        cluster_points = X[mask]
        if len(cluster_points) < 2:
            continue

        centroid = cluster_points.mean(axis=0)
        dist_to_centroid = np.linalg.norm(cluster_points - centroid, axis=1)

        rows.append({
            "cluster": c,
            "n_samples": int(mask.sum()),
            "avg_dist_to_centroid": float(dist_to_centroid.mean()),
            "median_dist_to_centroid": float(np.median(dist_to_centroid)),
            "max_dist_to_centroid": float(dist_to_centroid.max()),
            "std_dist_to_centroid": float(dist_to_centroid.std()),
            "wcss": float(np.sum(dist_to_centroid ** 2)),
            "radius_90pct": float(np.percentile(dist_to_centroid, 90)),
            "radius_95pct": float(np.percentile(dist_to_centroid, 95)),
            "avg_silhouette_sample": float(sil_samples[mask].mean()),
            "min_silhouette_sample": float(sil_samples[mask].min()),
        })

    cohesion_df = pd.DataFrame(rows)
    return cohesion_df, sil_samples_df

def evaluate_separation(X: np.ndarray, labels: np.ndarray,
                        metric: str = "euclidean"
                        ) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    unique_labels = sorted(set(int(l) for l in labels))
    unique_labels_no_noise = [c for c in unique_labels if c != -1]

    if len(unique_labels_no_noise) < 2:
        return pd.DataFrame(), np.array([[]]), np.array([])

    centroids = np.array([
        X[labels == c].mean(axis=0) for c in unique_labels_no_noise
    ])
    centroid_dist = cdist(centroids, centroids, metric=metric)

    rows = []
    for i, ci in enumerate(unique_labels_no_noise):
        for j, cj in enumerate(unique_labels_no_noise):
            if i < j:
                rows.append({
                    "cluster_A": ci,
                    "cluster_B": cj,
                    "centroid_distance": float(centroid_dist[i, j]),
                })
                rows[-1]["min_sample_distance"] = _min_inter_sample_distance(
                    X, labels, ci, cj
                )

    separation_df = pd.DataFrame(rows)
    return separation_df, centroid_dist, centroids

def outlier_analysis_per_cluster(X: np.ndarray, labels: np.ndarray,
                                 threshold_pct: float = 95.0
                                 ) -> pd.DataFrame:
    unique_labels = sorted(set(int(l) for l in labels))
    unique_labels_no_noise = [c for c in unique_labels if c != -1]

    rows = []
    for c in unique_labels_no_noise:
        mask = labels == c
        cluster_points = X[mask]
        if len(cluster_points) < 5:
            continue

        centroid = cluster_points.mean(axis=0)
        dist_to_centroid = np.linalg.norm(cluster_points - centroid, axis=1)
        threshold = float(np.percentile(dist_to_centroid, threshold_pct))
        n_outliers = int((dist_to_centroid > threshold).sum())

        rows.append({
            "cluster": c,
            "n_samples": int(mask.sum()),
            f"n_outliers_p{int(threshold_pct)}": n_outliers,
            f"outlier_pct_p{int(threshold_pct)}": round(
                float(n_outliers / mask.sum() * 100), 4
            ),
            "max_distance": float(dist_to_centroid.max()),
            f"p{int(threshold_pct)}_threshold": round(threshold, 4),
            "mean_distance": float(dist_to_centroid.mean()),
        })

    return pd.DataFrame(rows)

def plot_silhouette(X: np.ndarray, labels: np.ndarray,
                    ax: Optional[plt.Axes] = None,
                    n_clusters: Optional[int] = None,
                    split_name: str = "split",
                    ) -> float:
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 6))

    sil_samples = silhouette_samples(X, labels)
    overall = float(sil_samples.mean())
    n_clusters = n_clusters or len(set(labels))

    unique_labels_sorted = sorted(set(int(l) for l in labels))
    unique_labels_sorted = [c for c in unique_labels_sorted if c != -1]

    cmap = cm.get_cmap("nipy_spectral")
    y_lower = 10
    for i, c in enumerate(unique_labels_sorted):
        cluster_sil = sil_samples[labels == c]
        cluster_sil_sorted = np.sort(cluster_sil)
        size = len(cluster_sil_sorted)
        if size == 0:
            continue
        y_upper = y_lower + size

        color = cmap(float(i) / max(n_clusters, 1))
        ax.fill_betweenx(
            np.arange(y_lower, y_upper), 0, cluster_sil_sorted,
            facecolor=color, edgecolor=color, alpha=0.7,
        )
        ax.text(-0.05, y_lower + 0.5 * size, f"C{c}", fontsize=9)
        y_lower = y_upper + 10

    ax.axvline(x=overall, color="red", linestyle="--", linewidth=1.5,
               label=f"Mean S = {overall:.3f} ({rate_silhouette(overall)})")
    ax.set_xlabel("Silhouette coefficient")
    ax.set_ylabel("Cluster label (sorted)")
    ax.set_title(
        f"Silhouette Plot for {split_name} "
        f"(k={n_clusters}, mean S={overall:.3f})",
        fontweight="bold",
    )
    ax.legend(loc="best", fontsize=9)
    ax.set_xlim([-0.1, 1.0])
    ax.grid(alpha=0.2)
    return overall


def plot_separation_heatmap(centroid_dist: np.ndarray,
                             cluster_labels: list,
                             ax: Optional[plt.Axes] = None,
                             split_name: str = "split",
                             ) -> float:
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 6))

    if centroid_dist.size == 0:
        ax.text(0.5, 0.5, "Not enough clusters",
                ha="center", va="center", transform=ax.transAxes)
        return float("nan")

    n = centroid_dist.shape[0]
    mask_upper = np.triu_indices(n, k=1)
    avg_dist = float(centroid_dist[mask_upper].mean())
    min_dist = float(centroid_dist[mask_upper].min())

    sns.heatmap(
        centroid_dist, annot=True, fmt=".2f", cmap="YlGnBu",
        ax=ax, square=True,
        xticklabels=[f"C{l}" for l in cluster_labels],
        yticklabels=[f"C{l}" for l in cluster_labels],
        cbar_kws={"label": "Centroid distance"},
    )
    ax.set_title(
        f"Separation Heatmap ({split_name})\n"
        f"avg={avg_dist:.2f}, min={min_dist:.2f}",
        fontweight="bold",
    )
    return avg_dist


def plot_cohesion_bars(cohesion_df: pd.DataFrame,
                       ax: Optional[plt.Axes] = None,
                       split_name: str = "split",
                       ) -> None:
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 6))

    if len(cohesion_df) == 0:
        ax.text(0.5, 0.5, "No cohesion data", ha="center", va="center",
                transform=ax.transAxes)
        return

    colors = plt.cm.viridis(
        np.linspace(0, 1, max(len(cohesion_df), 1))
    )
    bars = ax.bar(
        [f"C{int(c)}" for c in cohesion_df["cluster"]],
        cohesion_df["avg_dist_to_centroid"],
        yerr=cohesion_df["std_dist_to_centroid"],
        capsize=5, alpha=0.78, color=colors, edgecolor="black", linewidth=0.5,
    )

    overall_avg = float(cohesion_df["avg_dist_to_centroid"].mean())
    ax.axhline(y=overall_avg, color="red", linestyle="--", alpha=0.7,
               label=f"Overall avg = {overall_avg:.2f}")

    ax.set_xlabel("Cluster")
    ax.set_ylabel("Avg distance to centroid")
    ax.set_title(
        f"Cohesion Bar Chart ({split_name})\n"
        f"(lower = tighter cluster; overall avg = {overall_avg:.2f})",
        fontweight="bold",
    )
    ax.legend(loc="best", fontsize=9)
    ax.grid(alpha=0.25, axis="y")


def geometry_evaluation_report(X: np.ndarray, labels: np.ndarray,
                               X_name: str = "data",
                               ) -> Dict:
    labels_int = np.asarray(labels).astype(int)
    n_samples = int(X.shape[0])
    n_clusters_real = len([c for c in set(int(l) for l in labels_int) if c != -1])

    sil = float(silhouette_score(X, labels_int))
    db = float(davies_bouldin_score(X, labels_int))
    ch = float(calinski_harabasz_score(X, labels_int))

    cohesion_df, sil_samples_df = evaluate_cohesion(X, labels_int)
    separation_df, centroid_dist, centroids = evaluate_separation(X, labels_int)

    report = {
        "X_name": X_name,
        "n_samples": n_samples,
        "n_clusters": n_clusters_real,
        "silhouette_score": round(sil, 6),
        "silhouette_rating": rate_silhouette(sil),
        "davies_bouldin_score": round(db, 6),
        "davies_bouldin_rating": rate_davies_bouldin(db),
        "calinski_harabasz_score": round(ch, 6),
        "calinski_harabasz_rating": rate_calinski_harabasz(ch, n_samples, n_clusters_real),
        "cohesion_df": cohesion_df,
        "separation_df": separation_df,
        "silhouette_samples_df": sil_samples_df,
        "centroids": centroids,
        "centroid_distances": centroid_dist,
        "avg_intra_cluster_dist": (
            float(cohesion_df["avg_dist_to_centroid"].mean())
            if len(cohesion_df) > 0 else None
        ),
        "min_inter_cluster_dist": (
            float(separation_df["centroid_distance"].min())
            if len(separation_df) > 0 else None
        ),
        "avg_inter_cluster_dist": (
            float(separation_df["centroid_distance"].mean())
            if len(separation_df) > 0 else None
        ),
    }
    return report

def rating_thresholds_reference_df() -> pd.DataFrame:
    rows = []
    for rating, desc in SILHOUETTE_RATING_THRESHOLDS.items():
        rows.append({
            "metric": "Silhouette",
            "tier_vi": rating,
            "thresholds": desc,
        })
    for rating, desc in DAVIES_BOULDIN_RATING_THRESHOLDS.items():
        rows.append({
            "metric": "Davies-Bouldin",
            "tier_vi": rating,
            "thresholds": desc,
        })
    for rating, desc in CALINSKI_HARABASZ_RATING_THRESHOLDS.items():
        rows.append({
            "metric": "Calinski-Harabasz",
            "tier_vi": rating,
            "thresholds": desc,
        })
    return pd.DataFrame(rows)
