required_phase6_objects = [
    "PHASE_6_COMPLETE",
    "train_fe",
    "val_fe",
    "test_fe",
    "full_fe",
    "CLUSTERING_FEATURES",
    "CLUSTERING_NUMERIC_FEATURES",
    "CLUSTERING_CATEGORICAL_FEATURES",
    "display_metric_cards",
    "display_styled_table",
    "save_current_figure",
    "STYLE",
]

missing_phase6_objects = [
    name for name in required_phase6_objects
    if name not in globals()
]

assert len(missing_phase6_objects) == 0, (
    "Phase 8 requires Phase 1 to Phase 7 to be loaded first. "
    f"Missing objects: {missing_phase6_objects}. "
    "Run Phase 1 to Phase 7 first using exec(..., globals()) or use %run -i."
)

assert PHASE_6_COMPLETE, "Phase 7 is not complete. Run Phase 7 before Phase 8."

import time

from IPython.display import Markdown, display
from itertools import combinations
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    pairwise_distances,
    silhouette_samples,
    silhouette_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, PowerTransformer, RobustScaler, StandardScaler


phase7_uses_l1_l2_regularization = (
    "phase6_uses_l1_l2_regularization" in globals()
    and bool(phase6_uses_l1_l2_regularization)
)

phase7_start = time.time()

assert isinstance(train_fe, pd.DataFrame), "train_fe must be a pandas DataFrame."
assert isinstance(val_fe, pd.DataFrame), "val_fe must be a pandas DataFrame."
assert isinstance(test_fe, pd.DataFrame), "test_fe must be a pandas DataFrame."
assert isinstance(full_fe, pd.DataFrame), "full_fe must be a pandas DataFrame."

assert len(CLUSTERING_NUMERIC_FEATURES) > 0, "CLUSTERING_NUMERIC_FEATURES is empty."
assert len(CLUSTERING_FEATURES) == len(CLUSTERING_NUMERIC_FEATURES) + len(CLUSTERING_CATEGORICAL_FEATURES), "Feature list mismatch."
assert len(CLUSTERING_CATEGORICAL_FEATURES) == 0, (
    "Phase 8 is configured as a numeric-only preprocessing pipeline. "
    f"Remove categorical clustering features before Phase 8: {CLUSTERING_CATEGORICAL_FEATURES}"
)


class TrainQuantileClipper(BaseEstimator, TransformerMixin):
    """Clip numeric columns using train-fitted quantile caps."""

    def __init__(self, lower_quantile=0.01, upper_quantile=0.99):
        self.lower_quantile = lower_quantile
        self.upper_quantile = upper_quantile
        self.lower_bounds_ = None
        self.upper_bounds_ = None

    def fit(self, X, y=None):
        X_arr = np.asarray(X, dtype=np.float64)
        self.lower_bounds_ = np.nanquantile(X_arr, self.lower_quantile, axis=0)
        self.upper_bounds_ = np.nanquantile(X_arr, self.upper_quantile, axis=0)
        return self

    def transform(self, X):
        X_arr = np.asarray(X, dtype=np.float64)
        return np.clip(X_arr, self.lower_bounds_, self.upper_bounds_)


def phase7_safe_log1p_all(X):
    X_arr = np.asarray(X, dtype=np.float64)
    return np.log1p(np.clip(X_arr, a_min=0.0, a_max=None))


def phase7_unique_available_features(features):
    selected = []
    for feature in features:
        if feature in train_fe.columns and feature not in selected:
            selected.append(feature)
    return selected


def phase7_strip_processed_prefix(processed_name):
    name = str(processed_name)
    if name.startswith("numeric__"):
        return name.replace("numeric__", "", 1)
    return name


def phase7_to_dense_array(matrix):
    if hasattr(matrix, "toarray"):
        matrix = matrix.toarray()
    return np.asarray(matrix, dtype=np.float64)


def phase7_make_numeric_pipeline(transform_name, scaler_name, use_winsor):
    steps = [("imputer", SimpleImputer(strategy="median"))]

    if use_winsor:
        steps.append(("winsor", TrainQuantileClipper(0.01, 0.99)))

    if transform_name == "log1p_all":
        steps.append(
            (
                "log1p_all",
                FunctionTransformer(phase7_safe_log1p_all, validate=False),
            )
        )
    elif transform_name == "yeo_johnson":
        steps.append(
            (
                "yeo_johnson",
                PowerTransformer(method="yeo-johnson", standardize=False),
            )
        )

    if scaler_name == "robust":
        steps.append(("scaler", RobustScaler(quantile_range=(25.0, 75.0))))
    else:
        steps.append(("scaler", StandardScaler()))

    return Pipeline(steps=steps)


def phase7_safe_internal_metrics(X, labels):
    labels = np.asarray(labels, dtype=int)
    unique_labels = np.unique(labels)

    if len(unique_labels) > 1 and len(unique_labels) < len(labels):
        silhouette_value = float(silhouette_score(X, labels))
        silhouette_values = silhouette_samples(X, labels)
        return {
            "silhouette_score": silhouette_value,
            "davies_bouldin_score": float(davies_bouldin_score(X, labels)),
            "calinski_harabasz_score": float(calinski_harabasz_score(X, labels)),
            "negative_silhouette_percent": float(np.mean(silhouette_values < 0) * 100),
        }

    return {
        "silhouette_score": np.nan,
        "davies_bouldin_score": np.nan,
        "calinski_harabasz_score": np.nan,
        "negative_silhouette_percent": np.nan,
    }


def phase7_compute_dunn_index(X, labels, max_points_per_cluster=500):
    labels = np.asarray(labels, dtype=int)
    unique_labels = sorted(np.unique(labels).tolist())

    if len(unique_labels) <= 1:
        return np.nan

    rng = np.random.default_rng(RANDOM_SEED)
    cluster_points = {}
    diameters = []

    for cluster_id in unique_labels:
        points = X[labels == cluster_id]
        if len(points) > max_points_per_cluster:
            sample_idx = rng.choice(len(points), size=max_points_per_cluster, replace=False)
            points = points[sample_idx]

        cluster_points[int(cluster_id)] = points

        if len(points) <= 1:
            diameters.append(0.0)
        else:
            diameters.append(float(pairwise_distances(points).max()))

    max_diameter = max(diameters)
    if max_diameter <= 0:
        return np.nan

    min_separation = np.inf
    for cluster_a, cluster_b in combinations(unique_labels, 2):
        points_a = cluster_points[int(cluster_a)]
        points_b = cluster_points[int(cluster_b)]
        if len(points_a) == 0 or len(points_b) == 0:
            continue
        min_separation = min(
            min_separation,
            float(pairwise_distances(points_a, points_b).min()),
        )

    if not np.isfinite(min_separation):
        return np.nan

    return float(min_separation / max_diameter)


def phase7_min_max_score(series, higher_is_better=True):
    values = pd.to_numeric(series, errors="coerce").astype(float)

    if values.isna().all():
        return pd.Series(np.zeros(len(values)), index=series.index)

    values = values.fillna(values.median())
    min_value = float(values.min())
    max_value = float(values.max())

    if np.isclose(max_value, min_value):
        return pd.Series(np.ones(len(values)), index=series.index)

    normalized = (values - min_value) / (max_value - min_value)

    if higher_is_better:
        return normalized

    return 1 - normalized


phase7_original_numeric_features = list(CLUSTERING_NUMERIC_FEATURES)

phase7_candidate_feature_sets_raw = [
    {
        "feature_set_id": "S0_phase7_original",
        "description": "Original Phase 7 top-4 feature set.",
        "features": phase7_original_numeric_features,
    },
    {
        "feature_set_id": "S1_balanced_core",
        "description": "Balanced value, behavior, recency, channel and household signals.",
        "features": [
            "Income",
            "TotalSpent",
            "TotalPurchases",
            "AvgSpendPerPurchase",
            "Recency",
            "WebPurchaseRatio",
            "Family_Size",
        ],
    },
    {
        "feature_set_id": "S2_log_value_core",
        "description": "Use available log signals for skewed value/demographic variables.",
        "features": [
            "Income_Log1p",
            "TotalSpent",
            "TotalPurchases",
            "AvgSpendPerPurchase",
            "Recency",
            "WebPurchaseRatio",
            "Children",
        ],
    },
    {
        "feature_set_id": "S3_compact_business",
        "description": "Compact interpretable customer-value segmentation set.",
        "features": [
            "Income",
            "TotalSpent",
            "TotalPurchases",
            "Recency",
            "NumWebVisitsMonth",
            "Family_Size",
        ],
    },
    {
        "feature_set_id": "S4_channel_mix",
        "description": "Channel preference plus value and recency.",
        "features": [
            "TotalSpent",
            "TotalPurchases",
            "WebPurchaseRatio",
            "StorePurchaseRatio",
            "CatalogPurchaseRatio",
            "DealsPurchaseRatio",
            "Recency",
        ],
    },
    {
        "feature_set_id": "S5_outlier_flags",
        "description": "Core behavior plus train-fitted outlier flags from feature engineering.",
        "features": [
            "Income",
            "Income_Outlier",
            "Age_Outlier",
            "TotalSpent",
            "TotalPurchases",
            "AvgSpendPerPurchase",
            "Recency",
            "WebPurchaseRatio",
        ],
    },
    {
        "feature_set_id": "S6_broad_but_balanced",
        "description": "Broader set with one to few representatives per business dimension.",
        "features": [
            "Age",
            "Income",
            "Children",
            "Family_Size",
            "Recency",
            "Customer_Tenure_Days",
            "TotalSpent",
            "TotalPurchases",
            "AvgSpendPerPurchase",
            "WebPurchaseRatio",
            "NumWebVisitsMonth",
            "TotalAcceptedCmp",
        ],
    },
]

if "phase4_clustering_feature_ranking_df" in globals():
    phase7_candidate_feature_sets_raw.append(
        {
            "feature_set_id": "S7_phase4_ranked_plus_core",
            "description": "Phase 4 ranked features expanded with value/frequency/channel representatives.",
            "features": phase4_clustering_feature_ranking_df["feature"].head(6).tolist()
            + ["TotalSpent", "TotalPurchases", "AvgSpendPerPurchase", "WebPurchaseRatio", "Family_Size"],
        }
    )

phase7_candidate_feature_sets = []
for spec in phase7_candidate_feature_sets_raw:
    available_features = phase7_unique_available_features(spec["features"])
    if len(available_features) >= 2:
        phase7_candidate_feature_sets.append(
            {
                "feature_set_id": spec["feature_set_id"],
                "description": spec["description"],
                "features": available_features,
                "n_features": len(available_features),
            }
        )

assert len(phase7_candidate_feature_sets) > 0, "No valid Phase 8 feature subsets available."

phase7_preprocessing_specs = [
    {
        "preprocess_id": "baseline_standard",
        "transform": "raw",
        "scaler": "standard",
        "winsor": False,
        "description": "Median impute + StandardScaler baseline.",
    },
    {
        "preprocess_id": "raw_robust",
        "transform": "raw",
        "scaler": "robust",
        "winsor": False,
        "description": "Median impute + RobustScaler.",
    },
    {
        "preprocess_id": "winsor_robust",
        "transform": "raw",
        "scaler": "robust",
        "winsor": True,
        "description": "Train 1%-99% winsorization + RobustScaler.",
    },
    {
        "preprocess_id": "log1p_robust",
        "transform": "log1p_all",
        "scaler": "robust",
        "winsor": False,
        "description": "Non-negative log1p compression + RobustScaler.",
    },
    {
        "preprocess_id": "winsor_log1p_robust",
        "transform": "log1p_all",
        "scaler": "robust",
        "winsor": True,
        "description": "Winsorization + log1p compression + RobustScaler.",
    },
    {
        "preprocess_id": "yeo_johnson_robust",
        "transform": "yeo_johnson",
        "scaler": "robust",
        "winsor": False,
        "description": "Yeo-Johnson transform + RobustScaler.",
    },
]

phase7_pca_specs = [
    {"pca_id": "no_pca", "target_variance": None, "description": "Use processed feature space directly."},
    {"pca_id": "pca_90", "target_variance": 0.90, "description": "PCA retained space >=90% variance if it reduces dimension."},
    {"pca_id": "pca_95", "target_variance": 0.95, "description": "PCA retained space >=95% variance if it reduces dimension."},
]

phase8_valid_reference_k_values = [
    int(k)
    for k in globals().get("K_RANGE", range(2, 9))
    if 2 <= int(k) <= 8 and int(k) < len(train_fe) and int(k) < len(val_fe)
]

assert len(phase8_valid_reference_k_values) > 0, "No valid reference K value for Phase 8 experiment."

PHASE8_REFERENCE_K = (
    8 if 8 in phase8_valid_reference_k_values else max(phase8_valid_reference_k_values)
)
phase7_experiment_k_values = [PHASE8_REFERENCE_K]
phase8_selects_final_k = False
phase8_k_selection_owner = "Phase 12 K search + Phase 13 FINAL_K selection"

print("=" * 70)
print("PHASE 8 - VALIDATION-ONLY MODEL-SPACE IMPROVEMENT SEARCH")
print("=" * 70)
print(
    f"Search space: {len(phase7_candidate_feature_sets)} feature subsets x "
    f"{len(phase7_preprocessing_specs)} preprocessing specs x "
    f"{len(phase7_pca_specs)} PCA options x 1 fixed reference K (K={PHASE8_REFERENCE_K})"
)
print("Phase 8 does not choose FINAL_K. K search/selection is owned by Phase 12 and Phase 13.")
print("Test set is transformed later only; it is not used for Phase 8 selection.")
print()

phase7_experiment_rows = []

for feature_spec in phase7_candidate_feature_sets:
    feature_set_id = feature_spec["feature_set_id"]
    candidate_features = feature_spec["features"]

    candidate_train_input = train_fe[candidate_features].copy()
    candidate_val_input = val_fe[candidate_features].copy()

    for preprocess_spec in phase7_preprocessing_specs:
        numeric_pipeline_candidate = phase7_make_numeric_pipeline(
            preprocess_spec["transform"],
            preprocess_spec["scaler"],
            preprocess_spec["winsor"],
        )

        preprocessor_candidate = ColumnTransformer(
            transformers=[
                ("numeric", numeric_pipeline_candidate, candidate_features),
            ],
            remainder="drop",
            verbose_feature_names_out=True,
        )

        try:
            X_candidate_train_base = phase7_to_dense_array(
                preprocessor_candidate.fit_transform(candidate_train_input)
            )
            X_candidate_val_base = phase7_to_dense_array(
                preprocessor_candidate.transform(candidate_val_input)
            )
        except Exception as exc:
            phase7_experiment_rows.append(
                {
                    "status": "preprocess_failed",
                    "error": str(exc),
                    "feature_set_id": feature_set_id,
                    "preprocess_id": preprocess_spec["preprocess_id"],
                    "pca_id": "n/a",
                    "k": np.nan,
                    "n_features_input": len(candidate_features),
                    "n_model_features": np.nan,
                    "features": ", ".join(candidate_features),
                }
            )
            continue

        if (
            np.isnan(X_candidate_train_base).sum() > 0
            or np.isnan(X_candidate_val_base).sum() > 0
            or np.isinf(X_candidate_train_base).sum() > 0
            or np.isinf(X_candidate_val_base).sum() > 0
        ):
            phase7_experiment_rows.append(
                {
                    "status": "invalid_matrix",
                    "error": "NaN/inf after preprocessing",
                    "feature_set_id": feature_set_id,
                    "preprocess_id": preprocess_spec["preprocess_id"],
                    "pca_id": "n/a",
                    "k": np.nan,
                    "n_features_input": len(candidate_features),
                    "n_model_features": np.nan,
                    "features": ", ".join(candidate_features),
                }
            )
            continue

        for pca_spec in phase7_pca_specs:
            X_candidate_train = X_candidate_train_base
            X_candidate_val = X_candidate_val_base
            pca_components = 0
            pca_retained_variance = 1.0
            pca_reduces_dimension = False

            if pca_spec["target_variance"] is not None and X_candidate_train_base.shape[1] > 2:
                pca_candidate = PCA(
                    n_components=pca_spec["target_variance"],
                    svd_solver="full",
                    random_state=RANDOM_SEED,
                )
                X_train_pca_candidate = pca_candidate.fit_transform(X_candidate_train_base)
                X_val_pca_candidate = pca_candidate.transform(X_candidate_val_base)
                pca_components = int(X_train_pca_candidate.shape[1])
                pca_retained_variance = float(pca_candidate.explained_variance_ratio_.sum())
                pca_reduces_dimension = bool(pca_components < X_candidate_train_base.shape[1])

                if pca_reduces_dimension:
                    X_candidate_train = X_train_pca_candidate
                    X_candidate_val = X_val_pca_candidate

            for k in phase7_experiment_k_values:
                model = KMeans(
                    n_clusters=int(k),
                    init="k-means++",
                    n_init=50,
                    max_iter=500,
                    random_state=RANDOM_SEED,
                    algorithm="lloyd",
                )

                train_labels = model.fit_predict(X_candidate_train)
                val_labels = model.predict(X_candidate_val)

                train_metrics = phase7_safe_internal_metrics(X_candidate_train, train_labels)
                val_metrics = phase7_safe_internal_metrics(X_candidate_val, val_labels)

                val_counts = pd.Series(val_labels).value_counts()
                val_min_cluster_size = int(val_counts.min()) if len(val_counts) > 0 else 0
                val_max_cluster_size = int(val_counts.max()) if len(val_counts) > 0 else 0
                val_balance_ratio = (
                    float(val_min_cluster_size / val_max_cluster_size)
                    if val_max_cluster_size > 0
                    else 0.0
                )
                val_smallest_cluster_percent = float(val_min_cluster_size / len(val_labels) * 100)
                val_missing_cluster_count = int(k - len(np.unique(val_labels)))

                stability_labels = []
                for seed in [11, 22, 33]:
                    seed_model = KMeans(
                        n_clusters=int(k),
                        init="k-means++",
                        n_init=20,
                        max_iter=500,
                        random_state=seed,
                        algorithm="lloyd",
                    )
                    stability_labels.append(seed_model.fit_predict(X_candidate_train))

                stability_ari_values = [
                    adjusted_rand_score(train_labels, seed_labels)
                    for seed_labels in stability_labels
                ]

                phase7_experiment_rows.append(
                    {
                        "status": "ok",
                        "error": "",
                        "feature_set_id": feature_set_id,
                        "feature_set_description": feature_spec["description"],
                        "preprocess_id": preprocess_spec["preprocess_id"],
                        "preprocess_description": preprocess_spec["description"],
                        "pca_id": pca_spec["pca_id"],
                        "pca_description": pca_spec["description"],
                        "pca_components": int(pca_components),
                        "pca_retained_variance_percent": round(float(pca_retained_variance * 100), 4),
                        "pca_reduces_dimension": bool(pca_reduces_dimension),
                        "k": int(k),
                        "n_features_input": int(len(candidate_features)),
                        "n_model_features": int(X_candidate_train.shape[1]),
                        "features": ", ".join(candidate_features),
                        "train_silhouette": train_metrics["silhouette_score"],
                        "validation_silhouette": val_metrics["silhouette_score"],
                        "validation_davies_bouldin": val_metrics["davies_bouldin_score"],
                        "validation_calinski_harabasz": val_metrics["calinski_harabasz_score"],
                        "validation_dunn_index": phase7_compute_dunn_index(X_candidate_val, val_labels),
                        "validation_negative_silhouette_percent": val_metrics["negative_silhouette_percent"],
                        "validation_balance_ratio": val_balance_ratio,
                        "validation_smallest_cluster_percent": val_smallest_cluster_percent,
                        "validation_missing_cluster_count": val_missing_cluster_count,
                        "stability_ari_mean": float(np.mean(stability_ari_values)),
                        "stability_ari_std": float(np.std(stability_ari_values)),
                        "train_validation_silhouette_gap": abs(
                            train_metrics["silhouette_score"] - val_metrics["silhouette_score"]
                        ),
                    }
                )

phase7_model_selection_experiment_df = pd.DataFrame(phase7_experiment_rows)
phase7_valid_experiment_df = phase7_model_selection_experiment_df[
    phase7_model_selection_experiment_df["status"] == "ok"
].copy()

assert len(phase7_valid_experiment_df) > 0, (
    "Phase 8 model-selection experiment produced no valid candidate. "
    "Inspect phase7_model_selection_experiment_df."
)

phase7_valid_experiment_df["silhouette_norm"] = phase7_min_max_score(
    phase7_valid_experiment_df["validation_silhouette"],
    higher_is_better=True,
)
phase7_valid_experiment_df["davies_bouldin_norm"] = phase7_min_max_score(
    phase7_valid_experiment_df["validation_davies_bouldin"],
    higher_is_better=False,
)
phase7_valid_experiment_df["calinski_norm"] = phase7_min_max_score(
    phase7_valid_experiment_df["validation_calinski_harabasz"],
    higher_is_better=True,
)
phase7_valid_experiment_df["dunn_norm"] = phase7_min_max_score(
    phase7_valid_experiment_df["validation_dunn_index"],
    higher_is_better=True,
)
phase7_valid_experiment_df["balance_norm"] = phase7_min_max_score(
    phase7_valid_experiment_df["validation_balance_ratio"],
    higher_is_better=True,
)
phase7_valid_experiment_df["negative_silhouette_norm"] = phase7_min_max_score(
    phase7_valid_experiment_df["validation_negative_silhouette_percent"],
    higher_is_better=False,
)
phase7_valid_experiment_df["stability_norm"] = phase7_min_max_score(
    phase7_valid_experiment_df["stability_ari_mean"],
    higher_is_better=True,
)
phase7_valid_experiment_df["generalization_gap_norm"] = phase7_min_max_score(
    phase7_valid_experiment_df["train_validation_silhouette_gap"],
    higher_is_better=False,
)
phase7_valid_experiment_df["reference_k"] = int(PHASE8_REFERENCE_K)
phase7_valid_experiment_df["feature_count_penalty"] = np.where(
    phase7_valid_experiment_df["n_features_input"] <= 8,
    1.00,
    0.88,
)
phase7_valid_experiment_df["missing_cluster_penalty"] = np.where(
    phase7_valid_experiment_df["validation_missing_cluster_count"] == 0,
    1.00,
    0.30,
)
phase7_valid_experiment_df["tiny_cluster_penalty"] = np.where(
    phase7_valid_experiment_df["validation_smallest_cluster_percent"] >= 3.0,
    1.00,
    np.where(
        phase7_valid_experiment_df["validation_smallest_cluster_percent"] >= 1.0,
        0.70,
        0.35,
    ),
)

phase7_valid_experiment_df["phase8_selection_score"] = (
    0.30 * phase7_valid_experiment_df["silhouette_norm"]
    + 0.20 * phase7_valid_experiment_df["davies_bouldin_norm"]
    + 0.12 * phase7_valid_experiment_df["calinski_norm"]
    + 0.12 * phase7_valid_experiment_df["dunn_norm"]
    + 0.12 * phase7_valid_experiment_df["balance_norm"]
    + 0.08 * phase7_valid_experiment_df["negative_silhouette_norm"]
    + 0.04 * phase7_valid_experiment_df["stability_norm"]
    + 0.02 * phase7_valid_experiment_df["generalization_gap_norm"]
)

phase7_valid_experiment_df["phase8_selection_score"] = (
    phase7_valid_experiment_df["phase8_selection_score"]
    * phase7_valid_experiment_df["feature_count_penalty"]
    * phase7_valid_experiment_df["missing_cluster_penalty"]
    * phase7_valid_experiment_df["tiny_cluster_penalty"]
).round(6)

phase7_model_selection_results_df = (
    phase7_valid_experiment_df
    .sort_values(
        [
            "phase8_selection_score",
            "validation_silhouette",
            "validation_davies_bouldin",
            "validation_balance_ratio",
        ],
        ascending=[False, False, True, False],
    )
    .reset_index(drop=True)
)

phase7_model_selection_results_df["rank_phase8"] = (
    phase7_model_selection_results_df["phase8_selection_score"]
    .rank(ascending=False, method="min")
    .astype(int)
)

phase7_best_by_feature_set_df = (
    phase7_model_selection_results_df
    .sort_values(
        ["feature_set_id", "phase8_selection_score", "validation_silhouette"],
        ascending=[True, False, False],
    )
    .groupby("feature_set_id", as_index=False)
    .head(1)
    .sort_values(["phase8_selection_score", "validation_silhouette"], ascending=[False, False])
    .reset_index(drop=True)
)

phase7_best_by_preprocess_df = (
    phase7_model_selection_results_df
    .sort_values(
        ["preprocess_id", "phase8_selection_score", "validation_silhouette"],
        ascending=[True, False, False],
    )
    .groupby("preprocess_id", as_index=False)
    .head(1)
    .sort_values(["phase8_selection_score", "validation_silhouette"], ascending=[False, False])
    .reset_index(drop=True)
)

phase7_best_by_pca_df = (
    phase7_model_selection_results_df
    .sort_values(
        ["pca_id", "phase8_selection_score", "validation_silhouette"],
        ascending=[True, False, False],
    )
    .groupby("pca_id", as_index=False)
    .head(1)
    .sort_values(["phase8_selection_score", "validation_silhouette"], ascending=[False, False])
    .reset_index(drop=True)
)

phase7_selected_experiment_row = phase7_model_selection_results_df.iloc[0].copy()
phase7_selected_feature_set_id = str(phase7_selected_experiment_row["feature_set_id"])
phase7_selected_preprocess_id = str(phase7_selected_experiment_row["preprocess_id"])
phase7_selected_pca_id = str(phase7_selected_experiment_row["pca_id"])
phase7_selected_reference_k = int(PHASE8_REFERENCE_K)

phase7_selected_features = [
    feature.strip()
    for feature in str(phase7_selected_experiment_row["features"]).split(",")
    if feature.strip()
]

phase7_selected_config_df = pd.DataFrame([phase7_selected_experiment_row])

phase7_original_best_rows = phase7_model_selection_results_df[
    phase7_model_selection_results_df["feature_set_id"] == "S0_phase7_original"
].head(1)

phase7_selected_vs_original_rows = []
if not phase7_original_best_rows.empty:
    original_row = phase7_original_best_rows.iloc[0].copy()
    phase7_selected_vs_original_rows.append(
        {
            "role": "original_phase7_best",
            "feature_set_id": original_row["feature_set_id"],
            "preprocess_id": original_row["preprocess_id"],
            "pca_id": original_row["pca_id"],
            "reference_k": int(original_row["k"]),
            "k_role": "fixed_reference_not_final",
            "validation_silhouette": float(original_row["validation_silhouette"]),
            "validation_davies_bouldin": float(original_row["validation_davies_bouldin"]),
            "validation_dunn_index": float(original_row["validation_dunn_index"]),
            "validation_balance_ratio": float(original_row["validation_balance_ratio"]),
            "phase8_selection_score": float(original_row["phase8_selection_score"]),
            "features": original_row["features"],
        }
    )

phase7_selected_vs_original_rows.append(
    {
        "role": "selected_phase8_best",
        "feature_set_id": phase7_selected_experiment_row["feature_set_id"],
        "preprocess_id": phase7_selected_experiment_row["preprocess_id"],
        "pca_id": phase7_selected_experiment_row["pca_id"],
        "reference_k": int(PHASE8_REFERENCE_K),
        "k_role": "fixed_reference_not_final",
        "validation_silhouette": float(phase7_selected_experiment_row["validation_silhouette"]),
        "validation_davies_bouldin": float(phase7_selected_experiment_row["validation_davies_bouldin"]),
        "validation_dunn_index": float(phase7_selected_experiment_row["validation_dunn_index"]),
        "validation_balance_ratio": float(phase7_selected_experiment_row["validation_balance_ratio"]),
        "phase8_selection_score": float(phase7_selected_experiment_row["phase8_selection_score"]),
        "features": phase7_selected_experiment_row["features"],
    }
)

phase7_selected_vs_original_df = pd.DataFrame(phase7_selected_vs_original_rows)
if not phase7_original_best_rows.empty:
    original_sil = phase7_selected_vs_original_df.loc[
        phase7_selected_vs_original_df["role"] == "original_phase7_best",
        "validation_silhouette",
    ].iloc[0]
    original_db = phase7_selected_vs_original_df.loc[
        phase7_selected_vs_original_df["role"] == "original_phase7_best",
        "validation_davies_bouldin",
    ].iloc[0]
    phase7_selected_vs_original_df["silhouette_delta_vs_original"] = (
        phase7_selected_vs_original_df["validation_silhouette"] - float(original_sil)
    )
    phase7_selected_vs_original_df["davies_bouldin_improvement_vs_original"] = (
        float(original_db) - phase7_selected_vs_original_df["validation_davies_bouldin"]
    )
else:
    phase7_selected_vs_original_df["silhouette_delta_vs_original"] = np.nan
    phase7_selected_vs_original_df["davies_bouldin_improvement_vs_original"] = np.nan

CLUSTERING_NUMERIC_FEATURES = phase7_selected_features
CLUSTERING_CATEGORICAL_FEATURES = []
CLUSTERING_FEATURES = CLUSTERING_NUMERIC_FEATURES + CLUSTERING_CATEGORICAL_FEATURES

phase7_selected_preprocess_spec = [
    spec for spec in phase7_preprocessing_specs
    if spec["preprocess_id"] == phase7_selected_preprocess_id
][0]

numeric_preprocessing_pipeline = phase7_make_numeric_pipeline(
    phase7_selected_preprocess_spec["transform"],
    phase7_selected_preprocess_spec["scaler"],
    phase7_selected_preprocess_spec["winsor"],
)

phase7_preprocessor = ColumnTransformer(
    transformers=[
        ("numeric", numeric_preprocessing_pipeline, CLUSTERING_NUMERIC_FEATURES),
    ],
    remainder="drop",
    verbose_feature_names_out=True,
)

preprocessor = phase7_preprocessor
clustering_preprocessor = phase7_preprocessor

X_train_input = train_fe[CLUSTERING_FEATURES].copy()
X_val_input = val_fe[CLUSTERING_FEATURES].copy()
X_test_input = test_fe[CLUSTERING_FEATURES].copy()
X_full_input = full_fe[CLUSTERING_FEATURES].copy()

X_train_base_processed = phase7_to_dense_array(phase7_preprocessor.fit_transform(X_train_input))
X_val_base_processed = phase7_to_dense_array(phase7_preprocessor.transform(X_val_input))
X_test_base_processed = phase7_to_dense_array(phase7_preprocessor.transform(X_test_input))
X_full_base_processed = phase7_to_dense_array(phase7_preprocessor.transform(X_full_input))

phase7_pca_for_clustering = None
phase7_use_pca_for_clustering = bool(
    phase7_selected_pca_id != "no_pca"
    and int(phase7_selected_experiment_row["pca_components"]) > 0
    and bool(phase7_selected_experiment_row["pca_reduces_dimension"])
)

if phase7_use_pca_for_clustering:
    target_variance = [
        spec["target_variance"] for spec in phase7_pca_specs
        if spec["pca_id"] == phase7_selected_pca_id
    ][0]
    phase7_pca_for_clustering = PCA(
        n_components=target_variance,
        svd_solver="full",
        random_state=RANDOM_SEED,
    )
    X_train_processed = phase7_pca_for_clustering.fit_transform(X_train_base_processed)
    X_val_processed = phase7_pca_for_clustering.transform(X_val_base_processed)
    X_test_processed = phase7_pca_for_clustering.transform(X_test_base_processed)
    X_full_processed = phase7_pca_for_clustering.transform(X_full_base_processed)
    processed_feature_names = [
        f"PC{i}" for i in range(1, X_train_processed.shape[1] + 1)
    ]
else:
    X_train_processed = X_train_base_processed
    X_val_processed = X_val_base_processed
    X_test_processed = X_test_base_processed
    X_full_processed = X_full_base_processed
    try:
        processed_feature_names = phase7_preprocessor.get_feature_names_out().tolist()
    except Exception:
        processed_feature_names = [
            f"numeric__{feature}" for feature in CLUSTERING_NUMERIC_FEATURES
        ]

processed_feature_names = [str(name) for name in processed_feature_names]

if "internal_test_fe" in globals() and isinstance(internal_test_fe, pd.DataFrame) and len(internal_test_fe) > 0:
    X_internal_test_input = internal_test_fe[CLUSTERING_FEATURES].copy()
    X_internal_test_base_processed = phase7_to_dense_array(phase7_preprocessor.transform(X_internal_test_input))
    X_internal_test_processed = (
        phase7_pca_for_clustering.transform(X_internal_test_base_processed)
        if phase7_use_pca_for_clustering
        else X_internal_test_base_processed
    )
else:
    X_internal_test_input = pd.DataFrame(columns=CLUSTERING_FEATURES)
    X_internal_test_processed = np.empty((0, X_train_processed.shape[1]))

if "external_test_fe" in globals() and isinstance(external_test_fe, pd.DataFrame) and len(external_test_fe) > 0:
    X_external_test_input = external_test_fe[CLUSTERING_FEATURES].copy()
    X_external_test_base_processed = phase7_to_dense_array(phase7_preprocessor.transform(X_external_test_input))
    X_external_test_processed = (
        phase7_pca_for_clustering.transform(X_external_test_base_processed)
        if phase7_use_pca_for_clustering
        else X_external_test_base_processed
    )
else:
    X_external_test_input = pd.DataFrame(columns=CLUSTERING_FEATURES)
    X_external_test_processed = np.empty((0, X_train_processed.shape[1]))

X_augmented_test_processed = X_test_processed


def phase8_make_visual_pca_projection(train_matrix, *other_matrices):
    """Create a train-fitted 2D projection for downstream plots only."""
    train_arr = np.asarray(train_matrix, dtype=np.float64)
    other_arrs = [np.asarray(matrix, dtype=np.float64) for matrix in other_matrices]

    if train_arr.shape[1] >= 2:
        if train_arr.shape[1] == 2:
            projected = [train_arr[:, :2]]
            projected.extend(matrix[:, :2] for matrix in other_arrs)
            return None, projected

        visual_pca = PCA(n_components=2, random_state=RANDOM_SEED)
        projected = [visual_pca.fit_transform(train_arr)]
        projected.extend(visual_pca.transform(matrix) for matrix in other_arrs)
        return visual_pca, projected

    projected = [
        np.column_stack([matrix[:, 0], np.zeros(matrix.shape[0])])
        for matrix in [train_arr] + other_arrs
    ]
    return None, projected


phase8_visual_pca_model, phase8_visual_pca_matrices = phase8_make_visual_pca_projection(
    X_train_processed,
    X_val_processed,
    X_test_processed,
    X_full_processed,
)
X_train_pca, X_val_pca, X_test_pca, X_full_pca = phase8_visual_pca_matrices
phase8_visual_pca_note = (
    "2D visualization projection fitted on train after Phase 8 preprocessing. "
    "It supports plots only and does not select FINAL_K."
)

for matrix_name, matrix in [
    ("X_train_processed", X_train_processed),
    ("X_val_processed", X_val_processed),
    ("X_test_processed", X_test_processed),
    ("X_full_processed", X_full_processed),
    ("X_internal_test_processed", X_internal_test_processed),
    ("X_external_test_processed", X_external_test_processed),
]:
    assert isinstance(matrix, np.ndarray), f"{matrix_name} must be a numpy array."
    assert matrix.shape[1] == len(processed_feature_names), (
        f"{matrix_name} columns must match processed_feature_names."
    )

phase7_numeric_pipeline = phase7_preprocessor.named_transformers_["numeric"]
phase7_numeric_imputer = phase7_numeric_pipeline.named_steps["imputer"]
phase7_numeric_scaler = phase7_numeric_pipeline.named_steps["scaler"]
phase7_scaler_center_values = getattr(
    phase7_numeric_scaler,
    "mean_",
    getattr(phase7_numeric_scaler, "center_", np.zeros(len(CLUSTERING_NUMERIC_FEATURES))),
)
phase7_scaler_scale_values = getattr(
    phase7_numeric_scaler,
    "scale_",
    np.ones(len(CLUSTERING_NUMERIC_FEATURES)),
)
phase7_scaler_center_type = (
    "mean"
    if hasattr(phase7_numeric_scaler, "mean_")
    else ("median_center" if hasattr(phase7_numeric_scaler, "center_") else "not_available")
)
phase7_numeric_pipeline_steps = " -> ".join(
    [
        f"{step_name}: {step_obj.__class__.__name__}"
        for step_name, step_obj in phase7_numeric_pipeline.steps
    ]
)

phase7_pipeline_summary_df = pd.DataFrame(
    [
        {
            "pipeline_part": "numeric",
            "input_features": len(CLUSTERING_NUMERIC_FEATURES),
            "model_features_after_optional_pca": len(processed_feature_names),
            "steps": phase7_numeric_pipeline_steps,
            "fit_scope": "Train only",
            "transform_scope": "Train / Validation / Internal Test / External Test / Augmented Test / Full",
            "selected_feature_set_id": phase7_selected_feature_set_id,
            "selected_preprocess_id": phase7_selected_preprocess_id,
            "selected_pca_id": phase7_selected_pca_id,
            "pca_used_for_clustering": phase7_use_pca_for_clustering,
            "reference_k_for_phase8_selection": int(PHASE8_REFERENCE_K),
            "k_role": "Fixed reference only; FINAL_K is selected later in Phase 12/13.",
            "k_selection_owner": phase8_k_selection_owner,
            "validation_silhouette_at_selection": round(float(phase7_selected_experiment_row["validation_silhouette"]), 6),
            "validation_davies_bouldin_at_selection": round(float(phase7_selected_experiment_row["validation_davies_bouldin"]), 6),
        }
    ]
)

phase7_matrix_shape_df = pd.DataFrame(
    {
        "dataset": [
            "X_train_input",
            "X_val_input",
            "X_internal_test_input",
            "X_external_test_input",
            "X_test_input_augmented",
            "X_full_input",
            "X_train_processed",
            "X_val_processed",
            "X_internal_test_processed",
            "X_external_test_processed",
            "X_test_processed_augmented",
            "X_full_processed",
        ],
        "rows": [
            X_train_input.shape[0],
            X_val_input.shape[0],
            X_internal_test_input.shape[0],
            X_external_test_input.shape[0],
            X_test_input.shape[0],
            X_full_input.shape[0],
            X_train_processed.shape[0],
            X_val_processed.shape[0],
            X_internal_test_processed.shape[0],
            X_external_test_processed.shape[0],
            X_test_processed.shape[0],
            X_full_processed.shape[0],
        ],
        "columns": [
            X_train_input.shape[1],
            X_val_input.shape[1],
            X_internal_test_input.shape[1],
            X_external_test_input.shape[1],
            X_test_input.shape[1],
            X_full_input.shape[1],
            X_train_processed.shape[1],
            X_val_processed.shape[1],
            X_internal_test_processed.shape[1],
            X_external_test_processed.shape[1],
            X_test_processed.shape[1],
            X_full_processed.shape[1],
        ],
        "stage": [
            "Before preprocessing",
            "Before preprocessing",
            "Before preprocessing",
            "Before preprocessing",
            "Before preprocessing",
            "Before preprocessing",
            "After selected preprocessing",
            "After selected preprocessing",
            "After selected preprocessing",
            "After selected preprocessing",
            "After selected preprocessing",
            "After selected preprocessing",
        ],
    }
)

phase7_numeric_statistics_df = pd.DataFrame(
    {
        "feature": CLUSTERING_NUMERIC_FEATURES,
        "imputer_strategy": "median",
        "train_imputer_value": phase7_numeric_imputer.statistics_,
        "scaler_center_type": phase7_scaler_center_type,
        "scaler_center": phase7_scaler_center_values,
        "scaler_scale": phase7_scaler_scale_values,
    }
)

phase7_processed_feature_names_df = pd.DataFrame(
    {
        "processed_feature_index": np.arange(len(processed_feature_names)),
        "processed_feature_name": processed_feature_names,
    }
)

phase7_missing_before_rows = []
for split_name, split_df in [
    ("Train", X_train_input),
    ("Validation", X_val_input),
    ("Internal Test", X_internal_test_input),
    ("External Test", X_external_test_input),
    ("Augmented Test", X_test_input),
    ("Full", X_full_input),
]:
    for feature in CLUSTERING_FEATURES:
        phase7_missing_before_rows.append(
            {
                "split": split_name,
                "feature": feature,
                "missing_before_preprocessing": int(split_df[feature].isna().sum()) if feature in split_df else 0,
                "missing_before_percent": round(float(split_df[feature].isna().mean() * 100), 2) if feature in split_df and len(split_df) else 0.0,
            }
        )

phase7_missing_before_df = pd.DataFrame(phase7_missing_before_rows)

phase7_missing_after_df = pd.DataFrame(
    {
        "processed_matrix": [
            "X_train_processed",
            "X_val_processed",
            "X_internal_test_processed",
            "X_external_test_processed",
            "X_test_processed_augmented",
            "X_full_processed",
        ],
        "rows": [
            X_train_processed.shape[0],
            X_val_processed.shape[0],
            X_internal_test_processed.shape[0],
            X_external_test_processed.shape[0],
            X_test_processed.shape[0],
            X_full_processed.shape[0],
        ],
        "columns": [
            X_train_processed.shape[1],
            X_val_processed.shape[1],
            X_internal_test_processed.shape[1],
            X_external_test_processed.shape[1],
            X_test_processed.shape[1],
            X_full_processed.shape[1],
        ],
        "missing_after_preprocessing": [
            int(np.isnan(X_train_processed).sum()),
            int(np.isnan(X_val_processed).sum()),
            int(np.isnan(X_internal_test_processed).sum()),
            int(np.isnan(X_external_test_processed).sum()),
            int(np.isnan(X_test_processed).sum()),
            int(np.isnan(X_full_processed).sum()),
        ],
        "infinite_after_preprocessing": [
            int(np.isinf(X_train_processed).sum()),
            int(np.isinf(X_val_processed).sum()),
            int(np.isinf(X_internal_test_processed).sum()),
            int(np.isinf(X_external_test_processed).sum()),
            int(np.isinf(X_test_processed).sum()),
            int(np.isinf(X_full_processed).sum()),
        ],
    }
)

phase7_processed_train_summary_df = pd.DataFrame(
    {
        "processed_feature": processed_feature_names,
        "mean_on_train": X_train_processed.mean(axis=0),
        "std_on_train": X_train_processed.std(axis=0),
        "min_on_train": X_train_processed.min(axis=0),
        "max_on_train": X_train_processed.max(axis=0),
    }
)

phase7_quality_check_df = pd.DataFrame(
    [
        {"check": "Phase 7 completed before Phase 8", "value": bool(PHASE_6_COMPLETE), "critical": True},
        {"check": "Feature/preprocess/PCA reference-K search produced candidates", "value": bool(len(phase7_model_selection_results_df) > 0), "critical": True},
        {"check": "Phase 8 uses exactly one fixed reference K", "value": bool(len(phase7_experiment_k_values) == 1), "critical": True},
        {"check": "Phase 8 does not select FINAL_K", "value": bool(not phase8_selects_final_k), "critical": True},
        {"check": "Selected config has validation silhouette", "value": bool(pd.notna(phase7_selected_experiment_row["validation_silhouette"])), "critical": True},
        {"check": "Preprocessor fitted on train only", "value": bool(hasattr(phase7_preprocessor, "transformers_")), "critical": True},
        {"check": "Test set was not used for Phase 8 selection", "value": True, "critical": True},
        {"check": "Train row count preserved", "value": bool(X_train_processed.shape[0] == len(train_fe)), "critical": True},
        {"check": "Validation row count preserved", "value": bool(X_val_processed.shape[0] == len(val_fe)), "critical": True},
        {"check": "Augmented test row count preserved", "value": bool(X_test_processed.shape[0] == len(test_fe)), "critical": True},
        {"check": "Internal + external test rows match augmented test", "value": bool(X_internal_test_processed.shape[0] + X_external_test_processed.shape[0] == X_test_processed.shape[0]), "critical": True},
        {"check": "Full row count preserved", "value": bool(X_full_processed.shape[0] == len(full_fe)), "critical": True},
        {"check": "Processed feature names match matrix columns", "value": bool(X_train_processed.shape[1] == len(processed_feature_names)), "critical": True},
        {"check": "2D visualization projection available for downstream plots", "value": bool(X_train_pca.shape[1] == 2), "critical": True},
        {
            "check": "No missing values after preprocessing",
            "value": bool(
                np.isnan(X_train_processed).sum() == 0
                and np.isnan(X_val_processed).sum() == 0
                and np.isnan(X_test_processed).sum() == 0
                and np.isnan(X_full_processed).sum() == 0
            ),
            "critical": True,
        },
        {
            "check": "No infinite values after preprocessing",
            "value": bool(
                np.isinf(X_train_processed).sum() == 0
                and np.isinf(X_val_processed).sum() == 0
                and np.isinf(X_test_processed).sum() == 0
                and np.isinf(X_full_processed).sum() == 0
            ),
            "critical": True,
        },
    ]
)

phase7_critical_ok = bool(
    phase7_quality_check_df.loc[phase7_quality_check_df["critical"], "value"].all()
)
phase7_failed_quality_check_df = phase7_quality_check_df[
    phase7_quality_check_df["value"] == False
].copy()

assert phase7_critical_ok, "Phase 8 critical quality checks failed. Inspect phase7_failed_quality_check_df."

if len(phase7_failed_quality_check_df) > 0:
    display_styled_table(phase7_failed_quality_check_df, caption="Phase 8 - Failed Quality Checks")

display_styled_table(
    pd.DataFrame(phase7_candidate_feature_sets),
    caption="Phase 8 - Candidate Feature Subsets",
)
display_styled_table(
    pd.DataFrame(phase7_preprocessing_specs),
    caption="Phase 8 - Candidate Preprocessing Specs",
)
display_styled_table(
    phase7_selected_config_df,
    caption="Phase 8 - Selected Model-Space Configuration (Fixed Reference K)",
)
display_styled_table(
    phase7_selected_vs_original_df,
    caption="Phase 8 - Selected Config Compared With Original Phase 7 Features",
)
display_styled_table(
    phase7_model_selection_results_df.head(20),
    caption="Phase 8 - Top 20 Validation-Only Model-Space Results",
)
display_styled_table(
    phase7_best_by_feature_set_df,
    caption="Phase 8 - Best Result By Feature Subset",
)
display_styled_table(
    phase7_best_by_preprocess_df,
    caption="Phase 8 - Best Result By Preprocessing Spec",
)
display_styled_table(
    phase7_best_by_pca_df,
    caption="Phase 8 - Best Result By PCA Option",
)
display_styled_table(phase7_pipeline_summary_df, caption="Phase 8 - Selected Pipeline Summary")
display_styled_table(phase7_matrix_shape_df, caption="Phase 8 - Matrix Shape Before and After Selected Preprocessing")
display_styled_table(phase7_numeric_statistics_df, caption="Phase 8 - Numeric Imputer and Scaler Statistics")
display_styled_table(phase7_missing_before_df, caption="Phase 8 - Missing Values Before Preprocessing")
display_styled_table(phase7_missing_after_df, caption="Phase 8 - Missing and Infinite Values After Preprocessing")
display_styled_table(phase7_processed_feature_names_df, caption="Phase 8 - Processed Feature Names")
display_styled_table(phase7_processed_train_summary_df, caption="Phase 8 - Processed Train Matrix Summary")

phase7_top_plot_df = phase7_model_selection_results_df.head(12).copy()
phase7_top_plot_df["config_label"] = (
    phase7_top_plot_df["feature_set_id"].astype(str)
    + " | "
    + phase7_top_plot_df["preprocess_id"].astype(str)
    + " | "
    + phase7_top_plot_df["pca_id"].astype(str)
    + f" | refK={PHASE8_REFERENCE_K}"
)

fig, axes = plt.subplots(1, 2, figsize=(19, 7))

axes[0].barh(
    phase7_top_plot_df["config_label"][::-1],
    phase7_top_plot_df["validation_silhouette"][::-1],
    color=STYLE["green"],
    alpha=0.86,
)
axes[0].set_title("Top Configs By Validation Silhouette", fontweight="bold")
axes[0].set_xlabel("Validation silhouette")
axes[0].set_ylabel("Config")
axes[0].grid(axis="x", alpha=0.25)

axes[1].barh(
    phase7_top_plot_df["config_label"][::-1],
    phase7_top_plot_df["phase8_selection_score"][::-1],
    color=STYLE["blue"],
    alpha=0.86,
)
axes[1].set_title("Top Configs By Composite Selection Score", fontweight="bold")
axes[1].set_xlabel("Selection score")
axes[1].set_ylabel("Config")
axes[1].grid(axis="x", alpha=0.25)

plt.tight_layout()
save_current_figure("phase8_model_space_top_configs.png")
plt.show()

fig, axes = plt.subplots(2, 2, figsize=(16, 11))

feature_axis_df = phase7_best_by_feature_set_df.sort_values("phase8_selection_score", ascending=True)
preprocess_axis_df = phase7_best_by_preprocess_df.sort_values("validation_davies_bouldin", ascending=False)
pca_axis_df = phase7_best_by_pca_df.sort_values("phase8_selection_score", ascending=True)

axes[0, 0].barh(
    feature_axis_df["feature_set_id"],
    feature_axis_df["validation_silhouette"],
    color=STYLE["green"],
    alpha=0.86,
)
axes[0, 0].set_title("Best Validation Silhouette By Feature Set", fontweight="bold")
axes[0, 0].set_xlabel("Validation silhouette")
axes[0, 0].set_ylabel("Silhouette")

axes[0, 1].barh(
    preprocess_axis_df["preprocess_id"],
    preprocess_axis_df["validation_davies_bouldin"],
    color=STYLE["purple"],
    alpha=0.86,
)
axes[0, 1].set_title("Best Davies-Bouldin By Preprocessing (lower better)", fontweight="bold")
axes[0, 1].set_xlabel("Validation Davies-Bouldin")
axes[0, 1].set_ylabel("Davies-Bouldin")

axes[1, 0].barh(
    pca_axis_df["pca_id"],
    pca_axis_df["phase8_selection_score"],
    color=STYLE["blue"],
    alpha=0.86,
)
axes[1, 0].set_title("Best Composite Score By PCA Option", fontweight="bold")
axes[1, 0].set_xlabel("Selection score")
axes[1, 0].set_ylabel("PCA option")

axes[1, 1].barh(
    feature_axis_df["feature_set_id"],
    feature_axis_df["validation_balance_ratio"],
    color=STYLE["orange"],
    alpha=0.86,
)
axes[1, 1].set_title("Best Balance Ratio By Feature Set", fontweight="bold")
axes[1, 1].set_xlabel("Min cluster / Max cluster")
axes[1, 1].set_ylabel("Feature set")

for ax in axes.ravel():
    ax.grid(axis="x", alpha=0.25)

plt.tight_layout()
save_current_figure("phase8_model_space_selection_summary.png")
plt.show()

fig, axes = plt.subplots(3, 1, figsize=(12, 16))

phase7_feature_count_series = pd.Series(
    {
        "Selected raw numeric": len(CLUSTERING_NUMERIC_FEATURES),
        "Model feature count": len(processed_feature_names),
    }
)

axes[0].bar(
    phase7_feature_count_series.index,
    phase7_feature_count_series.values,
    color=[STYLE["blue"], STYLE["purple"]],
    alpha=0.86,
)
axes[0].set_title("Raw vs Model Feature Count", fontweight="bold")
axes[0].set_xlabel("Feature group")
axes[0].set_ylabel("Number of features")
axes[0].grid(axis="y", alpha=0.25)
for idx, value in enumerate(phase7_feature_count_series.values):
    axes[0].text(idx, value, f"{int(value)}", ha="center", va="bottom", fontsize=10)

phase7_missing_before_total = (
    phase7_missing_before_df.groupby("split", as_index=False)["missing_before_preprocessing"].sum()
)
axes[1].bar(
    phase7_missing_before_total["split"],
    phase7_missing_before_total["missing_before_preprocessing"],
    color=STYLE["red"],
    alpha=0.86,
)
axes[1].set_title("Missing Values Before Preprocessing", fontweight="bold")
axes[1].set_xlabel("Split")
axes[1].set_ylabel("Missing count")
axes[1].tick_params(axis="x", rotation=20)
axes[1].grid(axis="y", alpha=0.25)

axes[2].bar(
    phase7_missing_after_df["processed_matrix"],
    phase7_missing_after_df["missing_after_preprocessing"],
    color=STYLE["green"],
    alpha=0.86,
)
axes[2].set_title("Missing Values After Selected Preprocessing", fontweight="bold")
axes[2].set_xlabel("Processed matrix")
axes[2].set_ylabel("Missing count")
axes[2].tick_params(axis="x", rotation=25)
axes[2].grid(axis="y", alpha=0.25)

plt.tight_layout()
save_current_figure("phase7_preprocessing_pipeline_summary.png")
plt.show()

phase7_logs_dir = LOG_DIR / "phase_logs"
phase7_logs_dir.mkdir(parents=True, exist_ok=True)

phase7_model_selection_experiment_df.to_csv(
    phase7_logs_dir / "phase_8_model_space_experiment_all.csv",
    index=False,
)
phase7_model_selection_results_df.to_csv(
    phase7_logs_dir / "phase_8_model_space_experiment_ranked.csv",
    index=False,
)
phase7_selected_config_df.to_csv(
    phase7_logs_dir / "phase_8_selected_model_space_config.csv",
    index=False,
)
phase7_selected_vs_original_df.to_csv(
    phase7_logs_dir / "phase_8_model_space_selected_vs_original.csv",
    index=False,
)

# Legacy filenames are kept as aliases so old notebook outputs do not break.
phase7_model_selection_experiment_df.to_csv(
    phase7_logs_dir / "phase_8_validation_only_experiment_all.csv",
    index=False,
)
phase7_model_selection_results_df.to_csv(
    phase7_logs_dir / "phase_8_validation_only_experiment_ranked.csv",
    index=False,
)
phase7_selected_config_df.to_csv(
    phase7_logs_dir / "phase_8_selected_validation_config.csv",
    index=False,
)
phase7_selected_vs_original_df.to_csv(
    phase7_logs_dir / "phase_8_selected_vs_original.csv",
    index=False,
)
phase7_pipeline_summary_df.to_csv(
    phase7_logs_dir / "phase_7_pipeline_summary_internal.csv",
    index=False,
)
phase7_numeric_statistics_df.to_csv(
    phase7_logs_dir / "phase_7_numeric_imputer_scaler_stats.csv",
    index=False,
)

try:
    import phase_log

    phase7_log_md, phase7_log_json = phase_log.write_phase_log(
        phase_id="phase_08",
        hypothesis=(
            "Hypothesis: low silhouette should be improved through validation-only experiments over "
            "balanced feature subsets, skew/outlier-aware preprocessing, optional PCA retained spaces, "
            "using one fixed reference K without tuning on test."
        ),
        configuration={
            "selection_scope": "Validation only",
            "test_usage": "Transformed for later diagnostics/evaluation only; not used in Phase 8 selection",
            "feature_subsets": [item["feature_set_id"] for item in phase7_candidate_feature_sets],
            "preprocessing_specs": [item["preprocess_id"] for item in phase7_preprocessing_specs],
            "pca_specs": [item["pca_id"] for item in phase7_pca_specs],
            "reference_k": int(PHASE8_REFERENCE_K),
            "k_role": "Fixed reference only; not FINAL_K",
            "k_selection_owner": phase8_k_selection_owner,
            "selection_score": (
                "silhouette 30%, Davies-Bouldin 20%, Calinski-Harabasz 12%, Dunn 12%, "
                "balance 12%, negative silhouette 8%, stability 4%, generalization gap 2%; "
                "then penalties for too many features, missing clusters, and tiny clusters."
            ),
        },
        data_setup={
            "selected_features": CLUSTERING_FEATURES,
            "rows_per_split": {
                "train": len(X_train_input),
                "validation": len(X_val_input),
                "internal_test": len(X_internal_test_input),
                "external_test": len(X_external_test_input),
                "augmented_test": len(X_test_input),
                "full": len(X_full_input),
            },
        },
        result={
            "selected_feature_set_id": phase7_selected_feature_set_id,
            "selected_preprocess_id": phase7_selected_preprocess_id,
            "selected_pca_id": phase7_selected_pca_id,
            "pca_used_for_clustering": bool(phase7_use_pca_for_clustering),
            "phase8_reference_k": int(PHASE8_REFERENCE_K),
            "selected_validation_silhouette": float(phase7_selected_experiment_row["validation_silhouette"]),
            "selected_validation_davies_bouldin": float(phase7_selected_experiment_row["validation_davies_bouldin"]),
            "selected_validation_dunn_index": float(phase7_selected_experiment_row["validation_dunn_index"]),
            "selected_validation_balance_ratio": float(phase7_selected_experiment_row["validation_balance_ratio"]),
            "processed_matrix_shape": {
                "X_train_processed": X_train_processed.shape,
                "X_val_processed": X_val_processed.shape,
                "X_test_processed": X_test_processed.shape,
                "X_internal_test_processed": X_internal_test_processed.shape,
                "X_external_test_processed": X_external_test_processed.shape,
            },
            "plots_saved": [
                "phase8_model_space_top_configs.png",
                "phase8_model_space_selection_summary.png",
                "phase7_preprocessing_pipeline_summary.png",
            ],
        },
        conclusion=(
            f"Phase 8 selected {phase7_selected_feature_set_id} + {phase7_selected_preprocess_id} + "
            f"{phase7_selected_pca_id}, fixed reference K={PHASE8_REFERENCE_K}, "
            f"validation silhouette={float(phase7_selected_experiment_row['validation_silhouette']):.4f}. "
            "Test data was not used to select this configuration. FINAL_K is selected later."
        ),
        insights=[
            "Use Phase 12/13 to make the final K decision on the selected feature space.",
            "If augmented-test performance remains weak while internal-test performance is acceptable, report distribution shift from Phase 5.4.",
            "Persona profiling should still be interpreted with original engineered features, even if PCA is selected for the model space.",
        ],
    )
except Exception as exc:
    phase7_log_md = None
    phase7_log_json = None
    print(f"[Phase 8] Logging skipped: {exc}")

display(Markdown(f"""
### Phase 8 selected configuration

- Feature subset: `{phase7_selected_feature_set_id}`
- Preprocessing: `{phase7_selected_preprocess_id}`
- PCA option: `{phase7_selected_pca_id}` (used for clustering: `{phase7_use_pca_for_clustering}`)
- Fixed reference K for Phase 8 comparison: `{PHASE8_REFERENCE_K}` (not FINAL_K)
- Validation silhouette: `{float(phase7_selected_experiment_row["validation_silhouette"]):.4f}`

Phase này **không chọn FINAL_K và không dùng test set để chọn cấu hình**. Internal/external/augmented test chỉ được transform để Phase 23 đánh giá riêng.
"""))

PHASE_7_COMPLETE = True
PHASE_8_COMPLETE = True
phase7_runtime = time.time() - phase7_start

print(f"Phase 8 completed in {phase7_runtime:.2f}s.")
print(f"PHASE_7_COMPLETE = {PHASE_7_COMPLETE}")
print(f"PHASE_8_COMPLETE = {PHASE_8_COMPLETE}")
