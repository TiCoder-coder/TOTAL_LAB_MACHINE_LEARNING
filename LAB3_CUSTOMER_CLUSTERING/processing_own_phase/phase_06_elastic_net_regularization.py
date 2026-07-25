from sklearn.linear_model import ElasticNet
from sklearn.preprocessing import StandardScaler
import numpy as np
import pandas as pd
import time


class ElasticNetOutlierProcessor:

    L1_RATIO = 0.5
    ALPHA_RANGE_LOG = np.logspace(-3, 1, 25)

    def __init__(self, random_state=42, l1_ratio=None):
        self.random_state = random_state
        self.l1_ratio = l1_ratio if l1_ratio is not None else self.L1_RATIO

        self.alpha_ = None
        self.feature_weights_ = None
        self.feature_names_ = None
        self.target_name_ = None
        self.scaler_ = None
        self.fitted_ = False
        self.regularized_columns_ = None
        self.train_metrics_ = {}

    def _build_proxy_target(self, df, spending_cols):
        """
        Build proxy target = log(1 + TotalSpent)
        - Robust với outlier vì log scale
        - Capture spending behavior chính (tương quan với persona clusters)
        """
        total_spent = df[spending_cols].sum(axis=1)
        proxy = np.log1p(total_spent.values)
        return proxy

    def fit(self, df_train, feature_columns, spending_columns=None, alpha=None, l1_ratio=None):
        """
        Fit Elastic Net trên train set để tìm feature weights.

        Args:
            df_train: training dataframe (đã qua Phase 5 feature engineering)
            feature_columns: list numeric features để regularize
            spending_columns: list spending cols (build proxy target)
            alpha: regularization strength (None → auto search)
            l1_ratio: L1/L2 mix (0=L2 only, 1=L1 only, default 0.5)

        Returns:
            self
        """
        start = time.time()

        if spending_columns is None:
            spending_columns = [
                "MntWines",
                "MntFruits",
                "MntMeatProducts",
                "MntFishProducts",
                "MntSweetProducts",
                "MntGoldProds",
            ]

        self.feature_names_ = list(feature_columns)
        self.regularized_columns_ = list(feature_columns)
        self.target_name_ = "log_TotalSpent_proxy"

        X_train = df_train[self.feature_names_].copy()
        y_train = self._build_proxy_target(df_train, spending_columns)

        X_train = X_train.fillna(X_train.median(numeric_only=True))

        self.scaler_ = StandardScaler()
        X_train_scaled = self.scaler_.fit_transform(X_train)

        use_l1_ratio = l1_ratio if l1_ratio is not None else self.l1_ratio

        if alpha is None:
            best_alpha = None
            best_score = -np.inf
            alpha_search_results = []

            for trial_alpha in self.ALPHA_RANGE_LOG:
                en = ElasticNet(
                    alpha=trial_alpha,
                    l1_ratio=use_l1_ratio,
                    random_state=self.random_state,
                    max_iter=10000,
                )
                en.fit(X_train_scaled, y_train)

                r2 = en.score(X_train_scaled, y_train)
                n_nonzero = int(np.sum(np.abs(en.coef_) > 1e-8))

                alpha_search_results.append({
                    "alpha": float(trial_alpha),
                    "r2_train": float(r2),
                    "n_nonzero_weights": n_nonzero,
                    "L1_contribution": float(np.sum(np.abs(en.coef_))),
                    "L2_contribution": float(np.sum(en.coef_ ** 2)),
                })

                if r2 > best_score and n_nonzero >= 3:
                    best_score = r2
                    best_alpha = trial_alpha

            self.alpha_ = float(best_alpha) if best_alpha is not None else float(self.ALPHA_RANGE_LOG[len(self.ALPHA_RANGE_LOG) // 2])
            self.train_metrics_["alpha_search_results"] = alpha_search_results
        else:
            self.alpha_ = float(alpha)

        final_en = ElasticNet(
            alpha=self.alpha_,
            l1_ratio=use_l1_ratio,
            random_state=self.random_state,
            max_iter=10000,
        )
        final_en.fit(X_train_scaled, y_train)

        raw_weights = np.abs(final_en.coef_)
        if raw_weights.max() > 0:
            normalized_weights = raw_weights / raw_weights.max()
        else:
            normalized_weights = np.ones_like(raw_weights)

        self.feature_weights_ = dict(zip(self.feature_names_, normalized_weights.tolist()))
        self.raw_weights_ = dict(zip(self.feature_names_, final_en.coef_.tolist()))
        self.train_metrics_["alpha_chosen"] = self.alpha_
        self.train_metrics_["l1_ratio"] = use_l1_ratio
        self.train_metrics_["r2_train_final"] = float(final_en.score(X_train_scaled, y_train))
        self.train_metrics_["n_nonzero_weights"] = int(np.sum(np.abs(final_en.coef_) > 1e-8))
        self.train_metrics_["n_zero_weights"] = int(np.sum(np.abs(final_en.coef_) <= 1e-8))
        self.train_metrics_["l1_penalty_sum"] = float(np.sum(np.abs(final_en.coef_)))
        self.train_metrics_["l2_penalty_sum"] = float(np.sum(final_en.coef_ ** 2))
        self.train_metrics_["fit_time_sec"] = float(time.time() - start)

        self.fitted_ = True
        return self

    def transform(self, df):
        """
        Apply L1/L2-regularized feature shrinkage.

        For each numeric feature x_j:
            x_regularized_j = x_j × |w*_j| / max(|w*|)

        Effect:
            - L1: feature có w* = 0 → x_regularized = 0 (loại bỏ feature không quan trọng)
            - L2: feature có w* nhỏ → x_regularized bị shrink về 0 (giảm ảnh hưởng outlier)
            - L1+L2 (Elastic Net): vừa sparse vừa smooth
        """
        assert self.fitted_, "ElasticNetOutlierProcessor must be fitted before transform."

        out_df = df.copy()

        for col in self.feature_names_:
            if col in out_df.columns:
                weight = self.feature_weights_[col]
                out_df[col] = out_df[col].fillna(out_df[col].median()) * weight

        return out_df

    def get_regularization_summary(self):
        """Return summary of L1/L2 regularization for reporting."""
        if not self.fitted_:
            return {"status": "not_fitted"}

        weights_df = pd.DataFrame([
            {
                "feature": name,
                "raw_elastic_net_coef": float(self.raw_weights_[name]),
                "abs_coef": float(abs(self.raw_weights_[name])),
                "normalized_weight_for_outlier_shrinkage": float(self.feature_weights_[name]),
                "is_zero_by_L1": bool(abs(self.raw_weights_[name]) <= 1e-8),
            }
            for name in self.feature_names_
        ]).sort_values("abs_coef", ascending=False)

        return {
            "alpha": self.alpha_,
            "l1_ratio": self.train_metrics_.get("l1_ratio"),
            "r2_train": self.train_metrics_.get("r2_train_final"),
            "n_features_input": len(self.feature_names_),
            "n_features_nonzero_after_L1": self.train_metrics_.get("n_nonzero_weights", 0),
            "n_features_zeroed_by_L1": self.train_metrics_.get("n_zero_weights", 0),
            "L1_penalty_sum": self.train_metrics_.get("l1_penalty_sum"),
            "L2_penalty_sum": self.train_metrics_.get("l2_penalty_sum"),
            "weights_table": weights_df,
            "fit_time_sec": self.train_metrics_.get("fit_time_sec"),
        }


phase5_5_required_inputs = [
    "train_fe",
    "val_fe",
    "test_fe",
    "display_styled_table",
]

phase5_5_missing_inputs = [
    name for name in phase5_5_required_inputs
    if name not in globals()
]

assert len(phase5_5_missing_inputs) == 0, (
    "Phase 6 requires Phase 5 to be loaded first. "
    f"Missing: {phase5_5_missing_inputs}"
)

assert PHASE_5_COMPLETE, "Phase 5 must be complete before Phase 6."

phase5_5_start = time.time()


CLUSTERING_NUMERIC_FEATURES_FOR_EN = [
    "Income",
    "Age",
    "Customer_Tenure_Days",
    "Recency",
    "MntWines",
    "MntFruits",
    "MntMeatProducts",
    "MntFishProducts",
    "MntSweetProducts",
    "MntGoldProds",
    "TotalSpent",
    "NumDealsPurchases",
    "NumWebPurchases",
    "NumCatalogPurchases",
    "NumStorePurchases",
    "NumWebVisitsMonth",
    "Children",
    "Is_Parent",
    "Has_Partner",
    "AcceptedCmp1",
    "AcceptedCmp2",
    "AcceptedCmp3",
    "AcceptedCmp4",
    "AcceptedCmp5",
    "Response",
    "Family_Size",
]

phase5_5_elastic_net = ElasticNetOutlierProcessor(
    random_state=42,
    l1_ratio=0.5,
)

phase5_5_elastic_net.fit(
    df_train=train_fe,
    feature_columns=CLUSTERING_NUMERIC_FEATURES_FOR_EN,
    spending_columns=[
        "MntWines",
        "MntFruits",
        "MntMeatProducts",
        "MntFishProducts",
        "MntSweetProducts",
        "MntGoldProds",
    ],
)

phase5_5_summary = phase5_5_elastic_net.get_regularization_summary()


train_fe_regularized = phase5_5_elastic_net.transform(train_fe)
val_fe_regularized = phase5_5_elastic_net.transform(val_fe)
test_fe_regularized = phase5_5_elastic_net.transform(test_fe)


phase5_5_weights_df = phase5_5_summary["weights_table"]

display_styled_table(
    phase5_5_weights_df.head(30),
    caption="Phase 6 — Elastic Net Feature Weights (L1 sparsity + L2 smoothness)",
)


phase5_5_summary_rows = [
    {
        "metric": "Elastic Net alpha (regularization strength)",
        "value": f"{phase5_5_summary['alpha']:.4f}",
        "interpretation": "Auto-searched via 25-trial grid search.",
    },
    {
        "metric": "L1 ratio (L1 vs L2 mix)",
        "value": f"{phase5_5_summary['l1_ratio']:.2f}",
        "interpretation": "0.5 = balance giữa L1 (sparse) và L2 (smooth).",
    },
    {
        "metric": "Train R² (Elastic Net fit quality)",
        "value": f"{phase5_5_summary['r2_train']:.4f}",
        "interpretation": "Cao = feature weights phản ánh tốt target proxy.",
    },
    {
        "metric": "Features đầu vào (input)",
        "value": int(phase5_5_summary["n_features_input"]),
        "interpretation": "Số feature đưa vào Elastic Net.",
    },
    {
        "metric": "Features nonzero (L1 giữ lại)",
        "value": int(phase5_5_summary["n_features_nonzero_after_L1"]),
        "interpretation": "L1 đã zero-out một số feature không quan trọng.",
    },
    {
        "metric": "Features zeroed-out (L1 loại bỏ)",
        "value": int(phase5_5_summary["n_features_zeroed_by_L1"]),
        "interpretation": "L1 sparsity effect → feature weight = 0 → shrink về 0.",
    },
    {
        "metric": "L1 penalty sum Σ|w|",
        "value": f"{phase5_5_summary['L1_penalty_sum']:.4f}",
        "interpretation": "Tổng L1 norm của weights.",
    },
    {
        "metric": "L2 penalty sum Σw²",
        "value": f"{phase5_5_summary['L2_penalty_sum']:.4f}",
        "interpretation": "Tổng L2 norm của weights.",
    },
    {
        "metric": "Fit time (sec)",
        "value": f"{phase5_5_summary['fit_time_sec']:.2f}",
        "interpretation": "Thời gian fit Elastic Net (grid search 25 trials).",
    },
]
phase5_5_summary_df = pd.DataFrame(phase5_5_summary_rows)
display_styled_table(
    phase5_5_summary_df,
    caption="Phase 6 — L1/L2 Regularization Summary",
)


phase5_5_outlier_check_rows = []
for split_name, df_orig, df_reg in [
    ("train", train_fe, train_fe_regularized),
    ("val", val_fe, val_fe_regularized),
    ("test", test_fe, test_fe_regularized),
]:
    for col in CLUSTERING_NUMERIC_FEATURES_FOR_EN[:6]:
        if col in df_orig.columns:
            phase5_5_outlier_check_rows.append({
                "split": split_name,
                "feature": col,
                "original_max": float(df_orig[col].max()),
                "regularized_max": float(df_reg[col].max()),
                "shrink_ratio": float(df_reg[col].max() / df_orig[col].max()) if df_orig[col].max() != 0 else 0,
                "original_std": float(df_orig[col].std()),
                "regularized_std": float(df_reg[col].std()),
            })

phase5_5_outlier_check_df = pd.DataFrame(phase5_5_outlier_check_rows)
# display_styled_table(
#     phase5_5_outlier_check_df,
#     caption="Phase 6 — Outlier Shrinkage Effect (Original vs L1/L2 Regularized)",
# )


phase5_5_run_summary = {
    "phase": "Phase 6 — L1/L2 Regularization cho Outlier Handling",
    "created_at": pd.Timestamp.now().isoformat(),
    "method": "Elastic Net (L1 + L2 combined) preprocessing",
    "l1_ratio": phase5_5_summary["l1_ratio"],
    "alpha_chosen": phase5_5_summary["alpha"],
    "r2_train": phase5_5_summary["r2_train"],
    "n_features_input": phase5_5_summary["n_features_input"],
    "n_features_nonzero_after_L1": phase5_5_summary["n_features_nonzero_after_L1"],
    "n_features_zeroed_by_L1": phase5_5_summary["n_features_zeroed_by_L1"],
    "L1_penalty_sum": phase5_5_summary["L1_penalty_sum"],
    "L2_penalty_sum": phase5_5_summary["L2_penalty_sum"],
    "fit_time_sec": phase5_5_summary["fit_time_sec"],
    "fit_total_sec": float(time.time() - phase5_5_start),
    "note": "Elastic Net fit trên TRAIN ONLY → transform val/test/full. Outlier không bị xóa, chỉ bị giảm ảnh hưởng qua L1/L2 weights.",
}


# ============================================================================
# ELASTIC NET SELECT PATH (L1 sparsity → subset of nonzero features)
# ============================================================================

phase5_5_selected_features = [
    name for name, coef in phase5_5_elastic_net.raw_weights_.items()
    if abs(coef) > 1e-8
]
phase5_5_zeroed_features = [
    name for name, coef in phase5_5_elastic_net.raw_weights_.items()
    if abs(coef) <= 1e-8
]

phase5_5_selection_df = pd.DataFrame([
    {
        "feature": name,
        "raw_elastic_net_coef": float(phase5_5_elastic_net.raw_weights_[name]),
        "is_selected_by_L1": bool(name in phase5_5_selected_features),
        "selection_method": "L1_nonzero" if name in phase5_5_selected_features else "L1_zeroed",
    }
    for name in phase5_5_elastic_net.feature_names_
]).sort_values("raw_elastic_net_coef", key=abs, ascending=False).reset_index(drop=True)

# display_styled_table(
#     phase5_5_selection_df,
#     caption=(
#         "Phase 6 — L1 SELECT path: features kept vs zeroed-out "
#         "(baseline for the minimal 2-3 feature diagnostic)"
#     ),
# )

# display(Markdown(f"""
# ### Phase 6 - L1 Selection (SELECT path)
# """))

phase5_5_run_summary["selection_path_features"] = phase5_5_selected_features
phase5_5_run_summary["selection_path_n"] = len(phase5_5_selected_features)


PHASE_5_5_COMPLETE = True

# print("\n=== Phase 6 — L1/L2 Regularization Complete ===")
# print(f"Method: Elastic Net (L1_ratio={phase5_5_summary['l1_ratio']}, alpha={phase5_5_summary['alpha']:.4f})")
# print(f"Features input: {phase5_5_summary['n_features_input']}")
# print(f"Features nonzero after L1: {phase5_5_summary['n_features_nonzero_after_L1']}")
# print(f"Features zeroed by L1: {phase5_5_summary['n_features_zeroed_by_L1']}")
# print(f"Train R²: {phase5_5_summary['r2_train']:.4f}")
# print(f"L1 penalty Σ|w|: {phase5_5_summary['L1_penalty_sum']:.4f}")
# print(f"L2 penalty Σw²: {phase5_5_summary['L2_penalty_sum']:.4f}")
# print(f"\nOutlier KHÔNG bị xóa — chỉ bị shrink bởi L1/L2 weights.")
# print(f"Variables available downstream: train_fe_regularized, val_fe_regularized, test_fe_regularized")
