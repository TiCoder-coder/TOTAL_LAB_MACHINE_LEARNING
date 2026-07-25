required = [
    "PHASE_7_COMPLETE",
    "X_train",
    "y_train",
    "RANDOM_STATE",
    "FIGURE_DIR",
    "display_section",
    "display_info_box",
    "display_styled_table",
    "save_current_figure",
    "STYLE",
]
missing = [name for name in required if name not in globals()]
assert not missing, f"Demo tree requires previous pipeline objects first. Missing: {missing}"

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, mean_squared_error
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, plot_tree


display_section(
    "Demo cay hoi quy va cay phan lop cho Stacking Ensemble",
    "Minh hoa truc quan cach cac tree-based models chia feature space tren 2 bai toan nho: "
    "regression du doan gia nha va classification phan lop gia cao/thap.",
)
display_info_box(
    "Luu y: day la demo minh hoa, khong phai mo hinh final. "
    "Cac model chi dung 2 feature de nguoi xem thay ro decision boundary va cau truc cay."
)


def _safe_rooms_per_household(df: pd.DataFrame) -> pd.Series:
    eps = 1e-9
    if {"total_rooms", "households"}.issubset(df.columns):
        return df["total_rooms"] / (df["households"] + eps)
    return pd.Series(np.nan, index=df.index)


def _choose_demo_features(df: pd.DataFrame) -> list[str]:
    demo_df = df.copy()
    if "rooms_per_household" not in demo_df.columns:
        demo_df["rooms_per_household"] = _safe_rooms_per_household(demo_df)

    preferred_pairs = [
        ["median_income", "rooms_per_household"],
        ["median_income", "housing_median_age"],
        ["longitude", "latitude"],
    ]
    for pair in preferred_pairs:
        if all(col in demo_df.columns for col in pair):
            return pair

    numeric_cols = demo_df.select_dtypes(include=[np.number]).columns.tolist()
    assert len(numeric_cols) >= 2, "Need at least two numeric columns for tree demo."
    return numeric_cols[:2]


def _prepare_demo_frame(X: pd.DataFrame, y: pd.Series) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    demo_frame = X.copy()
    if "rooms_per_household" not in demo_frame.columns:
        demo_frame["rooms_per_household"] = _safe_rooms_per_household(demo_frame)

    features = _choose_demo_features(demo_frame)
    X_demo = demo_frame[features].replace([np.inf, -np.inf], np.nan)
    X_demo = X_demo.fillna(X_demo.median(numeric_only=True))

    sample_n = min(1600, len(X_demo))
    sample_index = X_demo.sample(n=sample_n, random_state=RANDOM_STATE).index
    X_demo = X_demo.loc[sample_index].copy()
    y_demo = y.loc[sample_index].copy()

    for col in features:
        lower = X_demo[col].quantile(0.01)
        upper = X_demo[col].quantile(0.99)
        if np.isfinite(lower) and np.isfinite(upper) and lower < upper:
            X_demo[col] = X_demo[col].clip(lower, upper)

    return X_demo, y_demo, features


def _rmse(y_true, y_pred) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def _try_import_lightgbm():
    try:
        from lightgbm import LGBMClassifier, LGBMRegressor

        return LGBMRegressor, LGBMClassifier, None
    except Exception as exc:
        return None, None, f"{type(exc).__name__}: {exc}"


def _try_import_catboost():
    try:
        from catboost import CatBoostClassifier, CatBoostRegressor

        return CatBoostRegressor, CatBoostClassifier, None
    except Exception as exc:
        return None, None, f"{type(exc).__name__}: {exc}"


def _try_import_xgboost():
    try:
        from xgboost import XGBClassifier, XGBRegressor

        return XGBRegressor, XGBClassifier, None
    except Exception as exc:
        return None, None, f"{type(exc).__name__}: {exc}"


def _build_demo_specs():
    specs = [
        {
            "algorithm": "RandomForest",
            "available": True,
            "regressor": RandomForestRegressor(
                n_estimators=24,
                max_depth=3,
                min_samples_leaf=12,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
            "classifier": RandomForestClassifier(
                n_estimators=24,
                max_depth=3,
                min_samples_leaf=12,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
            "note": "Native sklearn RandomForest demo.",
        }
    ]

    LGBMRegressor, LGBMClassifier, lgbm_error = _try_import_lightgbm()
    if LGBMRegressor is not None:
        specs.append(
            {
                "algorithm": "LightGBM",
                "available": True,
                "regressor": LGBMRegressor(
                    n_estimators=18,
                    learning_rate=0.20,
                    max_depth=3,
                    num_leaves=7,
                    min_child_samples=12,
                    random_state=RANDOM_STATE,
                    verbosity=-1,
                ),
                "classifier": LGBMClassifier(
                    n_estimators=18,
                    learning_rate=0.20,
                    max_depth=3,
                    num_leaves=7,
                    min_child_samples=12,
                    random_state=RANDOM_STATE,
                    verbosity=-1,
                ),
                "note": "Native LightGBM demo.",
            }
        )
    else:
        specs.append({"algorithm": "LightGBM", "available": False, "note": lgbm_error})

    CatBoostRegressor, CatBoostClassifier, cat_error = _try_import_catboost()
    if CatBoostRegressor is not None:
        specs.append(
            {
                "algorithm": "CatBoost",
                "available": True,
                "regressor": CatBoostRegressor(
                    iterations=18,
                    learning_rate=0.20,
                    depth=3,
                    loss_function="RMSE",
                    random_seed=RANDOM_STATE,
                    verbose=False,
                    allow_writing_files=False,
                    thread_count=1,
                ),
                "classifier": CatBoostClassifier(
                    iterations=18,
                    learning_rate=0.20,
                    depth=3,
                    loss_function="Logloss",
                    random_seed=RANDOM_STATE,
                    verbose=False,
                    allow_writing_files=False,
                    thread_count=1,
                ),
                "note": "Native CatBoost demo.",
            }
        )
    else:
        specs.append({"algorithm": "CatBoost", "available": False, "note": cat_error})

    XGBRegressor, XGBClassifier, xgb_error = _try_import_xgboost()
    if XGBRegressor is not None:
        specs.append(
            {
                "algorithm": "XGBoost",
                "available": True,
                "regressor": XGBRegressor(
                    n_estimators=18,
                    learning_rate=0.20,
                    max_depth=3,
                    min_child_weight=3,
                    subsample=0.90,
                    colsample_bytree=0.90,
                    objective="reg:squarederror",
                    tree_method="hist",
                    random_state=RANDOM_STATE,
                    verbosity=0,
                    n_jobs=1,
                ),
                "classifier": XGBClassifier(
                    n_estimators=18,
                    learning_rate=0.20,
                    max_depth=3,
                    min_child_weight=3,
                    subsample=0.90,
                    colsample_bytree=0.90,
                    objective="binary:logistic",
                    eval_metric="logloss",
                    tree_method="hist",
                    random_state=RANDOM_STATE,
                    verbosity=0,
                    n_jobs=1,
                ),
                "note": "Native XGBoost demo.",
            }
        )
    else:
        specs.append({"algorithm": "XGBoost", "available": False, "note": xgb_error})

    return specs


X_demo, y_demo, demo_features = _prepare_demo_frame(X_train, y_train)
price_threshold = float(y_demo.median())
y_demo_class = (y_demo >= price_threshold).astype(int)

feature_x, feature_y = demo_features
x_min, x_max = X_demo[feature_x].quantile([0.01, 0.99])
y_min, y_max = X_demo[feature_y].quantile([0.01, 0.99])
x_pad = max((x_max - x_min) * 0.06, 1e-6)
y_pad = max((y_max - y_min) * 0.06, 1e-6)
x_grid = np.linspace(x_min - x_pad, x_max + x_pad, 130)
y_grid = np.linspace(y_min - y_pad, y_max + y_pad, 130)
xx, yy = np.meshgrid(x_grid, y_grid)
grid_df = pd.DataFrame({feature_x: xx.ravel(), feature_y: yy.ravel()})

demo_specs = _build_demo_specs()
status_rows = []
fitted_demos = []

for spec in demo_specs:
    if not spec.get("available", False):
        status_rows.append(
            {
                "algorithm": spec["algorithm"],
                "available": "No",
                "regression_demo_RMSE": "-",
                "classification_demo_accuracy": "-",
                "visual_tree": "-",
                "note": spec.get("note", ""),
            }
        )
        continue

    regressor = spec["regressor"]
    classifier = spec["classifier"]
    try:
        regressor.fit(X_demo, y_demo)
        classifier.fit(X_demo, y_demo_class)
        reg_pred = np.asarray(regressor.predict(X_demo), dtype=float)
        cls_pred = np.asarray(classifier.predict(X_demo), dtype=int)
        status_rows.append(
            {
                "algorithm": spec["algorithm"],
                "available": "Yes",
                "regression_demo_RMSE": _rmse(y_demo, reg_pred),
                "classification_demo_accuracy": accuracy_score(y_demo_class, cls_pred),
                "visual_tree": "actual tree" if spec["algorithm"] == "RandomForest" else "shallow surrogate tree",
                "note": spec.get("note", ""),
            }
        )
        fitted_demos.append(
            {
                "algorithm": spec["algorithm"],
                "regressor": regressor,
                "classifier": classifier,
            }
        )
    except Exception as exc:
        status_rows.append(
            {
                "algorithm": spec["algorithm"],
                "available": "Fit failed",
                "regression_demo_RMSE": "-",
                "classification_demo_accuracy": "-",
                "visual_tree": "-",
                "note": f"{type(exc).__name__}: {exc}",
            }
        )

demo_status_df = pd.DataFrame(status_rows)
display_styled_table(
    demo_status_df,
    caption="Demo Tree - Availability And Mini-Demo Metrics",
    max_rows=None,
)

if not fitted_demos:
    display_info_box("No tree-based demo model could be fitted in this environment.", color="red")
else:
    scatter_idx = X_demo.sample(n=min(450, len(X_demo)), random_state=RANDOM_STATE).index
    scatter_X = X_demo.loc[scatter_idx]
    scatter_y = y_demo.loc[scatter_idx]
    scatter_class = y_demo_class.loc[scatter_idx]

    visual_rows = len(fitted_demos) * 2
    fig, axes = plt.subplots(
        visual_rows,
        1,
        figsize=(13, 5.0 * visual_rows),
        squeeze=False,
    )
    axes = np.asarray(axes).reshape(-1)
    for row_idx, demo in enumerate(fitted_demos):
        algo = demo["algorithm"]
        regressor = demo["regressor"]
        classifier = demo["classifier"]

        reg_surface = np.asarray(regressor.predict(grid_df), dtype=float).reshape(xx.shape)
        if hasattr(classifier, "predict_proba"):
            class_surface = np.asarray(classifier.predict_proba(grid_df))[:, 1].reshape(xx.shape)
        else:
            class_surface = np.asarray(classifier.predict(grid_df), dtype=float).reshape(xx.shape)

        reg_ax = axes[row_idx * 2]
        reg_contour = reg_ax.contourf(xx, yy, reg_surface, levels=18, cmap="viridis", alpha=0.88)
        reg_ax.scatter(
            scatter_X[feature_x],
            scatter_X[feature_y],
            c=scatter_y,
            cmap="magma",
            s=18,
            edgecolor="white",
            linewidth=0.35,
            alpha=0.86,
        )
        reg_ax.set_title(f"{algo} - regression surface", fontweight="bold")
        reg_ax.set_xlabel(feature_x)
        reg_ax.set_ylabel(feature_y)
        reg_ax.grid(alpha=0.22)
        fig.colorbar(reg_contour, ax=reg_ax, fraction=0.025, pad=0.02, label="Predicted price")

        cls_ax = axes[row_idx * 2 + 1]
        cls_contour = cls_ax.contourf(
            xx,
            yy,
            class_surface,
            levels=np.linspace(0, 1, 12),
            cmap="RdYlGn",
            alpha=0.86,
        )
        cls_ax.scatter(
            scatter_X[feature_x],
            scatter_X[feature_y],
            c=scatter_class,
            cmap="coolwarm",
            s=18,
            edgecolor="white",
            linewidth=0.35,
            alpha=0.86,
        )
        cls_ax.set_title(f"{algo} - high-price classification surface", fontweight="bold")
        cls_ax.set_xlabel(feature_x)
        cls_ax.set_ylabel(feature_y)
        cls_ax.grid(alpha=0.22)
        fig.colorbar(cls_contour, ax=cls_ax, fraction=0.025, pad=0.02, label="P(high price)")

    fig.suptitle(
        "Tree-based model behavior on two visible features",
        fontsize=15,
        fontweight="bold",
        y=1.002,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.992])
    save_current_figure("demo_tree_regression_classification_surfaces.png", FIGURE_DIR)
    plt.show()

    tree_rows = len(fitted_demos) * 2
    fig, axes = plt.subplots(
        tree_rows,
        1,
        figsize=(18, 4.8 * tree_rows),
        squeeze=False,
    )
    axes = np.asarray(axes).reshape(-1)
    for row_idx, demo in enumerate(fitted_demos):
        algo = demo["algorithm"]
        regressor = demo["regressor"]
        classifier = demo["classifier"]

        if algo == "RandomForest" and hasattr(regressor, "estimators_"):
            reg_tree = regressor.estimators_[0]
            cls_tree = classifier.estimators_[0]
            tree_note = "actual first tree"
        else:
            reg_tree = DecisionTreeRegressor(
                max_depth=2,
                min_samples_leaf=45,
                random_state=RANDOM_STATE,
            ).fit(X_demo, np.asarray(regressor.predict(X_demo), dtype=float))
            cls_tree = DecisionTreeClassifier(
                max_depth=2,
                min_samples_leaf=45,
                random_state=RANDOM_STATE,
            ).fit(X_demo, np.asarray(classifier.predict(X_demo), dtype=int))
            tree_note = "surrogate tree of model predictions"

        reg_ax = axes[row_idx * 2]
        plot_tree(
            reg_tree,
            feature_names=demo_features,
            filled=True,
            rounded=True,
            impurity=False,
            proportion=True,
            fontsize=9,
            ax=reg_ax,
        )
        reg_ax.set_title(f"{algo} - regression tree view ({tree_note})", fontweight="bold")

        cls_ax = axes[row_idx * 2 + 1]
        plot_tree(
            cls_tree,
            feature_names=demo_features,
            class_names=["low", "high"],
            filled=True,
            rounded=True,
            impurity=False,
            proportion=True,
            fontsize=9,
            ax=cls_ax,
        )
        cls_ax.set_title(f"{algo} - classification tree view ({tree_note})", fontweight="bold")

    fig.suptitle(
        "Visible tree rules behind each stacking candidate",
        fontsize=15,
        fontweight="bold",
        y=1.002,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.992])
    save_current_figure("demo_tree_regression_classification_structures.png", FIGURE_DIR)
    plt.show()

    demo_tree_summary_df = pd.DataFrame(
        [
            {"item": "Features used", "value": f"{feature_x}, {feature_y}"},
            {"item": "Regression target", "value": "median_house_value"},
            {"item": "Classification target", "value": f"high price if value >= {price_threshold:,.0f}"},
            {"item": "Rows sampled for demo", "value": f"{len(X_demo):,}"},
            {"item": "Saved surface figure", "value": str(FIGURE_DIR / "demo_tree_regression_classification_surfaces.png")},
            {"item": "Saved tree figure", "value": str(FIGURE_DIR / "demo_tree_regression_classification_structures.png")},
        ]
    )
    display_styled_table(
        demo_tree_summary_df,
        caption="Demo Tree - Visual Explanation Summary",
        max_rows=None,
    )

DEMO_TREE_COMPLETE = True
