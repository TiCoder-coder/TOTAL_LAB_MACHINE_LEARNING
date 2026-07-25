from __future__ import annotations

import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.ensemble import HistGradientBoostingRegressor, StackingRegressor
from sklearn.linear_model import ElasticNetCV, HuberRegressor, RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.utils.validation import check_is_fitted


ALGORITHM_DIR = Path(__file__).resolve().parent.parent / "algorithms"
if str(ALGORITHM_DIR) not in sys.path:
    sys.path.insert(0, str(ALGORITHM_DIR))

from CatBoost_Model import create_catboost_regressor, get_catboost_status
from LightGBM_Model import create_lightgbm_regressor, get_lightgbm_status
from Random_Forest_Model import create_random_forest_regressor, get_random_forest_status
from XGBoost_Model import create_xgboost_regressor, get_xgboost_status
from house_price_model_utils import evaluate_regression_predictions


MODEL_DIR = Path(__file__).resolve().parent.parent / "ml_models"


@dataclass
class HousePriceStackingResult:
    success: bool
    message: str
    training_time_seconds: float
    base_models: List[str] = field(default_factory=list)
    base_model_status: List[Dict[str, Any]] = field(default_factory=list)
    train_metrics: Dict[str, Any] = field(default_factory=dict)


def get_available_house_price_model_status() -> pd.DataFrame:
    """Return availability/fallback status for the four requested base learners."""
    return pd.DataFrame([
        get_lightgbm_status(),
        get_random_forest_status(),
        get_catboost_status(),
        get_xgboost_status(),
    ])


class HousePriceStackingEnsemble(BaseEstimator, RegressorMixin):
    """
    Stacking Ensemble for Predicting House Price.

    Base regressors:
    - LightGBM
    - Random Forest
    - CatBoost
    - XGBoost

    Meta learner:
    - RidgeCV by default, trained on out-of-fold predictions from the base regressors.

    The class is sklearn-compatible, so the notebook can place it inside:
    raw data -> HousingFeatureEngineer -> preprocessing -> stacking model.
    """

    def __init__(
        self,
        n_splits: int = 5,
        passthrough: bool = False,
        random_state: int = 42,
        fallback_if_missing: bool = True,
        model_params: Optional[Dict[str, Dict[str, Any]]] = None,
        meta_model_type: str = "ridge",
        meta_alphas: Tuple[float, ...] = (0.1, 1.0, 10.0, 100.0),
        use_log_target: bool = False,
        clip_predictions: bool = True,
        n_jobs: Optional[int] = 1,
        verbose: bool = False,
    ):
        self.n_splits = n_splits
        self.passthrough = passthrough
        self.random_state = random_state
        self.fallback_if_missing = fallback_if_missing
        self.model_params = model_params
        self.meta_model_type = meta_model_type
        self.meta_alphas = meta_alphas
        self.use_log_target = use_log_target
        self.clip_predictions = clip_predictions
        self.n_jobs = n_jobs
        self.verbose = verbose

    def _log(self, message: str) -> None:
        if self.verbose:
            print(message)

    def _build_base_estimators(self):
        params = self.model_params or {}
        return [
            (
                "lightgbm",
                create_lightgbm_regressor(
                    params=params.get("lightgbm"),
                    random_state=self.random_state,
                    fallback_if_missing=self.fallback_if_missing,
                ),
            ),
            (
                "random_forest",
                create_random_forest_regressor(
                    params=params.get("random_forest"),
                    random_state=self.random_state,
                ),
            ),
            (
                "catboost",
                create_catboost_regressor(
                    params=params.get("catboost"),
                    random_state=self.random_state,
                    fallback_if_missing=self.fallback_if_missing,
                ),
            ),
            (
                "xgboost",
                create_xgboost_regressor(
                    params=params.get("xgboost"),
                    random_state=self.random_state,
                    fallback_if_missing=self.fallback_if_missing,
                ),
            ),
        ]

    def _build_meta_estimator(self):
        meta_model_type = str(self.meta_model_type).lower()
        if meta_model_type == "ridge":
            return RidgeCV(alphas=list(self.meta_alphas))
        if meta_model_type == "elasticnet":
            return ElasticNetCV(
                alphas=list(self.meta_alphas),
                l1_ratio=[0.05, 0.15, 0.50],
                cv=3,
                max_iter=10000,
                random_state=self.random_state,
            )
        if meta_model_type == "huber":
            return HuberRegressor(alpha=1e-4, max_iter=300)
        if meta_model_type in {"hist_gradient_boosting", "hgb"}:
            return HistGradientBoostingRegressor(
                max_iter=180,
                learning_rate=0.05,
                max_leaf_nodes=15,
                l2_regularization=0.10,
                random_state=self.random_state,
            )
        raise ValueError(
            "Unsupported meta_model_type. Choose one of: "
            "'ridge', 'elasticnet', 'huber', 'hist_gradient_boosting'."
        )

    def fit(self, X, y):
        start = time.time()
        n_samples = X.shape[0] if hasattr(X, "shape") else len(X)
        n_splits = max(2, min(int(self.n_splits), int(n_samples) - 1))

        estimators = self._build_base_estimators()
        meta_model = self._build_meta_estimator()
        cv = KFold(n_splits=n_splits, shuffle=True, random_state=self.random_state)
        y_array = np.asarray(y, dtype=float)
        if self.use_log_target:
            y_fit = np.log1p(np.maximum(y_array, 0.0))
        else:
            y_fit = y_array

        self._log(
            f"Training HousePriceStackingEnsemble with {len(estimators)} base models, "
            f"cv={n_splits}, passthrough={self.passthrough}, "
            f"meta={self.meta_model_type}, log_target={self.use_log_target}"
        )

        self.stacking_regressor_ = StackingRegressor(
            estimators=estimators,
            final_estimator=meta_model,
            cv=cv,
            passthrough=self.passthrough,
            n_jobs=self.n_jobs,
        )
        self.stacking_regressor_.fit(X, y_fit)

        self.base_model_names_ = [name for name, _ in estimators]
        self.base_model_status_ = self._collect_base_model_status()
        train_pred = self.stacking_regressor_.predict(X)
        if self.use_log_target:
            train_pred = np.expm1(train_pred)
        if self.clip_predictions:
            train_pred = np.maximum(train_pred, 0.0)
        self.train_metrics_ = evaluate_regression_predictions(y_array, train_pred, "StackingEnsemble_train")
        self.training_time_seconds_ = round(time.time() - start, 4)
        self.n_features_in_ = X.shape[1] if hasattr(X, "shape") else None
        self.n_splits_ = n_splits
        self.meta_estimator_name_ = meta_model.__class__.__name__
        self.result_ = HousePriceStackingResult(
            success=True,
            message="House price stacking ensemble trained successfully.",
            training_time_seconds=self.training_time_seconds_,
            base_models=self.base_model_names_,
            base_model_status=self.base_model_status_,
            train_metrics=self.train_metrics_,
        )
        return self

    def predict(self, X):
        check_is_fitted(self, "stacking_regressor_")
        pred = np.asarray(self.stacking_regressor_.predict(X), dtype=float)
        if self.use_log_target:
            pred = np.expm1(pred)
        if self.clip_predictions:
            pred = np.maximum(pred, 0.0)
        return pred

    def score(self, X, y):
        return r2_score(y, self.predict(X))

    def evaluate(self, X, y, model_name: str = "HousePriceStackingEnsemble") -> Dict[str, Any]:
        return evaluate_regression_predictions(y, self.predict(X), model_name)

    def _collect_base_model_status(self) -> List[Dict[str, Any]]:
        statuses = []
        if not hasattr(self, "stacking_regressor_"):
            return statuses
        for name, estimator in self.stacking_regressor_.named_estimators_.items():
            model_status = getattr(estimator, "model_status_", None)
            if model_status is not None:
                row = model_status.to_dict()
            else:
                row = {
                    "algorithm": name,
                    "requested_library": "unknown",
                    "available": None,
                    "active_estimator": estimator.__class__.__name__,
                    "using_fallback": None,
                    "note": "No status exposed.",
                }
            row["stacking_name"] = name
            statuses.append(row)
        return statuses

    def get_base_model_status(self) -> pd.DataFrame:
        if hasattr(self, "base_model_status_"):
            return pd.DataFrame(self.base_model_status_)
        return get_available_house_price_model_status()

    @property
    def feature_importances_(self):
        check_is_fitted(self, "stacking_regressor_")
        importances = []
        for estimator in self.stacking_regressor_.named_estimators_.values():
            if hasattr(estimator, "feature_importances_"):
                vals = np.asarray(estimator.feature_importances_, dtype=float)
                if vals.ndim == 1 and len(vals) == self.n_features_in_:
                    denom = np.sum(np.abs(vals))
                    if denom > 0:
                        vals = vals / denom
                    importances.append(vals)
        if not importances:
            raise AttributeError("No base estimator exposes compatible feature_importances_.")
        return np.mean(np.vstack(importances), axis=0)

    def summary(self) -> str:
        check_is_fitted(self, "stacking_regressor_")
        status_df = self.get_base_model_status()
        fallback_count = int(status_df["using_fallback"].fillna(False).sum())
        lines = [
            "HousePriceStackingEnsemble Summary",
            f"- Base models       : {', '.join(self.base_model_names_)}",
            f"- Meta learner      : {self.meta_estimator_name_}",
            f"- CV folds          : {self.n_splits_}",
            f"- Passthrough       : {self.passthrough}",
            f"- Log target        : {self.use_log_target}",
            f"- Fallback models   : {fallback_count}",
            f"- Training time (s) : {self.training_time_seconds_}",
            f"- Train RMSE        : {self.train_metrics_.get('RMSE'):.4f}",
            f"- Train R2          : {self.train_metrics_.get('R2'):.4f}",
        ]
        return "\n".join(lines)

    def save(self, filepath: Optional[str | Path] = None) -> Path:
        check_is_fitted(self, "stacking_regressor_")
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        output_path = Path(filepath) if filepath else MODEL_DIR / "house_price_stacking_ensemble.joblib"
        joblib.dump(self, output_path)
        return output_path

    @classmethod
    def load(cls, filepath: str | Path) -> "HousePriceStackingEnsemble":
        return joblib.load(filepath)


def create_house_price_stacking_regressor(**kwargs: Any) -> HousePriceStackingEnsemble:
    return HousePriceStackingEnsemble(**kwargs)


# Backward-compatible alias.
StackingEnsemble = HousePriceStackingEnsemble
