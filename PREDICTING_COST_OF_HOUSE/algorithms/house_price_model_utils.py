from __future__ import annotations

import os
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, Optional

import joblib
import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.utils.validation import check_is_fitted


MODEL_DIR = Path(__file__).resolve().parent.parent / "ml_models"
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 1))


@dataclass
class HousePriceModelStatus:
    algorithm: str
    requested_library: str
    available: bool
    active_estimator: str
    using_fallback: bool
    note: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def rmse_score(y_true, y_pred) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def mape_score(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = y_true != 0
    if not np.any(mask):
        return float("nan")
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def evaluate_regression_predictions(y_true, y_pred, model_name: str) -> Dict[str, float | str]:
    return {
        "model": model_name,
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": rmse_score(y_true, y_pred),
        "R2": float(r2_score(y_true, y_pred)),
        "MAPE_%": mape_score(y_true, y_pred),
    }


def merge_params(default_params: Dict[str, Any], params: Optional[Dict[str, Any]], **kwargs: Any) -> Dict[str, Any]:
    merged = dict(default_params)
    if params:
        merged.update(dict(params))
    merged.update(kwargs)
    return merged


class HousePriceRegressorMixin(BaseEstimator, RegressorMixin):
    """Small sklearn-compatible wrapper shared by all house-price regressors."""

    algorithm_name = "HousePriceRegressor"

    def _build_estimator(self):  # pragma: no cover - implemented by children
        raise NotImplementedError

    def fit(self, X, y):
        self.estimator_ = self._build_estimator()
        self.estimator_.fit(X, y)
        self.n_features_in_ = X.shape[1] if hasattr(X, "shape") else None
        if hasattr(X, "columns"):
            self.feature_names_in_ = np.asarray(list(X.columns), dtype=object)
        return self

    def predict(self, X):
        check_is_fitted(self, "estimator_")
        return np.asarray(self.estimator_.predict(X), dtype=float)

    def score(self, X, y):
        return r2_score(y, self.predict(X))

    def evaluate(self, X, y) -> Dict[str, float | str]:
        return evaluate_regression_predictions(y, self.predict(X), self.algorithm_name)

    @property
    def feature_importances_(self):
        check_is_fitted(self, "estimator_")
        if hasattr(self.estimator_, "feature_importances_"):
            return self.estimator_.feature_importances_
        if hasattr(self.estimator_, "coef_"):
            return np.abs(np.ravel(self.estimator_.coef_))
        raise AttributeError(f"{self.algorithm_name} does not expose feature_importances_ or coef_.")

    def save(self, filepath: Optional[str | Path] = None) -> Path:
        check_is_fitted(self, "estimator_")
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        output_path = Path(filepath) if filepath else MODEL_DIR / f"{self.algorithm_name.lower()}_house_price.joblib"
        joblib.dump(self, output_path)
        return output_path
