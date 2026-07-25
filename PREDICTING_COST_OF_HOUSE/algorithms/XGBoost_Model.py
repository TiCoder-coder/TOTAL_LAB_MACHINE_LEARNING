from __future__ import annotations

from typing import Any, Dict, Optional

from sklearn.ensemble import HistGradientBoostingRegressor

try:
    from xgboost import XGBRegressor
    XGBOOST_AVAILABLE = True
    XGBOOST_IMPORT_ERROR = ""
except Exception as exc:  # pragma: no cover
    XGBRegressor = None  # type: ignore
    XGBOOST_AVAILABLE = False
    XGBOOST_IMPORT_ERROR = f"{type(exc).__name__}: {exc}"

try:
    from .house_price_model_utils import (
        HousePriceModelStatus,
        HousePriceRegressorMixin,
        merge_params,
    )
except ImportError:  # pragma: no cover
    from house_price_model_utils import (
        HousePriceModelStatus,
        HousePriceRegressorMixin,
        merge_params,
    )


DEFAULT_XGBOOST_HOUSE_PARAMS: Dict[str, Any] = {
    "n_estimators": 650,
    "learning_rate": 0.04,
    "max_depth": 5,
    "min_child_weight": 2,
    "subsample": 0.90,
    "colsample_bytree": 0.90,
    "reg_alpha": 0.05,
    "reg_lambda": 0.50,
    "objective": "reg:squarederror",
    "tree_method": "hist",
    "n_jobs": -1,
    "random_state": 42,
    "verbosity": 0,
}

FALLBACK_XGBOOST_HOUSE_PARAMS: Dict[str, Any] = {
    "max_iter": 650,
    "learning_rate": 0.05,
    "max_leaf_nodes": 63,
    "max_depth": None,
    "min_samples_leaf": 4,
    "l2_regularization": 0.10,
    "early_stopping": True,
    "random_state": 42,
}


class HousePriceXGBoostRegressor(HousePriceRegressorMixin):
    """XGBoost regressor for house price prediction with a clear sklearn fallback."""

    algorithm_name = "XGBoost"

    def __init__(
        self,
        params: Optional[Dict[str, Any]] = None,
        random_state: int = 42,
        fallback_if_missing: bool = True,
        **kwargs: Any,
    ):
        self.params = params
        self.random_state = random_state
        self.fallback_if_missing = fallback_if_missing
        self.kwargs = kwargs

    def _build_estimator(self):
        if XGBOOST_AVAILABLE:
            params = merge_params(DEFAULT_XGBOOST_HOUSE_PARAMS, self.params, **self.kwargs)
            params = {k: v for k, v in params.items() if k in XGBRegressor().get_params()}
            params["random_state"] = self.random_state
            self.model_status_ = HousePriceModelStatus(
                algorithm="XGBoost",
                requested_library="xgboost",
                available=True,
                active_estimator="XGBRegressor",
                using_fallback=False,
                note="Native XGBoost is installed and used.",
            )
            return XGBRegressor(**params)

        if not self.fallback_if_missing:
            raise ImportError(f"XGBoost is not installed. {XGBOOST_IMPORT_ERROR}")

        params = merge_params(FALLBACK_XGBOOST_HOUSE_PARAMS, self.params, **self.kwargs)
        params = {k: v for k, v in params.items() if k in HistGradientBoostingRegressor().get_params()}
        params["random_state"] = self.random_state
        self.model_status_ = HousePriceModelStatus(
            algorithm="XGBoost",
            requested_library="xgboost",
            available=False,
            active_estimator="HistGradientBoostingRegressor",
            using_fallback=True,
            note=f"xgboost missing; using sklearn HistGradientBoosting fallback. {XGBOOST_IMPORT_ERROR}",
        )
        return HistGradientBoostingRegressor(**params)


def create_xgboost_regressor(**kwargs: Any) -> HousePriceXGBoostRegressor:
    return HousePriceXGBoostRegressor(**kwargs)


def get_xgboost_status() -> Dict[str, Any]:
    if XGBOOST_AVAILABLE:
        status = HousePriceModelStatus(
            algorithm="XGBoost",
            requested_library="xgboost",
            available=True,
            active_estimator="XGBRegressor",
            using_fallback=False,
            note="Native XGBoost is available.",
        )
    else:
        status = HousePriceModelStatus(
            algorithm="XGBoost",
            requested_library="xgboost",
            available=False,
            active_estimator="HistGradientBoostingRegressor fallback",
            using_fallback=True,
            note=XGBOOST_IMPORT_ERROR,
        )
    return status.to_dict()


XGBoostHousePriceModel = HousePriceXGBoostRegressor
