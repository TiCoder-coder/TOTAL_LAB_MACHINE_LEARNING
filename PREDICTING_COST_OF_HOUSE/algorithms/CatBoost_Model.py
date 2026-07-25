from __future__ import annotations

from typing import Any, Dict, Optional

from sklearn.ensemble import ExtraTreesRegressor

try:
    from catboost import CatBoostRegressor
    CATBOOST_AVAILABLE = True
    CATBOOST_IMPORT_ERROR = ""
except Exception as exc:  # pragma: no cover
    CatBoostRegressor = None  # type: ignore
    CATBOOST_AVAILABLE = False
    CATBOOST_IMPORT_ERROR = f"{type(exc).__name__}: {exc}"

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


DEFAULT_CATBOOST_HOUSE_PARAMS: Dict[str, Any] = {
    "iterations": 650,
    "learning_rate": 0.04,
    "depth": 6,
    "l2_leaf_reg": 4.0,
    "loss_function": "RMSE",
    "random_seed": 42,
    "verbose": False,
    "allow_writing_files": False,
}

FALLBACK_CATBOOST_HOUSE_PARAMS: Dict[str, Any] = {
    "n_estimators": 450,
    "max_depth": None,
    "min_samples_leaf": 1,
    "max_features": 0.85,
    "bootstrap": False,
    "n_jobs": -1,
    "random_state": 42,
}


class HousePriceCatBoostRegressor(HousePriceRegressorMixin):
    """CatBoost regressor for house price prediction with a clear sklearn fallback."""

    algorithm_name = "CatBoost"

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
        if CATBOOST_AVAILABLE:
            params = merge_params(DEFAULT_CATBOOST_HOUSE_PARAMS, self.params, **self.kwargs)
            params = {k: v for k, v in params.items() if k in CatBoostRegressor().get_params()}
            params["random_seed"] = self.random_state
            self.model_status_ = HousePriceModelStatus(
                algorithm="CatBoost",
                requested_library="catboost",
                available=True,
                active_estimator="CatBoostRegressor",
                using_fallback=False,
                note="Native CatBoost is installed and used.",
            )
            return CatBoostRegressor(**params)

        if not self.fallback_if_missing:
            raise ImportError(f"CatBoost is not installed. {CATBOOST_IMPORT_ERROR}")

        params = merge_params(FALLBACK_CATBOOST_HOUSE_PARAMS, self.params, **self.kwargs)
        params = {k: v for k, v in params.items() if k in ExtraTreesRegressor().get_params()}
        params["random_state"] = self.random_state
        self.model_status_ = HousePriceModelStatus(
            algorithm="CatBoost",
            requested_library="catboost",
            available=False,
            active_estimator="ExtraTreesRegressor",
            using_fallback=True,
            note=f"catboost missing; using sklearn ExtraTrees fallback. {CATBOOST_IMPORT_ERROR}",
        )
        return ExtraTreesRegressor(**params)


def create_catboost_regressor(**kwargs: Any) -> HousePriceCatBoostRegressor:
    return HousePriceCatBoostRegressor(**kwargs)


def get_catboost_status() -> Dict[str, Any]:
    if CATBOOST_AVAILABLE:
        status = HousePriceModelStatus(
            algorithm="CatBoost",
            requested_library="catboost",
            available=True,
            active_estimator="CatBoostRegressor",
            using_fallback=False,
            note="Native CatBoost is available.",
        )
    else:
        status = HousePriceModelStatus(
            algorithm="CatBoost",
            requested_library="catboost",
            available=False,
            active_estimator="ExtraTreesRegressor fallback",
            using_fallback=True,
            note=CATBOOST_IMPORT_ERROR,
        )
    return status.to_dict()


CatBoostHousePriceModel = HousePriceCatBoostRegressor
