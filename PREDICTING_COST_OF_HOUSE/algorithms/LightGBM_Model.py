from __future__ import annotations

from typing import Any, Dict, Optional

from sklearn.ensemble import HistGradientBoostingRegressor

try:
    from lightgbm import LGBMRegressor
    LIGHTGBM_AVAILABLE = True
    LIGHTGBM_IMPORT_ERROR = ""
except Exception as exc:  # pragma: no cover
    LGBMRegressor = None  # type: ignore
    LIGHTGBM_AVAILABLE = False
    LIGHTGBM_IMPORT_ERROR = f"{type(exc).__name__}: {exc}"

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


DEFAULT_LIGHTGBM_HOUSE_PARAMS: Dict[str, Any] = {
    "n_estimators": 600,
    "learning_rate": 0.04,
    "num_leaves": 63,
    "max_depth": -1,
    "min_child_samples": 20,
    "subsample": 0.9,
    "colsample_bytree": 0.9,
    "reg_alpha": 0.05,
    "reg_lambda": 0.20,
    "n_jobs": -1,
    "random_state": 42,
    "verbosity": -1,
}

FALLBACK_LIGHTGBM_HOUSE_PARAMS: Dict[str, Any] = {
    "max_iter": 650,
    "learning_rate": 0.05,
    "max_leaf_nodes": 63,
    "l2_regularization": 0.10,
    "early_stopping": True,
    "random_state": 42,
}


class HousePriceLightGBMRegressor(HousePriceRegressorMixin):
    """LightGBM regressor for house price prediction with a clear sklearn fallback."""

    algorithm_name = "LightGBM"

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
        if LIGHTGBM_AVAILABLE:
            params = merge_params(DEFAULT_LIGHTGBM_HOUSE_PARAMS, self.params, **self.kwargs)
            params = {k: v for k, v in params.items() if k in LGBMRegressor().get_params()}
            params["random_state"] = self.random_state
            self.model_status_ = HousePriceModelStatus(
                algorithm="LightGBM",
                requested_library="lightgbm",
                available=True,
                active_estimator="LGBMRegressor",
                using_fallback=False,
                note="Native LightGBM is installed and used.",
            )
            return LGBMRegressor(**params)

        if not self.fallback_if_missing:
            raise ImportError(f"LightGBM is not installed. {LIGHTGBM_IMPORT_ERROR}")

        params = merge_params(FALLBACK_LIGHTGBM_HOUSE_PARAMS, self.params, **self.kwargs)
        params = {k: v for k, v in params.items() if k in HistGradientBoostingRegressor().get_params()}
        params["random_state"] = self.random_state
        self.model_status_ = HousePriceModelStatus(
            algorithm="LightGBM",
            requested_library="lightgbm",
            available=False,
            active_estimator="HistGradientBoostingRegressor",
            using_fallback=True,
            note=f"lightgbm missing; using sklearn HistGradientBoosting fallback. {LIGHTGBM_IMPORT_ERROR}",
        )
        return HistGradientBoostingRegressor(**params)


def create_lightgbm_regressor(**kwargs: Any) -> HousePriceLightGBMRegressor:
    return HousePriceLightGBMRegressor(**kwargs)


def get_lightgbm_status() -> Dict[str, Any]:
    if LIGHTGBM_AVAILABLE:
        status = HousePriceModelStatus(
            algorithm="LightGBM",
            requested_library="lightgbm",
            available=True,
            active_estimator="LGBMRegressor",
            using_fallback=False,
            note="Native LightGBM is available.",
        )
    else:
        status = HousePriceModelStatus(
            algorithm="LightGBM",
            requested_library="lightgbm",
            available=False,
            active_estimator="HistGradientBoostingRegressor fallback",
            using_fallback=True,
            note=LIGHTGBM_IMPORT_ERROR,
        )
    return status.to_dict()


LightGBMHousePriceModel = HousePriceLightGBMRegressor
