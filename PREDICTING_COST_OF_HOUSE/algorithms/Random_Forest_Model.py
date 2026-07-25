from __future__ import annotations

from typing import Any, Dict, Optional

from sklearn.ensemble import RandomForestRegressor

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


DEFAULT_RANDOM_FOREST_HOUSE_PARAMS: Dict[str, Any] = {
    "n_estimators": 400,
    "max_depth": None,
    "min_samples_split": 2,
    "min_samples_leaf": 1,
    "max_features": 0.85,
    "bootstrap": True,
    "max_samples": 0.90,
    "n_jobs": -1,
    "random_state": 42,
}


class HousePriceRandomForestRegressor(HousePriceRegressorMixin):
    """Random Forest Regressor tuned for the California housing price dataset."""

    algorithm_name = "RandomForest"

    def __init__(
        self,
        params: Optional[Dict[str, Any]] = None,
        random_state: int = 42,
        **kwargs: Any,
    ):
        self.params = params
        self.random_state = random_state
        self.kwargs = kwargs
        self.model_status_ = HousePriceModelStatus(
            algorithm="RandomForest",
            requested_library="sklearn",
            available=True,
            active_estimator="RandomForestRegressor",
            using_fallback=False,
            note="Native sklearn RandomForestRegressor is used.",
        )

    def _build_estimator(self):
        params = merge_params(DEFAULT_RANDOM_FOREST_HOUSE_PARAMS, self.params, **self.kwargs)
        params["random_state"] = self.random_state
        return RandomForestRegressor(**params)


def create_random_forest_regressor(**kwargs: Any) -> HousePriceRandomForestRegressor:
    return HousePriceRandomForestRegressor(**kwargs)


def get_random_forest_status() -> Dict[str, Any]:
    return HousePriceModelStatus(
        algorithm="RandomForest",
        requested_library="sklearn",
        available=True,
        active_estimator="RandomForestRegressor",
        using_fallback=False,
        note="Always available through scikit-learn.",
    ).to_dict()


RandomForestHousePriceModel = HousePriceRandomForestRegressor
