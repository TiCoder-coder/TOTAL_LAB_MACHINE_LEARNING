from __future__ import annotations

import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin


class HousingFeatureEngineer(BaseEstimator, TransformerMixin):
    """Tao 5 ratio features moi tu total_rooms / total_bedrooms / population / households / median_income.

    KHONG tu xu ly outliers. Bước clip outliers do HousingOutlierClipper dam nhan
    (dat sau FE trong pipeline de FE co the tao features 'tho' truoc).
    """

    def __init__(self):
        self.feature_names_out_ = None

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X_new = X.copy()
        eps = 1e-9

        X_new["rooms_per_household"] = X_new["total_rooms"] / (X_new["households"] + eps)
        X_new["bedrooms_per_room"] = X_new["total_bedrooms"] / (X_new["total_rooms"] + eps)
        X_new["population_per_household"] = X_new["population"] / (X_new["households"] + eps)
        X_new["bedrooms_per_household"] = X_new["total_bedrooms"] / (X_new["households"] + eps)
        X_new["income_per_room"] = X_new["median_income"] / (X_new["rooms_per_household"] + eps)

        self.feature_names_out_ = X_new.columns.tolist()
        return X_new

    def get_feature_names_out(self, input_features=None):
        if self.feature_names_out_ is not None:
            return np.array(self.feature_names_out_)
        return np.array(input_features if input_features is not None else [])


class HousingOutlierClipper(BaseEstimator, TransformerMixin):
    """Clip outliers cho 3 ratio features sinh ra boi HousingFeatureEngineer.

    Dat SAU feature engineering trong pipeline de chi clip features moi (ratio),
    giu nguyen gia tri raw cua original features.
    """

    def __init__(self, bedroom_cap: float = 20.0, room_cap: float = 100.0):
        self.bedroom_cap = bedroom_cap
        self.room_cap = room_cap
        self.population_cap_ = None
        self.feature_names_out_ = None

    def fit(self, X, y=None):
        X_df = pd.DataFrame(X).copy() if not isinstance(X, pd.DataFrame) else X.copy()
        if "population_per_household" in X_df.columns:
            self.population_cap_ = float(X_df["population_per_household"].quantile(0.995))
        else:
            self.population_cap_ = float("inf")
        return self

    def transform(self, X):
        X_new = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X).copy()

        if "rooms_per_household" in X_new.columns:
            X_new["rooms_per_household"] = X_new["rooms_per_household"].clip(0, self.room_cap)
        if "bedrooms_per_household" in X_new.columns:
            X_new["bedrooms_per_household"] = X_new["bedrooms_per_household"].clip(0, self.bedroom_cap)
        if "population_per_household" in X_new.columns and self.population_cap_ is not None:
            X_new["population_per_household"] = X_new["population_per_household"].clip(0, self.population_cap_)

        self.feature_names_out_ = X_new.columns.tolist()
        return X_new

    def get_feature_names_out(self, input_features=None):
        if self.feature_names_out_ is not None:
            return np.array(self.feature_names_out_)
        return np.array(input_features if input_features is not None else [])
