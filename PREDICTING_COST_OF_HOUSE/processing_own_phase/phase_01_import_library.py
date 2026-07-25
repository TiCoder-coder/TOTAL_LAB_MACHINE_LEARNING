import os
import sys
import json
import math
import warnings
from pathlib import Path
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, HistGradientBoostingRegressor
from sklearn.feature_selection import mutual_info_regression
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 1))

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

NOTEBOOK_DIR = Path.cwd()
PROJECT_ROOT = NOTEBOOK_DIR if (NOTEBOOK_DIR / "data" / "housing.csv").exists() else NOTEBOOK_DIR.parent
if not (PROJECT_ROOT / "data" / "housing.csv").exists():
    PROJECT_ROOT = Path("/Users/ticoder-coder/Documents/MACHINE-LEARNING/LAB/PREDICTING_COST_OF_HOUSE")

PROJECT_DIR = PROJECT_ROOT
DATA_PATH = PROJECT_ROOT / "data" / "housing.csv"
ALGORITHM_DIR = PROJECT_ROOT / "algorithms"
STACKING_DIR = PROJECT_ROOT / "stacking_ensemble"
PROCESSING_DIR = PROJECT_ROOT / "processing_own_phase"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
FIGURE_DIR = OUTPUT_DIR / "figures"
ARTIFACT_DIR = OUTPUT_DIR / "artifacts"

for folder in [OUTPUT_DIR, FIGURE_DIR, ARTIFACT_DIR, PROCESSING_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

for module_dir in [ALGORITHM_DIR, STACKING_DIR, PROCESSING_DIR]:
    if module_dir.exists() and str(module_dir) not in sys.path:
        sys.path.insert(0, str(module_dir))

from Random_Forest_Model import create_random_forest_regressor
from LightGBM_Model import create_lightgbm_regressor
from XGBoost_Model import create_xgboost_regressor
from CatBoost_Model import create_catboost_regressor
from Ensemble_Stacking_Model import HousePriceStackingEnsemble, get_available_house_price_model_status

from house_price_visual_helper import (
    STYLE,
    install_visual_style,
    display_cover,
    display_section,
    display_info_box,
    display_metric_cards,
    display_styled_table,
    save_current_figure,
    evaluate_regression,
    plot_hist,
    plot_actual_vs_predicted,
    plot_residuals,
    plot_correlation_heatmap_with_distributions,
    plot_hist_kde_grid,
)
from house_price_transformers import HousingFeatureEngineer, HousingOutlierClipper

pd.set_option("display.max_columns", 100)
pd.set_option("display.width", 160)
pd.set_option("display.float_format", lambda value: f"{value:,.4f}")
plt.rcParams.update({
    "figure.figsize": (10, 5),
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
})

install_visual_style()
display_cover(
    "Predicting House Price",
    "Regression pipeline with reusable phase modules, HTML tables, EDA diagnostics, base models and stacking ensemble.",
)
PHASE_1_COMPLETE = True
