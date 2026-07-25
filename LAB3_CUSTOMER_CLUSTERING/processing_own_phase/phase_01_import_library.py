import os
import json
import time
import math
import sys
import warnings
from pathlib import Path
from datetime import datetime

_MPLCONFIGDIR = Path("/Users/ticoder-coder/Documents/MACHINE-LEARNING/LAB/CUSTOMER_CLUSTERING_LATEST/output/matplotlib_cache")
_MPLCONFIGDIR.mkdir(parents=True, exist_ok=True)
os.environ["MPLCONFIGDIR"] = str(_MPLCONFIGDIR)

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import seaborn as sns

from IPython.display import HTML, display

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
    adjusted_rand_score,
    normalized_mutual_info_score,
)
from sklearn.neighbors import NearestNeighbors

import joblib

try:
    import torch
    TORCH_AVAILABLE = True
except Exception:
    torch = None
    TORCH_AVAILABLE = False

warnings.filterwarnings("ignore")

PROJECT_NAME = "CUSTOMER CLUSTERING"
RANDOM_SEED = 42

PROJECT_ROOT = Path("/Users/ticoder-coder/Documents/MACHINE-LEARNING/LAB/CUSTOMER_CLUSTERING_LATEST")
PROCESSING_DIR = PROJECT_ROOT / "processing_own_phase"
DATA_PATH = PROJECT_ROOT / "data" / "marketing_campaign.xls"
OUTPUT_DIR = PROJECT_ROOT / "output"
PLOT_DIR = OUTPUT_DIR / "plots"
ARTIFACT_DIR = OUTPUT_DIR / "artifacts"
LOG_DIR = OUTPUT_DIR / "logs"

for folder in [OUTPUT_DIR, PLOT_DIR, ARTIFACT_DIR, LOG_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

if str(PROCESSING_DIR) not in sys.path:
    sys.path.insert(0, str(PROCESSING_DIR))

K_RANGE = range(2, 13)
FINAL_K_MANUAL = None

np.random.seed(RANDOM_SEED)
if TORCH_AVAILABLE:
    torch.manual_seed(RANDOM_SEED)

pd.set_option("display.max_columns", 80)
pd.set_option("display.width", 160)
pd.set_option("display.max_colwidth", 120)

plt.rcParams["figure.figsize"] = (10, 6)
plt.rcParams["axes.grid"] = True
plt.rcParams["axes.titlesize"] = 13
plt.rcParams["axes.labelsize"] = 11
plt.rcParams["figure.dpi"] = 110
sns.set_theme(style="whitegrid")

STYLE = {
    "primary": "#6B2E2E",
    "primary_dark": "#4E2020",
    "blue": "#0B3D91",
    "soft_blue": "#EAF2FF",
    "green": "#1B9E77",
    "soft_green": "#DDEFE8",
    "yellow": "#F6C85F",
    "soft_yellow": "#FFF4D6",
    "red": "#D95F02",
    "soft_red": "#FADBD8",
    "orange": "#FF7F0E",
    "soft_orange": "#FFE4CC",
    "purple": "#7570B3",
    "soft_purple": "#EFE7F4",
    "gray": "#F5F7FA",
    "border": "#D7DEE8",
    "text": "#333333",
}

CLUSTER_PALETTE = [
    "#1F77B4", "#FF7F0E", "#2CA02C", "#D62728", "#9467BD", "#8C564B",
    "#E377C2", "#7F7F7F", "#BCBD22", "#17BECF", "#4E79A7", "#F28E2B",
]

def display_html(html: str):
    display(HTML(html))


def display_section_header(title: str, subtitle: str | None = None, level: int = 2):
    subtitle_html = f"<p class='cc-subtitle'>{subtitle}</p>" if subtitle else ""
    display_html(f"""
    <div class="cc-section cc-level-{level}">
        <h{level}>{title}</h{level}>
        {subtitle_html}
    </div>
    """)


def display_info_box(title: str, lines: list[str], color: str = "blue"):
    palette = {
        "blue": (STYLE["blue"], STYLE["soft_blue"]),
        "green": (STYLE["green"], STYLE["soft_green"]),
        "yellow": ("#8A6500", STYLE["soft_yellow"]),
        "red": (STYLE["red"], STYLE["soft_red"]),
        "purple": (STYLE["purple"], STYLE["soft_purple"]),
    }
    accent, background = palette.get(color, palette["blue"])
    item_html = "".join(f"<li>{line}</li>" for line in lines)
    display_html(f"""
    <div class="cc-info-box" style="border-left-color:{accent}; background:{background};">
        <strong>{title}</strong>
        <ul>{item_html}</ul>
    </div>
    """)


def display_metric_cards(metrics: dict, title: str | None = None):
    title_html = f"<h3 class='cc-card-title'>{title}</h3>" if title else ""
    cards = []
    for key, value in metrics.items():
        cards.append(f"""
        <div class="cc-metric-card">
            <div class="cc-metric-label">{key}</div>
            <div class="cc-metric-value">{value}</div>
        </div>
        """)
    display_html(f"""
    <div class="cc-card-wrap">
        {title_html}
        <div class="cc-metric-grid">{''.join(cards)}</div>
    </div>
    """)


def style_dataframe(df: pd.DataFrame, caption: str | None = None, precision: int = 4):
    styler = (
        df.style
        .set_table_styles([
            {"selector": "caption", "props": [("caption-side", "top"), ("font-size", "18px"), ("font-weight", "700"), ("color", STYLE["blue"]), ("padding", "10px")]},
            {"selector": "th", "props": [("background", STYLE["blue"]), ("color", "white"), ("font-weight", "700"), ("border", f"1px solid {STYLE['border']}"), ("padding", "8px")]},
            {"selector": "td", "props": [("border", f"1px solid {STYLE['border']}"), ("padding", "7px"), ("color", STYLE["text"])]},
            {"selector": "tbody tr:nth-child(even)", "props": [("background", STYLE["soft_blue"])]},
            {"selector": "tbody tr:nth-child(odd)", "props": [("background", "white")]},
        ])
        .format(precision=precision)
    )
    if caption:
        styler = styler.set_caption(caption)
    return styler


def display_styled_table(df: pd.DataFrame, caption: str | None = None, precision: int = 4):
    display(style_dataframe(df, caption=caption, precision=precision))


def save_current_figure(filename: str, dpi: int = 180):
    path = PLOT_DIR / filename
    plt.savefig(path, dpi=dpi, bbox_inches="tight")
    print(f"Saved figure: {path}")
    return path


def format_ratio(value: float) -> str:
    return f"{value * 100:.2f}%"


def format_count(value) -> str:
    try:
        return f"{int(value):,}"
    except Exception:
        return str(value)

display_html(f"""
<style>
.cc-cover {{
    border-radius: 8px;
    background: linear-gradient(90deg, {STYLE['primary_dark']}, {STYLE['primary']});
    color: white;
    padding: 26px 30px;
    margin: 8px 0 18px 0;
    font-family: Segoe UI, Arial, sans-serif;
}}
.cc-cover h1 {{
    margin: 0;
    font-size: 32px;
    letter-spacing: 0;
}}
.cc-cover p {{
    margin: 8px 0 0 0;
    font-size: 15px;
    opacity: 0.95;
}}
.cc-section {{
    border-left: 6px solid {STYLE['primary']};
    background: {STYLE['gray']};
    padding: 14px 18px;
    margin: 18px 0 14px 0;
    border-radius: 6px;
    font-family: Segoe UI, Arial, sans-serif;
}}
.cc-section h2, .cc-section h3 {{
    margin: 0;
    color: {STYLE['primary_dark']};
    letter-spacing: 0;
}}
.cc-subtitle {{
    margin: 8px 0 0 0;
    color: {STYLE['text']};
    font-size: 14px;
}}
.cc-info-box {{
    border-left: 5px solid;
    border-radius: 6px;
    padding: 12px 16px;
    margin: 12px 0;
    font-family: Segoe UI, Arial, sans-serif;
}}
.cc-info-box ul {{
    margin: 8px 0 0 18px;
}}
.cc-card-wrap {{
    margin: 12px 0;
    font-family: Segoe UI, Arial, sans-serif;
}}
.cc-card-title {{
    color: {STYLE['blue']};
    margin: 0 0 10px 0;
}}
.cc-metric-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
    gap: 10px;
}}
.cc-metric-card {{
    border: 1px solid {STYLE['border']};
    border-radius: 6px;
    background: white;
    padding: 12px;
}}
.cc-metric-label {{
    color: #5B6470;
    font-size: 13px;
    margin-bottom: 6px;
}}
.cc-metric-value {{
    color: {STYLE['primary_dark']};
    font-weight: 700;
    font-size: 20px;
}}
</style>
""")

import phase_log
phase1_log_md, phase1_log_json = phase_log.write_phase_log(
    phase_id="phase_01",
    hypothesis=(
        "Môi trường chạy notebook phải reproducible 100%. Tất cả thư mục output, "
        "logging, artifact phải được tạo sẵn trước khi vào Phase 2 để tránh lỗi IO. "
        "Hệ thống CSS/HTML dùng để hiển thị card/box sẽ chuẩn hoá giao diện cho "
        "tất cả phase sau."
    ),
    configuration={
        "python_version": ">=3.10",
        "core_libraries": {
            "numpy": ">=1.24",
            "pandas": ">=2.0",
            "scikit-learn": ">=1.3 (KMeans, StandardScaler, Pipeline)",
            "matplotlib": ">=3.7",
            "seaborn": ">=0.13",
            "joblib": ">=1.3",
        },
        "optional_libraries": ["torch (CPU) — dùng cho Phase 19 K-Means tracking"],
        "random_seed": RANDOM_SEED,
        "k_range_search": "2 to 12 (range(2, 13))",
        "final_k_manual": FINAL_K_MANUAL,
    },
    data_setup={
        "project_root": str(PROJECT_ROOT),
        "data_path": str(DATA_PATH),
        "output_dir": str(OUTPUT_DIR),
        "plot_dir": str(PLOT_DIR),
        "artifact_dir": str(ARTIFACT_DIR),
        "log_dir": str(LOG_DIR),
        "all_directories_exist": True,
    },
    result={
        "torch_available": bool(TORCH_AVAILABLE),
        "matplotlib_cache_path": str(_MPLCONFIGDIR),
        "pandas_display_max_columns": 80,
        "pandas_display_width": 160,
        "seaborn_theme": "whitegrid",
        "figures_dpi": 180,
        "ui_color_palette_keys": list(STYLE.keys()),
    },
    conclusion=(
        "Môi trường đã sẵn sàng ở mức production-level. Toàn bộ đường dẫn output, "
        "log, artifact đã tạo tự động. Random seed đã được set cho cả numpy (và "
        "torch nếu có) để đảm bảo reproducibility."
    ),
    insights=[
        f"`TORCH_AVAILABLE = {bool(TORCH_AVAILABLE)}`: Phase 19 K-Means tracking "
        "sẽ dùng PyTorch nếu True, fallback NumPy nếu False.",
        "`RANDOM_SEED = 42` được dùng xuyên suốt toàn bộ pipeline (split, "
        "K-Means init, PCA…).",
        "CSS styles (cc-cover, cc-section, cc-info-box, cc-metric-card) đã được "
        "inject vào notebook và sẽ tự động áp dụng cho mọi display output.",
        "Nếu cần thay đổi palette màu, chỉnh ngay tại `STYLE` dict trong file này.",
    ],
)
