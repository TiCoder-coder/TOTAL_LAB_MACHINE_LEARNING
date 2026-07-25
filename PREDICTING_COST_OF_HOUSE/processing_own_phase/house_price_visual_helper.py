from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

try:
    import seaborn as sns
except Exception:  # pragma: no cover
    sns = None

from IPython.display import HTML, display
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


STYLE = {
    "primary": "#164E63",
    "primary_dark": "#083344",
    "blue": "#0B3D91",
    "soft_blue": "#EAF2FF",
    "green": "#1B9E77",
    "soft_green": "#DDEFE8",
    "yellow": "#F6C85F",
    "soft_yellow": "#FFF4D6",
    "red": "#D95F02",
    "soft_red": "#FADBD8",
    "purple": "#7570B3",
    "soft_purple": "#EFE7F4",
    "gray": "#F5F7FA",
    "border": "#D7DEE8",
    "text": "#333333",
}


def display_html(html: str) -> None:
    display(HTML(html))


def install_visual_style() -> None:
    display_html(
        f"""
        <style>
        .hp-cover {{
            border-radius: 8px;
            background: linear-gradient(90deg, {STYLE['primary_dark']}, {STYLE['primary']});
            color: white;
            padding: 24px 28px;
            margin: 8px 0 18px 0;
            font-family: Segoe UI, Arial, sans-serif;
        }}
        .hp-cover h1 {{
            margin: 0;
            font-size: 31px;
            letter-spacing: 0;
        }}
        .hp-cover p {{
            margin: 8px 0 0 0;
            font-size: 15px;
            opacity: 0.95;
        }}
        .hp-section {{
            border-left: 6px solid {STYLE['primary']};
            background: {STYLE['gray']};
            padding: 13px 17px;
            margin: 14px 0;
            border-radius: 6px;
            font-family: Segoe UI, Arial, sans-serif;
        }}
        .hp-section h2, .hp-section h3 {{
            margin: 0 0 5px 0;
            color: {STYLE['primary_dark']};
            letter-spacing: 0;
        }}
        .hp-section p {{
            margin: 0;
            color: {STYLE['text']};
            line-height: 1.45;
        }}
        .hp-info-box {{
            border-left: 5px solid {STYLE['blue']};
            border-radius: 6px;
            padding: 12px 15px;
            margin: 12px 0;
            font-family: Segoe UI, Arial, sans-serif;
            color: {STYLE['text']};
        }}
        .hp-info-box ul {{
            margin: 8px 0 0 18px;
        }}
        .hp-card-title {{
            margin: 0 0 12px 0;
            color: {STYLE['blue']};
            font-family: Segoe UI, Arial, sans-serif;
            text-align: center;
        }}
        .hp-metric-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
            gap: 10px;
            margin: 10px 0 16px 0;
        }}
        .hp-metric-card {{
            border: 1px solid {STYLE['border']};
            border-radius: 6px;
            padding: 12px 14px;
            background: white;
            font-family: Segoe UI, Arial, sans-serif;
            box-shadow: 0 1px 2px rgba(0,0,0,0.04);
        }}
        .hp-metric-label {{
            color: {STYLE['text']};
            font-size: 12px;
            font-weight: 700;
            text-transform: uppercase;
        }}
        .hp-metric-value {{
            color: {STYLE['primary_dark']};
            font-size: 21px;
            font-weight: 800;
            margin-top: 5px;
        }}
        </style>
        """
    )


def display_cover(title: str, subtitle: str) -> None:
    display_html(
        f"""
        <div class="hp-cover">
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """
    )


def display_section(title: str, subtitle: Optional[str] = None) -> None:
    subtitle_html = f"<p>{subtitle}</p>" if subtitle else ""
    display_html(
        f"""
        <div class="hp-section">
            <h2>{title}</h2>
            {subtitle_html}
        </div>
        """
    )


def display_info_box(title: str, lines: Optional[Iterable[str]] = None, color: str = "blue") -> None:
    palette = {
        "blue": (STYLE["blue"], STYLE["soft_blue"]),
        "green": (STYLE["green"], STYLE["soft_green"]),
        "yellow": ("#8A6500", STYLE["soft_yellow"]),
        "red": (STYLE["red"], STYLE["soft_red"]),
        "purple": (STYLE["purple"], STYLE["soft_purple"]),
    }
    accent, background = palette.get(color, palette["blue"])
    if lines is None:
        display_html(
            f"""
            <div class="hp-info-box" style="border-left-color:{accent}; background:{background};">
                {title}
            </div>
            """
        )
        return

    item_html = "".join(f"<li>{line}</li>" for line in lines)
    display_html(
        f"""
        <div class="hp-info-box" style="border-left-color:{accent}; background:{background};">
            <strong>{title}</strong>
            <ul>{item_html}</ul>
        </div>
        """
    )


def display_metric_cards(metrics, title: Optional[str] = None) -> None:
    title_html = f"<h3 class='hp-card-title'>{title}</h3>" if title else ""
    cards = []
    if isinstance(metrics, dict):
        items = metrics.items()
    else:
        items = [(m.get("label", ""), m.get("value", "")) for m in metrics]

    for key, value in items:
        cards.append(
            f"""
            <div class="hp-metric-card">
                <div class="hp-metric-label">{key}</div>
                <div class="hp-metric-value">{value}</div>
            </div>
            """
        )
    display_html(
        f"""
        <div class="hp-card-wrap">
            {title_html}
            <div class="hp-metric-grid">{''.join(cards)}</div>
        </div>
        """
    )


def style_dataframe(df: pd.DataFrame, caption: Optional[str] = None, precision: int = 4):
    styler = (
        df.style
        .set_table_styles(
            [
                {
                    "selector": "caption",
                    "props": [
                        ("caption-side", "top"),
                        ("font-size", "18px"),
                        ("font-weight", "700"),
                        ("color", STYLE["blue"]),
                        ("padding", "10px"),
                    ],
                },
                {
                    "selector": "th",
                    "props": [
                        ("background", STYLE["blue"]),
                        ("color", "white"),
                        ("font-weight", "700"),
                        ("border", f"1px solid {STYLE['border']}"),
                        ("padding", "8px"),
                    ],
                },
                {
                    "selector": "td",
                    "props": [
                        ("border", f"1px solid {STYLE['border']}"),
                        ("padding", "7px"),
                        ("color", STYLE["text"]),
                    ],
                },
                {"selector": "tbody tr:nth-child(even)", "props": [("background", STYLE["soft_blue"])]},
                {"selector": "tbody tr:nth-child(odd)", "props": [("background", "white")]},
            ]
        )
        .format(precision=precision)
    )
    if caption:
        styler = styler.set_caption(caption)
    return styler


def display_styled_table(
    df: pd.DataFrame,
    caption: Optional[str] = None,
    precision: int = 4,
    max_rows: Optional[int] = 50,
) -> None:
    display_df = df.head(max_rows).copy() if max_rows is not None else df.copy()
    display(style_dataframe(display_df, caption=caption, precision=precision))


def save_current_figure(filename: str, figure_dir: Optional[Path] = None, dpi: int = 150) -> Path:
    output_dir = Path(figure_dir) if figure_dir is not None else Path.cwd()
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / filename
    plt.savefig(path, bbox_inches="tight", dpi=dpi)
    print(f"Saved figure: {path}")
    return path


def rmse_score(y_true, y_pred) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def mape_score(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = y_true != 0
    if not np.any(mask):
        return float("nan")
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def evaluate_regression(y_true, y_pred, model_name: str = "model") -> dict:
    return {
        "model": model_name,
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": rmse_score(y_true, y_pred),
        "R2": float(r2_score(y_true, y_pred)),
        "MAPE_%": mape_score(y_true, y_pred),
        "MAPE_percent": mape_score(y_true, y_pred),
    }


def plot_hist(
    series: pd.Series,
    title: str,
    xlabel: str,
    bins: int = 50,
    save_name: Optional[str] = None,
    figure_dir: Optional[Path] = None,
    color: Optional[str] = None,
) -> None:
    plt.figure(figsize=(8, 5))
    plt.hist(series.dropna(), bins=bins, color=color or STYLE["blue"], alpha=0.78)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("Frequency")
    plt.grid(alpha=0.3)
    if save_name:
        save_current_figure(save_name, figure_dir=figure_dir)
    plt.show()


def plot_actual_vs_predicted(y_true, y_pred, title: str = "Actual vs Predicted", save_name: Optional[str] = None, figure_dir: Optional[Path] = None) -> None:
    plt.figure(figsize=(7, 7))
    plt.scatter(y_true, y_pred, alpha=0.4, color=STYLE["blue"])
    min_value = min(np.min(y_true), np.min(y_pred))
    max_value = max(np.max(y_true), np.max(y_pred))
    plt.plot([min_value, max_value], [min_value, max_value], linestyle="--", color=STYLE["red"])
    plt.title(title)
    plt.xlabel("Actual Price")
    plt.ylabel("Predicted Price")
    plt.grid(alpha=0.3)
    if save_name:
        save_current_figure(save_name, figure_dir=figure_dir)
    plt.show()


def plot_residuals(y_true, y_pred, title: str = "Residual Plot", save_name: Optional[str] = None, figure_dir: Optional[Path] = None) -> None:
    residuals = y_true - y_pred
    plt.figure(figsize=(8, 5))
    plt.scatter(y_pred, residuals, alpha=0.4, color=STYLE["purple"])
    plt.axhline(0, linestyle="--", color=STYLE["red"])
    plt.title(title)
    plt.xlabel("Predicted Price")
    plt.ylabel("Residual = Actual - Predicted")
    plt.grid(alpha=0.3)
    if save_name:
        save_current_figure(save_name, figure_dir=figure_dir)
    plt.show()


def plot_hist_kde_grid(
    df: pd.DataFrame,
    columns: list[str],
    title: str,
    ncols: int = 2,
    bins: int = 40,
    save_name: Optional[str] = None,
    figure_dir: Optional[Path] = None,
) -> None:
    columns = [col for col in columns if col in df.columns]
    if not columns:
        return
    ncols = max(1, int(ncols))
    nrows = int(np.ceil(len(columns) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(7 * ncols, 4.3 * nrows))
    axes = np.asarray(axes).reshape(-1)
    for ax, col in zip(axes, columns):
        values = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
        if len(values) == 0:
            ax.text(0.5, 0.5, "No numeric data", ha="center", va="center")
            ax.set_title(col)
            continue
        if sns is not None:
            sns.histplot(values, bins=bins, kde=True, ax=ax, color=STYLE["primary"], edgecolor="white")
        else:
            ax.hist(values, bins=bins, color=STYLE["primary"], alpha=0.75)
        ax.set_title(f"Histogram + KDE - {col}")
        ax.set_xlabel(col)
        ax.set_ylabel("Count / Density")
        ax.grid(alpha=0.25)
    for ax in axes[len(columns):]:
        ax.axis("off")
    fig.suptitle(title, fontsize=15, fontweight="bold", y=1.01)
    plt.tight_layout()
    if save_name:
        save_current_figure(save_name, figure_dir=figure_dir)
    plt.show()


def plot_correlation_heatmap_with_distributions(
    df: pd.DataFrame,
    columns: list[str],
    title: str,
    figure_dir: Optional[Path] = None,
    heatmap_save_name: Optional[str] = None,
    distribution_save_name: Optional[str] = None,
    distribution_ncols: int = 2,
) -> pd.DataFrame:
    numeric_df = df[columns].apply(pd.to_numeric, errors="coerce")
    corr_matrix = numeric_df.corr(numeric_only=True)
    plt.figure(figsize=(max(9, len(corr_matrix.columns) * 0.8), max(7, len(corr_matrix.index) * 0.65)))
    if sns is not None:
        sns.heatmap(
            corr_matrix,
            annot=True,
            fmt=".2f",
            cmap="RdBu_r",
            center=0,
            square=False,
            linewidths=0.5,
            cbar_kws={"label": "Correlation"},
        )
    else:
        plt.imshow(corr_matrix, aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1)
        plt.colorbar(label="Correlation")
        plt.xticks(range(len(corr_matrix.columns)), corr_matrix.columns, rotation=90)
        plt.yticks(range(len(corr_matrix.index)), corr_matrix.index)
        for i in range(corr_matrix.shape[0]):
            for j in range(corr_matrix.shape[1]):
                plt.text(j, i, f"{corr_matrix.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
    plt.title(title)
    plt.tight_layout()
    if heatmap_save_name:
        save_current_figure(heatmap_save_name, figure_dir=figure_dir)
    plt.show()

    plot_hist_kde_grid(
        numeric_df,
        columns=list(corr_matrix.columns),
        title=f"Histogram + KDE under heatmap - {title}",
        ncols=distribution_ncols,
        save_name=distribution_save_name,
        figure_dir=figure_dir,
    )
    return corr_matrix
