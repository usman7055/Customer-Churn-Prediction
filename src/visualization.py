"""All charts used by the dashboard and by the training report.

Every function returns a Matplotlib Figure so it can be displayed with
Streamlit (``st.pyplot``) or saved as PNG.  A non-interactive Agg backend is
selected so the charts also work on headless servers (for example Ubuntu).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # must be set before importing pyplot

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import FIGURES_DIR

# Brand colours (blue / white theme with an orange highlight for churn)
BLUE = "#2563EB"
DEEP_BLUE = "#1D4ED8"
LIGHT_BLUE = "#60A5FA"
ORANGE = "#F97316"
RED = "#DC2626"
GREEN = "#059669"
GRAY = "#64748B"
SLATE = "#334155"
GRID = "#E2E8F0"

CHURN_PALETTE = {"No": BLUE, "Yes": ORANGE}
MODEL_COLORS = {
    "Logistic Regression": DEEP_BLUE,
    "Decision Tree": LIGHT_BLUE,
    "Random Forest": ORANGE,
}
MODEL_ORDER = ["Logistic Regression", "Decision Tree", "Random Forest"]
DEFAULT_FIGSIZE = (6.4, 4.3)


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------
def _figure(figsize=DEFAULT_FIGSIZE):
    fig, ax = plt.subplots(figsize=figsize, dpi=110)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    return fig, ax


def _style_axes(ax, grid_axis: str = "y") -> None:
    """Apply the clean blue/white chart style to an axis."""
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#CBD5E1")
    ax.tick_params(colors=SLATE, labelsize=9.5)


def _style_title(ax, title: str) -> None:
    ax.set_title(title, color="#0F172A", fontsize=12.5, fontweight="bold", pad=12)


def _with_churn_label(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    data["Churn Label"] = data["Churn Value"].map({0: "No", 1: "Yes"})
    return data


def _rename_churn_legend(ax) -> None:
    legend = ax.get_legend()
    if legend is None:
        return
    for text, label in zip(legend.get_texts(), ["Stayed", "Churned"]):
        text.set_text(label)
    legend.set_title("Churn")
    frame = legend.get_frame()
    frame.set_facecolor("white")
    frame.set_edgecolor(GRID)


def _empty_figure(message: str, figsize=DEFAULT_FIGSIZE):
    fig, ax = _figure(figsize)
    ax.axis("off")
    ax.text(
        0.5,
        0.5,
        message,
        ha="center",
        va="center",
        color=GRAY,
        fontsize=11,
        transform=ax.transAxes,
    )
    return fig


def _pretty_feature_name(name: str) -> str:
    if "_" in name:
        base, value = name.split("_", 1)
        return f"{base} = {value}"
    return name


# ---------------------------------------------------------------------------
# EDA charts
# ---------------------------------------------------------------------------
def plot_churn_distribution(df: pd.DataFrame):
    """Bar chart with counts and percentages of stayed vs churned customers."""
    counts = df["Churn Value"].value_counts().reindex([0, 1]).fillna(0)
    total = float(counts.sum())
    if total == 0:
        return _empty_figure("No data available for the churn distribution.")

    fig, ax = _figure()
    labels = ["Stayed", "Churned"]
    colors = [BLUE, ORANGE]
    bars = ax.bar(labels, counts.values, color=colors, width=0.55)
    for bar, value in zip(bars, counts.values):
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height + total * 0.015,
            f"{int(value):,}\n({value / total:.1%})",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
            color="#0F172A",
        )
    ax.set_ylabel("Number of customers")
    ax.set_ylim(0, counts.max() * 1.24)
    _style_title(ax, "Churn Distribution")
    _style_axes(ax, "y")
    fig.tight_layout()
    return fig


def plot_tenure_by_churn(df: pd.DataFrame):
    """Overlapping histogram of customer tenure split by churn."""
    data = _with_churn_label(df)
    fig, ax = _figure()
    sns.histplot(
        data=data,
        x="Tenure Months",
        hue="Churn Label",
        hue_order=["No", "Yes"],
        palette=CHURN_PALETTE,
        multiple="layer",
        stat="count",
        bins=24,
        alpha=0.65,
        edgecolor="white",
        ax=ax,
    )
    _rename_churn_legend(ax)
    ax.set_xlabel("Tenure (months)")
    ax.set_ylabel("Number of customers")
    _style_title(ax, "Customer Tenure by Churn")
    _style_axes(ax, "y")
    fig.tight_layout()
    return fig


def plot_contract_churn(df: pd.DataFrame):
    """Churn rate for each contract type (with customer counts)."""
    order = ["Month-to-month", "One year", "Two year"]
    stats = df.groupby("Contract")["Churn Value"].agg(["count", "mean"]).reindex(order).dropna()
    if stats.empty:
        return _empty_figure("No contract data available.")

    palette = {"Month-to-month": ORANGE, "One year": LIGHT_BLUE, "Two year": DEEP_BLUE}
    rates = stats["mean"] * 100
    fig, ax = _figure()
    sns.barplot(
        x=list(stats.index),
        y=rates.values,
        hue=list(stats.index),
        palette=palette,
        legend=False,
        width=0.6,
        ax=ax,
    )
    for index, (rate, count) in enumerate(zip(rates.values, stats["count"].values)):
        ax.text(
            index,
            rate + rates.max() * 0.05,
            f"{rate:.1f}%\n(n={int(count):,})",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
            color="#0F172A",
        )
    ax.set_xlabel("")
    ax.set_ylabel("Churn rate (%)")
    ax.set_ylim(0, rates.max() * 1.28)
    _style_title(ax, "Churn Rate by Contract Type")
    _style_axes(ax, "y")
    fig.tight_layout()
    return fig


def plot_payment_method_churn(df: pd.DataFrame):
    """Horizontal bars showing churn rate for each payment method."""
    stats = (
        df.groupby("Payment Method")["Churn Value"]
        .agg(["count", "mean"])
        .sort_values("mean", ascending=True)
    )
    if stats.empty:
        return _empty_figure("No payment method data available.")

    rates = stats["mean"] * 100
    colors = [ORANGE if rate == rates.max() else BLUE for rate in rates.values]
    fig, ax = _figure((6.6, 4.3))
    ax.barh(stats.index, rates.values, color=colors, height=0.6)
    for index, (rate, count) in enumerate(zip(rates.values, stats["count"].values)):
        ax.text(
            rate + rates.max() * 0.025,
            index,
            f"{rate:.1f}%  (n={int(count):,})",
            va="center",
            ha="left",
            fontsize=9.5,
            fontweight="bold",
            color="#0F172A",
        )
    ax.set_xlabel("Churn rate (%)")
    ax.set_xlim(0, rates.max() * 1.42)
    _style_title(ax, "Churn Rate by Payment Method")
    _style_axes(ax, "x")
    fig.tight_layout()
    return fig


def plot_gender_churn(df: pd.DataFrame):
    """Churn rate by gender (shows that the difference is small)."""
    order = [value for value in ["Female", "Male"] if value in set(df["Gender"].dropna())]
    stats = df.groupby("Gender")["Churn Value"].agg(["count", "mean"]).reindex(order).dropna()
    if stats.empty:
        return _empty_figure("No gender data available.")

    rates = stats["mean"] * 100
    fig, ax = _figure()
    bars = ax.bar(
        stats.index,
        rates.values,
        color=[DEEP_BLUE, LIGHT_BLUE][: len(stats)],
        width=0.48,
    )
    for bar, rate, count in zip(bars, rates.values, stats["count"].values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + rates.max() * 0.06,
            f"{rate:.1f}%\n(n={int(count):,})",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
            color="#0F172A",
        )
    ax.set_xlabel("")
    ax.set_ylabel("Churn rate (%)")
    ax.set_ylim(0, max(rates.max() * 1.35, 10))
    _style_title(ax, "Churn Rate by Gender")
    _style_axes(ax, "y")
    fig.tight_layout()
    return fig


def plot_monthly_charges_by_churn(df: pd.DataFrame):
    """Box plot comparing monthly charges of stayers and churners."""
    data = _with_churn_label(df)
    fig, ax = _figure()
    sns.boxplot(
        data=data,
        x="Churn Label",
        y="Monthly Charges",
        hue="Churn Label",
        order=["No", "Yes"],
        hue_order=["No", "Yes"],
        palette=CHURN_PALETTE,
        legend=False,
        width=0.45,
        flierprops={
            "marker": "o",
            "markersize": 3,
            "alpha": 0.45,
            "markerfacecolor": "#94A3B8",
            "markeredgecolor": "none",
        },
        ax=ax,
    )
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Stayed", "Churned"])
    ax.set_xlabel("")
    ax.set_ylabel("Monthly charges ($)")
    _style_title(ax, "Monthly Charges by Churn")
    _style_axes(ax, "y")
    fig.tight_layout()
    return fig


def plot_total_charges_vs_tenure(df: pd.DataFrame):
    """Scatter plot of total charges against tenure, coloured by churn."""
    data = _with_churn_label(df)
    fig, ax = _figure()
    sns.scatterplot(
        data=data,
        x="Tenure Months",
        y="Total Charges",
        hue="Churn Label",
        hue_order=["No", "Yes"],
        palette=CHURN_PALETTE,
        alpha=0.55,
        s=20,
        edgecolor="none",
        ax=ax,
    )
    _rename_churn_legend(ax)
    ax.set_xlabel("Tenure (months)")
    ax.set_ylabel("Total charges ($)")
    _style_title(ax, "Total Charges vs Tenure by Churn")
    _style_axes(ax, "both")
    fig.tight_layout()
    return fig


def plot_correlation_heatmap(df: pd.DataFrame):
    """Correlation matrix of the numeric features and the churn target."""
    columns = ["Tenure Months", "Monthly Charges", "Total Charges", "Churn Value"]
    available = [column for column in columns if column in df.columns]
    corr = df[available].apply(pd.to_numeric, errors="coerce").corr()

    fig, ax = _figure((6.0, 4.8))
    cmap = sns.diverging_palette(222, 22, as_cmap=True)
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap=cmap,
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=2,
        linecolor="white",
        cbar_kws={"shrink": 0.78},
        annot_kws={"fontsize": 10, "fontweight": "bold"},
        ax=ax,
    )
    ax.set_xticklabels(corr.columns, rotation=20, ha="right", fontsize=9)
    ax.set_yticklabels(corr.index, rotation=0, fontsize=9)
    _style_title(ax, "Correlation Heatmap")
    fig.tight_layout()
    return fig


def plot_churn_reasons(df: pd.DataFrame, top_n: int = 10):
    """Most common churn reasons (available for churned customers only)."""
    reasons = df.loc[df["Churn Value"] == 1, "Churn Reason"].dropna().astype(str).str.strip()
    reasons = reasons[reasons != ""]
    if reasons.empty:
        return _empty_figure("No churn reasons available in the dataset.")

    top = reasons.value_counts().head(top_n).sort_values(ascending=True)
    colors = [ORANGE if value == top.max() else BLUE for value in top.values]

    fig, ax = _figure((6.8, 4.8))
    ax.barh(top.index, top.values, color=colors, height=0.65)
    for index, value in enumerate(top.values):
        ax.text(
            value + top.max() * 0.02,
            index,
            f"{int(value):,}",
            va="center",
            ha="left",
            fontsize=9.5,
            fontweight="bold",
            color="#0F172A",
        )
    ax.set_xlabel("Number of churned customers")
    ax.set_xlim(0, top.max() * 1.2)
    ax.tick_params(axis="y", labelsize=9)
    _style_title(ax, f"Top {len(top)} Reasons Customers Churned")
    _style_axes(ax, "x")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Model evaluation charts
# ---------------------------------------------------------------------------
def plot_model_comparison(metrics_df: pd.DataFrame):
    """Grouped bar chart comparing every metric for every model."""
    frame = metrics_df.copy()
    frame.index.name = "Model"
    metric_order = [metric for metric in frame.columns]
    model_order = [model for model in MODEL_ORDER if model in frame.index] + [
        model for model in frame.index if model not in MODEL_ORDER
    ]

    melted = frame.reset_index().melt(id_vars="Model", var_name="Metric", value_name="Score")
    fig, ax = _figure((7.2, 4.8))
    sns.barplot(
        data=melted,
        x="Metric",
        y="Score",
        hue="Model",
        order=metric_order,
        hue_order=model_order,
        palette=MODEL_COLORS,
        ax=ax,
    )
    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", padding=2, fontsize=7.5, color="#0F172A")
    ax.set_xlabel("")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.2)
    ax.legend(
        title=None,
        loc="upper center",
        ncol=len(model_order),
        frameon=False,
        fontsize=8.5,
    )
    _style_title(ax, "Model Performance Comparison (Test Set)")
    _style_axes(ax, "y")
    fig.tight_layout()
    return fig


def plot_confusion_matrix(cm, model_name: str = ""):
    """Annotated heatmap of a 2x2 confusion matrix."""
    matrix = np.asarray(cm)
    labels = [["True Negative", "False Positive"], ["False Negative", "True Positive"]]
    annot = np.array(
        [
            [f"{int(matrix[row, col]):,}\n{labels[row][col]}" for col in range(2)]
            for row in range(2)
        ]
    )

    fig, ax = _figure((5.4, 4.4))
    sns.heatmap(
        matrix,
        annot=annot,
        fmt="",
        cmap="Blues",
        cbar=False,
        linewidths=2,
        linecolor="white",
        annot_kws={"fontsize": 10.5, "fontweight": "bold"},
        ax=ax,
    )
    ax.set_xticklabels(["Predicted: Stayed", "Predicted: Churned"], fontsize=9.5)
    ax.set_yticklabels(["Actual: Stayed", "Actual: Churned"], fontsize=9.5, rotation=0)
    ax.set_xlabel("")
    ax.set_ylabel("")
    title = f"Confusion Matrix - {model_name}" if model_name else "Confusion Matrix"
    _style_title(ax, title)
    fig.tight_layout()
    return fig


def plot_roc_curves(roc_data: dict, auc_scores: dict | None = None):
    """ROC curves for all models on one chart."""
    if not roc_data:
        return _empty_figure("No ROC curve data available.")

    fig, ax = _figure((6.4, 5.0))
    for name, curve in roc_data.items():
        fpr = np.asarray(curve["fpr"], dtype=float)
        tpr = np.asarray(curve["tpr"], dtype=float)
        label = name
        if auc_scores and name in auc_scores:
            label = f"{name} (AUC = {auc_scores[name]:.3f})"
        ax.plot(
            fpr,
            tpr,
            linewidth=2.2,
            color=MODEL_COLORS.get(name),
            label=label,
        )
    ax.plot([0, 1], [0, 1], linestyle="--", linewidth=1.2, color="#94A3B8", label="Random guess")
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.01)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    legend = ax.legend(loc="lower right", fontsize=8.5, frameon=True)
    legend.get_frame().set_edgecolor(GRID)
    legend.get_frame().set_facecolor("white")
    _style_title(ax, "ROC Curves (Test Set)")
    _style_axes(ax, "both")
    fig.tight_layout()
    return fig


def plot_feature_importance(importance: dict, model_name: str = "", top_n: int = 12):
    """Horizontal bars of the best model's built-in feature importance."""
    if not importance:
        return _empty_figure("No feature importance available for this model.")

    series = pd.Series(importance, dtype=float).sort_values(ascending=False).head(top_n)
    series = series.iloc[::-1]  # smallest at the bottom, largest on top
    values = series.values * 100.0
    labels = [_pretty_feature_name(name) for name in series.index]
    colors = [BLUE] * len(series)
    colors[-1] = ORANGE  # highlight the most important factor

    fig, ax = _figure((6.6, 4.8))
    bars = ax.barh(labels, values, color=colors, height=0.62)
    for bar, value in zip(bars, values):
        ax.text(
            value + max(values) * 0.02,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.1f}%",
            va="center",
            ha="left",
            fontsize=9,
            fontweight="bold",
            color="#0F172A",
        )
    ax.set_xlabel("Share of model importance (%)")
    ax.set_xlim(0, max(values) * 1.25)
    ax.tick_params(axis="y", labelsize=9)
    title = f"Feature Importance - {model_name}" if model_name else "Feature Importance"
    _style_title(ax, title)
    _style_axes(ax, "x")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Prediction explanation chart
# ---------------------------------------------------------------------------
def plot_factor_impacts(impacts_df: pd.DataFrame, title: str = "What is driving this prediction?"):
    """Diverging bars showing how each factor changes the churn probability."""
    if impacts_df is None or impacts_df.empty:
        return _empty_figure("No explanation available for this prediction.")

    data = impacts_df.sort_values("impact", ascending=True).reset_index(drop=True)
    labels = []
    for _, row in data.iterrows():
        feature = str(row["feature"])
        value = row["value"]
        if feature == "Tenure Months":
            text = f"{int(round(float(value)))} months"
        elif feature in ("Monthly Charges", "Total Charges"):
            text = f"${float(value):,.2f}"
        else:
            text = str(value)
        labels.append(f"{feature}: {text}")

    values = data["impact"].astype(float).values
    colors = [ORANGE if value > 0 else BLUE if value < 0 else "#94A3B8" for value in values]
    max_abs = float(np.abs(values).max()) if len(values) else 0.0
    limit = max(max_abs * 1.38, 2.0)
    pad = limit * 0.025

    fig, ax = _figure((6.8, 0.62 * len(data) + 1.9))
    positions = np.arange(len(data))
    ax.barh(positions, values, color=colors, height=0.6)
    ax.set_yticks(positions)
    ax.set_yticklabels(labels, fontsize=9.2, color="#0F172A")
    ax.axvline(0, color="#475569", linewidth=0.9)
    for position, value in zip(positions, values):
        if value > 0:
            ax.text(value + pad, position, f"+{value:.1f} pp", va="center", ha="left", fontsize=9, fontweight="bold", color="#9A3412")
        elif value < 0:
            ax.text(value - pad, position, f"{value:.1f} pp", va="center", ha="right", fontsize=9, fontweight="bold", color=DEEP_BLUE)
        else:
            ax.text(pad, position, "0.0 pp", va="center", ha="left", fontsize=9, color=GRAY)
    ax.set_xlim(-limit, limit)
    ax.set_xlabel("Change in churn probability if this detail matched a typical customer (percentage points)", fontsize=9.2)
    _style_title(ax, title)
    _style_axes(ax, "x")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Batch export of EDA figures (used by `python -m src.train`)
# ---------------------------------------------------------------------------
def save_eda_figures(df: pd.DataFrame, output_dir: Path | str = FIGURES_DIR) -> list[Path]:
    """Save all EDA charts as PNG files and return the list of written paths."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    charts = {
        "01_churn_distribution.png": plot_churn_distribution(df),
        "02_tenure_by_churn.png": plot_tenure_by_churn(df),
        "03_contract_churn.png": plot_contract_churn(df),
        "04_payment_method_churn.png": plot_payment_method_churn(df),
        "05_monthly_charges_by_churn.png": plot_monthly_charges_by_churn(df),
        "06_gender_churn.png": plot_gender_churn(df),
        "07_total_charges_vs_tenure.png": plot_total_charges_vs_tenure(df),
        "08_correlation_heatmap.png": plot_correlation_heatmap(df),
        "09_churn_reasons.png": plot_churn_reasons(df),
    }

    saved_paths: list[Path] = []
    for filename, figure in charts.items():
        path = output_dir / filename
        figure.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
        plt.close(figure)
        saved_paths.append(path)
    return saved_paths
