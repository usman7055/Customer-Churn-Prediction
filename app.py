"""Customer Churn Prediction System - Streamlit dashboard.

Run from the project root:
    streamlit run app.py

Pages
-----
Home | Dataset Preview | EDA Dashboard | Model Comparison | Predict Churn
"""

from __future__ import annotations

import textwrap
from html import escape

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.config import (
    CATEGORICAL_FEATURES,
    DATA_PATH,
    DECISION_THRESHOLD,
    MODELS_DIR,
)
from src.predict import (
    explain_prediction,
    format_feature_value,
    load_artifacts,
    predict_churn,
    validate_customer_input,
)
from src.preprocessing import clean_data, get_data_quality_report, load_data
from src.train import run_training
from src.visualization import (
    plot_churn_distribution,
    plot_churn_reasons,
    plot_confusion_matrix,
    plot_contract_churn,
    plot_correlation_heatmap,
    plot_factor_impacts,
    plot_feature_importance,
    plot_gender_churn,
    plot_model_comparison,
    plot_monthly_charges_by_churn,
    plot_payment_method_churn,
    plot_roc_curves,
    plot_tenure_by_churn,
    plot_total_charges_vs_tenure,
)

# ---------------------------------------------------------------------------
# Page configuration and constants
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Customer Churn Prediction System",
    page_icon="📉",
    layout="wide",
    initial_sidebar_state="expanded",
)

PAGES = ["Home", "Dataset Preview", "EDA Dashboard", "Model Comparison", "Predict Churn"]
PAGE_ICONS = {
    "Home": "🏠",
    "Dataset Preview": "📊",
    "EDA Dashboard": "📈",
    "Model Comparison": "🤖",
    "Predict Churn": "🎯",
}
RISK_PILL_CLASS = {"Low": "risk-low", "Moderate": "risk-moderate", "High": "risk-high"}
RISK_FILL = {
    "Low": "linear-gradient(90deg, #2563EB, #3B82F6)",
    "Moderate": "linear-gradient(90deg, #F59E0B, #F97316)",
    "High": "linear-gradient(90deg, #F97316, #DC2626)",
}

CSS = """
:root {
  --blue: #2563EB; --blue-dark: #1D4ED8; --navy: #0F172A; --slate: #475569;
  --muted: #64748B; --line: #E2E8F0; --soft: #F8FAFC; --orange: #F97316;
}
.stApp { background: #FFFFFF; color: var(--navy); }
.block-container { max-width: 1280px; padding-top: 1.6rem; padding-bottom: 3.5rem; padding-left: 2.2rem; padding-right: 2.2rem; }
header[data-testid="stHeader"] { background: rgba(255,255,255,0.9); }

/* ---------- Sidebar ---------- */
section[data-testid="stSidebar"] { background: linear-gradient(180deg, #F5F9FF 0%, #FFFFFF 55%); border-right: 1px solid var(--line); }
section[data-testid="stSidebar"] > div { padding-top: 1.3rem; }
.sidebar-brand { display: flex; align-items: center; gap: 0.7rem; padding: 0.1rem 0.2rem 1.1rem 0.2rem; }
.brand-icon { width: 42px; height: 42px; border-radius: 12px; background: linear-gradient(135deg, #2563EB, #1D4ED8); display: flex; align-items: center; justify-content: center; font-size: 1.2rem; box-shadow: 0 6px 14px rgba(37,99,235,.28); flex-shrink: 0; }
.brand-name { font-size: 1.28rem; font-weight: 800; color: var(--navy); letter-spacing: -0.02em; line-height: 1.1; }
.brand-tag { font-size: 0.72rem; color: var(--muted); margin-top: 2px; }
.nav-label { font-size: 0.66rem; font-weight: 700; letter-spacing: 0.14em; color: #94A3B8; margin: 0.2rem 0.3rem 0.45rem 0.3rem; }
section[data-testid="stSidebar"] div[role="radiogroup"] { gap: 0.18rem; }
section[data-testid="stSidebar"] div[role="radiogroup"] > label { display: flex; align-items: center; width: 100%; padding: 0.58rem 0.8rem; margin: 0; border-radius: 10px; border: 1px solid transparent; background: transparent; cursor: pointer; transition: background .15s ease, border-color .15s ease; }
section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover { background: #EFF6FF; border-color: #DBEAFE; }
section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) { background: linear-gradient(135deg, #2563EB, #1D4ED8); border-color: #1D4ED8; box-shadow: 0 6px 14px rgba(37,99,235,.22); }
section[data-testid="stSidebar"] div[role="radiogroup"] > label > div:first-of-type { display: none; }
section[data-testid="stSidebar"] div[role="radiogroup"] > label p { font-size: 0.93rem; font-weight: 500; color: #334155; margin: 0; }
section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) p { color: #FFFFFF; font-weight: 600; }
.sidebar-card { margin-top: 1.15rem; background: #FFFFFF; border: 1px solid var(--line); border-radius: 14px; padding: 0.95rem 1rem; box-shadow: 0 4px 14px rgba(15,23,42,.04); }
.sidebar-card-title { font-size: 0.66rem; font-weight: 700; letter-spacing: 0.12em; color: #94A3B8; text-transform: uppercase; margin-bottom: 0.5rem; }
.sidebar-row { display: flex; justify-content: space-between; gap: 0.6rem; font-size: 0.81rem; color: var(--slate); padding: 0.3rem 0; border-bottom: 1px dashed #EEF2F7; }
.sidebar-row:last-child { border-bottom: none; }
.sidebar-row strong { color: var(--navy); text-align: right; }
.sidebar-foot { margin-top: 0.85rem; font-size: 0.71rem; color: #94A3B8; text-align: center; line-height: 1.55; }

/* ---------- Headings & hero ---------- */
.page-eyebrow { font-size: 0.68rem; font-weight: 800; letter-spacing: 0.14em; color: var(--blue); margin-bottom: 0.35rem; }
.page-title { font-size: 2rem; font-weight: 800; color: var(--navy); letter-spacing: -0.025em; margin: 0 0 0.35rem 0; line-height: 1.18; }
.page-subtitle { font-size: 0.97rem; color: var(--slate); max-width: 800px; margin: 0 0 1.3rem 0; line-height: 1.62; }
.hero { background: radial-gradient(circle at 92% 8%, #DBEAFE 0%, transparent 42%), linear-gradient(135deg, #F5F9FF 0%, #FFFFFF 55%, #EFF6FF 100%); border: 1px solid #DBEAFE; border-radius: 22px; padding: 2.2rem 2.4rem 2.1rem 2.4rem; box-shadow: 0 14px 36px rgba(37,99,235,.08); margin-bottom: 1rem; }
.hero-badge { display: inline-block; font-size: 0.66rem; font-weight: 800; letter-spacing: 0.14em; color: #1D4ED8; background: #DBEAFE; border-radius: 999px; padding: 0.32rem 0.75rem; margin-bottom: 0.95rem; }
.hero h1 { font-size: 2.5rem; line-height: 1.12; font-weight: 800; color: var(--navy); letter-spacing: -0.03em; margin: 0 0 0.75rem 0; }
.hero p { font-size: 1.01rem; line-height: 1.65; color: var(--slate); max-width: 740px; margin: 0 0 1rem 0; }
.hero-tags { display: flex; flex-wrap: wrap; gap: 0.5rem; }
.hero-tag { font-size: 0.77rem; font-weight: 600; color: #1E40AF; background: rgba(255,255,255,.85); border: 1px solid #BFDBFE; border-radius: 999px; padding: 0.28rem 0.7rem; }
.section-heading { display: flex; align-items: center; gap: 0.55rem; font-size: 1.14rem; font-weight: 800; color: var(--navy); letter-spacing: -0.01em; margin: 1.5rem 0 0.7rem 0; }
.section-heading .bar { width: 4px; height: 20px; border-radius: 4px; background: var(--blue); display: inline-block; }

/* ---------- Cards & grids ---------- */
.kpi-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 0.9rem; margin: 0.2rem 0 1.3rem 0; }
.kpi-card { background: #FFFFFF; border: 1px solid var(--line); border-top: 3px solid var(--blue); border-radius: 16px; padding: 1rem 1.1rem 0.9rem 1.1rem; box-shadow: 0 6px 18px rgba(15,23,42,.04); }
.kpi-label { font-size: 0.66rem; font-weight: 700; letter-spacing: 0.1em; color: #64748B; text-transform: uppercase; margin-bottom: 0.38rem; }
.kpi-value { font-size: 1.62rem; font-weight: 800; color: var(--navy); letter-spacing: -0.02em; line-height: 1.18; }
.kpi-value.small { font-size: 1.2rem; line-height: 1.3; }
.kpi-sub { font-size: 0.77rem; color: #64748B; margin-top: 0.38rem; line-height: 1.45; }
.steps-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(215px, 1fr)); gap: 0.9rem; margin: 0.5rem 0 0.6rem 0; }
.step-card { background: #FFFFFF; border: 1px solid var(--line); border-radius: 16px; padding: 1.1rem 1.15rem; box-shadow: 0 4px 16px rgba(15,23,42,.035); }
.step-num { width: 32px; height: 32px; border-radius: 10px; background: #EFF6FF; color: #1D4ED8; font-weight: 800; font-size: 0.84rem; display: flex; align-items: center; justify-content: center; margin-bottom: 0.6rem; border: 1px solid #DBEAFE; }
.step-title { font-size: 0.97rem; font-weight: 700; color: var(--navy); margin-bottom: 0.3rem; }
.step-text { font-size: 0.84rem; color: var(--muted); line-height: 1.55; }
.note-card { background: var(--soft); border: 1px solid var(--line); border-left: 4px solid var(--blue); border-radius: 12px; padding: 0.9rem 1.1rem; color: var(--slate); font-size: 0.87rem; line-height: 1.65; margin: 0.4rem 0 0.9rem 0; }
.note-card strong { color: var(--navy); }
.note-card ul { margin: 0.35rem 0 0 0; padding-left: 1.15rem; }
.note-card li { margin-bottom: 0.25rem; }
.insight-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 0.85rem; margin: 0.3rem 0 1rem 0; }
.insight-card { background: linear-gradient(135deg, #EFF6FF 0%, #FFFFFF 100%); border: 1px solid #BFDBFE; border-radius: 14px; padding: 0.92rem 1.02rem; }
.insight-title { font-size: 0.86rem; font-weight: 800; color: #1E3A8A; margin-bottom: 0.26rem; }
.insight-text { font-size: 0.8rem; color: #475569; line-height: 1.55; }
.chart-caption { font-size: 0.81rem; color: #64748B; line-height: 1.55; margin-top: 0.15rem; }
.chart-caption strong { color: #334155; }
.pill-row { display: flex; flex-wrap: wrap; gap: 0.4rem; margin: 0.35rem 0 0.3rem 0; }
.pill { display: inline-block; font-size: 0.75rem; font-weight: 600; color: #334155; background: #F8FAFC; border: 1px solid var(--line); border-radius: 999px; padding: 0.28rem 0.65rem; }
.pill b { color: var(--navy); font-weight: 700; }

/* ---------- Tables ---------- */
.table-wrap { overflow-x: auto; border: 1px solid var(--line); border-radius: 14px; box-shadow: 0 4px 16px rgba(15,23,42,.035); margin: 0.4rem 0 0.9rem 0; background: #fff; }
table.data-table { width: 100%; border-collapse: collapse; font-size: 0.87rem; }
table.data-table th { background: #F1F5F9; color: #334155; font-size: 0.66rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.08em; text-align: right; padding: 0.68rem 0.9rem; white-space: nowrap; border-bottom: 1px solid var(--line); }
table.data-table th:first-child, table.data-table td:first-child { text-align: left; }
table.data-table td { padding: 0.66rem 0.9rem; border-bottom: 1px solid #F1F5F9; text-align: right; color: #334155; white-space: nowrap; }
table.data-table tr:last-child td { border-bottom: none; }
table.data-table tr.best-row td { background: #F5F9FF; font-weight: 600; color: #0F172A; }
table.data-table td.best { color: #1D4ED8; font-weight: 800; }
.badge-best { display: inline-block; margin-left: 0.45rem; font-size: 0.6rem; font-weight: 800; letter-spacing: 0.08em; text-transform: uppercase; color: #FFFFFF; background: linear-gradient(135deg, #2563EB, #1D4ED8); border-radius: 999px; padding: 0.17rem 0.48rem; vertical-align: middle; }
.best-banner { display: flex; gap: 1.1rem; align-items: flex-start; background: radial-gradient(circle at 96% 0%, #DBEAFE 0%, transparent 40%), linear-gradient(135deg, #EFF6FF 0%, #FFFFFF 100%); border: 1px solid #BFDBFE; border-radius: 18px; padding: 1.3rem 1.45rem; margin: 0.2rem 0 1.1rem 0; box-shadow: 0 8px 24px rgba(37,99,235,.07); }
.best-icon { width: 48px; height: 48px; flex-shrink: 0; border-radius: 14px; background: linear-gradient(135deg, #2563EB, #1D4ED8); display: flex; align-items: center; justify-content: center; font-size: 1.35rem; box-shadow: 0 8px 18px rgba(37,99,235,.28); }
.best-eyebrow { font-size: 0.64rem; font-weight: 800; letter-spacing: 0.12em; color: #1D4ED8; margin-bottom: 0.22rem; }
.best-title { font-size: 1.2rem; font-weight: 800; color: var(--navy); margin-bottom: 0.28rem; letter-spacing: -0.01em; }
.best-text { font-size: 0.86rem; color: #475569; line-height: 1.6; }

/* ---------- Streamlit widgets ---------- */
div[data-testid="stForm"] { border: 1px solid var(--line); border-radius: 18px; padding: 1.2rem 1.25rem 0.85rem 1.25rem; background: #FFFFFF; box-shadow: 0 8px 24px rgba(15,23,42,.045); }
.stButton > button, .stDownloadButton > button { border-radius: 10px; font-weight: 600; border-color: #CBD5E1; transition: all .15s ease; }
.stButton > button[kind="primary"], button[data-testid="stBaseButton-primary"], button[data-testid="stBaseButton-primaryFormSubmit"] { background: linear-gradient(135deg, #2563EB, #1D4ED8) !important; color: #FFFFFF !important; border-color: #1D4ED8 !important; box-shadow: 0 6px 16px rgba(37,99,235,.24); }
.stButton > button[kind="primary"]:hover, button[data-testid="stBaseButton-primary"]:hover, button[data-testid="stBaseButton-primaryFormSubmit"]:hover { filter: brightness(1.05); }
.stTabs [data-baseweb="tab-list"] { gap: 0.35rem; border-bottom: 1px solid var(--line); }
.stTabs [data-baseweb="tab"] { height: auto; padding: 0.55rem 0.95rem; border-radius: 10px 10px 0 0; font-weight: 600; color: #64748B; }
.stTabs [aria-selected="true"] { color: #1D4ED8; background: #EFF6FF; }
div[data-testid="stVerticalBlockBorderWrapper"] { border-radius: 16px; }

/* ---------- Prediction result ---------- */
.result-card { border-radius: 18px; padding: 1.3rem 1.45rem 1.25rem 1.45rem; margin-bottom: 0.85rem; border: 1px solid var(--line); box-shadow: 0 8px 24px rgba(15,23,42,.05); }
.result-churn { background: radial-gradient(circle at 95% 5%, #FFEDD5 0%, transparent 45%), linear-gradient(135deg, #FFF7ED 0%, #FFFFFF 78%); border-color: #FDBA74; }
.result-stay { background: radial-gradient(circle at 95% 5%, #DBEAFE 0%, transparent 45%), linear-gradient(135deg, #F0F7FF 0%, #FFFFFF 78%); border-color: #93C5FD; }
.result-top { display: flex; justify-content: space-between; align-items: center; gap: 0.6rem; flex-wrap: wrap; margin-bottom: 0.65rem; }
.result-badge { font-size: 0.68rem; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase; color: #64748B; }
.result-label { font-size: 2.25rem; font-weight: 800; letter-spacing: -0.03em; line-height: 1.1; margin-bottom: 0.25rem; }
.result-churn .result-label { color: #C2410C; }
.result-stay .result-label { color: #1D4ED8; }
.result-prob { font-size: 2.4rem; font-weight: 800; color: var(--navy); letter-spacing: -0.03em; line-height: 1.1; margin: 0.3rem 0 0.55rem 0; }
.result-prob span { font-size: 0.8rem; font-weight: 600; color: #64748B; letter-spacing: 0; margin-left: 0.45rem; }
.prob-track { height: 12px; background: #E2E8F0; border-radius: 999px; overflow: hidden; }
.prob-fill { height: 100%; border-radius: 999px; }
.result-scale { display: flex; justify-content: space-between; font-size: 0.69rem; color: #64748B; margin-top: 0.33rem; }
.result-text { font-size: 0.87rem; color: #475569; line-height: 1.62; margin: 0.7rem 0 0 0; }
.risk-pill { display: inline-block; font-size: 0.69rem; font-weight: 800; letter-spacing: 0.04em; border-radius: 999px; padding: 0.24rem 0.65rem; white-space: nowrap; }
.risk-low { background: #ECFDF5; color: #047857; border: 1px solid #A7F3D0; }
.risk-moderate { background: #FFFBEB; color: #B45309; border: 1px solid #FDE68A; }
.risk-high { background: #FEF2F2; color: #B91C1C; border: 1px solid #FECACA; }
.prob-split { display: grid; grid-template-columns: 1fr 1fr; gap: 0.75rem; margin-bottom: 0.9rem; }
.prob-tile { background: #FFFFFF; border: 1px solid var(--line); border-radius: 14px; padding: 0.78rem 0.92rem; box-shadow: 0 4px 14px rgba(15,23,42,.035); }
.prob-tile-label { font-size: 0.66rem; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase; color: #64748B; margin-bottom: 0.22rem; }
.prob-tile-value { font-size: 1.38rem; font-weight: 800; color: var(--navy); }
.placeholder-card { border: 1.5px dashed #BFDBFE; border-radius: 18px; padding: 2.3rem 1.5rem; text-align: center; background: linear-gradient(180deg, #F8FBFF 0%, #FFFFFF 100%); }
.placeholder-icon { font-size: 2.1rem; margin-bottom: 0.55rem; }
.placeholder-title { font-size: 1.06rem; font-weight: 800; color: var(--navy); margin-bottom: 0.32rem; }
.placeholder-text { font-size: 0.85rem; color: #64748B; line-height: 1.6; max-width: 420px; margin: 0 auto; }
.factor-list { display: flex; flex-direction: column; gap: 0.42rem; margin: 0.45rem 0 0.75rem 0; }
.factor-item { display: flex; gap: 0.55rem; align-items: flex-start; background: #FFFFFF; border: 1px solid var(--line); border-radius: 12px; padding: 0.58rem 0.72rem; font-size: 0.83rem; color: #475569; line-height: 1.5; }
.factor-item.up { border-left: 3px solid #F97316; }
.factor-item.down { border-left: 3px solid #2563EB; }
.factor-item.flat { border-left: 3px solid #94A3B8; }
.factor-item strong { color: var(--navy); }
.factor-arrow { font-weight: 800; flex-shrink: 0; }
.factor-item.up .factor-arrow { color: #C2410C; }
.factor-item.down .factor-arrow { color: #1D4ED8; }
.factor-item.flat .factor-arrow { color: #64748B; }
.footer-note { font-size: 0.75rem; color: #94A3B8; line-height: 1.6; margin-top: 0.8rem; }
.factor-note { font-size: 0.79rem; color: #64748B; line-height: 1.55; margin-top: 0.25rem; }

/* ---------- Responsive ---------- */
@media (max-width: 900px) {
  .block-container { padding-left: 1.1rem; padding-right: 1.1rem; padding-top: 1.1rem; }
  .hero { padding: 1.5rem 1.35rem; }
  .hero h1 { font-size: 1.75rem; }
  .page-title { font-size: 1.6rem; }
  .result-label { font-size: 1.85rem; }
  .result-prob { font-size: 2rem; }
  .best-banner { padding: 1.05rem; }
}
@media (max-width: 560px) {
  .kpi-grid { grid-template-columns: 1fr 1fr; gap: 0.6rem; }
  .kpi-value { font-size: 1.32rem; }
  .hero h1 { font-size: 1.5rem; }
  .prob-split { grid-template-columns: 1fr; }
  .best-icon { display: none; }
}
"""


# ---------------------------------------------------------------------------
# Small HTML helpers
# ---------------------------------------------------------------------------
def render_html(markup: str) -> None:
    """Render an HTML block safely (each line stripped to avoid Markdown code blocks)."""
    cleaned = "\n".join(line.strip() for line in textwrap.dedent(markup).strip().splitlines())
    st.markdown(cleaned, unsafe_allow_html=True)


def kpi_card(label: str, value: str, sub: str = "", accent: str = "#2563EB", small: bool = False) -> str:
    size_class = "kpi-value small" if small else "kpi-value"
    return (
        f'<div class="kpi-card" style="border-top-color:{accent};">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="{size_class}">{value}</div>'
        f'<div class="kpi-sub">{sub}</div>'
        "</div>"
    )


def kpi_grid(cards: list[str]) -> None:
    render_html('<div class="kpi-grid">' + "".join(cards) + "</div>")


def page_header(eyebrow: str, title: str, subtitle: str) -> None:
    render_html(
        f"""
        <div class="page-eyebrow">{eyebrow}</div>
        <div class="page-title">{title}</div>
        <div class="page-subtitle">{subtitle}</div>
        """
    )


def section_heading(title: str) -> None:
    render_html(f'<div class="section-heading"><span class="bar"></span>{title}</div>')


def chart_caption(html_text: str) -> None:
    render_html(f'<div class="chart-caption">{html_text}</div>')


def show_chart(figure) -> None:
    """Display a Matplotlib figure in Streamlit and free its memory."""
    st.pyplot(figure, width="stretch")
    plt.close(figure)


def metrics_table_html(metadata: dict) -> str:
    """Build the model comparison table with the best value in each column highlighted."""
    models = metadata["models"]
    columns = metadata["metrics_columns"]
    names = list(models.keys())
    best_by_metric = {
        metric: max(names, key=lambda name: models[name]["metrics"][metric])
        for metric in columns
    }

    header = "".join(f"<th>{escape(metric)}</th>" for metric in ["Model"] + columns)
    rows = []
    for name in names:
        cells = []
        for metric in columns:
            value = models[name]["metrics"][metric]
            css_class = ' class="best"' if best_by_metric[metric] == name else ""
            cells.append(f"<td{css_class}>{value:.3f}</td>")
        is_best = name == metadata["best_model"]
        badge = '<span class="badge-best">Best</span>' if is_best else ""
        row_class = ' class="best-row"' if is_best else ""
        rows.append(
            f"<tr{row_class}><td>{escape(name)}{badge}</td>{''.join(cells)}</tr>"
        )
    return (
        '<div class="table-wrap"><table class="data-table">'
        f"<thead><tr>{header}</tr></thead><tbody>{''.join(rows)}</tbody>"
        "</table></div>"
    )


def classification_table_html(report: dict) -> str:
    """Build a styled classification report from the saved metrics dictionary."""
    labels = [
        ("Stayed", "Stayed (class 0)"),
        ("Churned", "Churned (class 1)"),
        ("macro avg", "Macro average"),
        ("weighted avg", "Weighted average"),
    ]
    rows = []
    for key, display in labels:
        entry = report[key]
        row_class = ' class="best-row"' if key == "Churned" else ""
        rows.append(
            f"<tr{row_class}><td>{display}</td>"
            f"<td>{entry['precision']:.3f}</td>"
            f"<td>{entry['recall']:.3f}</td>"
            f"<td>{entry['f1-score']:.3f}</td>"
            f"<td>{int(round(entry['support'])):,}</td></tr>"
        )
    head = "".join(
        f"<th>{label}</th>" for label in ["Class", "Precision", "Recall", "F1-Score", "Support"]
    )
    return (
        '<div class="table-wrap"><table class="data-table">'
        f"<thead><tr>{head}</tr></thead><tbody>{''.join(rows)}</tbody>"
        "</table></div>"
    )


# ---------------------------------------------------------------------------
# Cached data loading and navigation
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def get_data():
    """Load and clean the dataset once per session (cached)."""
    raw_df = load_data(DATA_PATH)
    clean_df = clean_data(raw_df)
    quality = get_data_quality_report(raw_df, clean_df)
    return raw_df, clean_df, quality


@st.cache_resource(show_spinner=False)
def get_artifacts():
    """Load the best model and metadata once per session (cached)."""
    return load_artifacts(MODELS_DIR)


def navigate(page: str) -> None:
    """Callback that switches the sidebar page."""
    st.session_state["nav_page"] = page


BRAND_HTML = """
<div class="sidebar-brand">
  <div class="brand-icon">📉</div>
  <div>
    <div class="brand-name">ChurnLens</div>
    <div class="brand-tag">Customer Churn Prediction</div>
  </div>
</div>
"""


def render_sidebar(metadata: dict) -> str:
    """Render the branded sidebar and return the selected page name."""
    best = metadata["best_model"]
    best_metrics = metadata["models"][best]["metrics"]
    dataset = metadata["dataset"]
    with st.sidebar:
        render_html(BRAND_HTML)
        render_html('<div class="nav-label">NAVIGATION</div>')
        page = st.radio(
            "Navigation",
            options=PAGES,
            format_func=lambda item: f"{PAGE_ICONS[item]}  {item}",
            label_visibility="collapsed",
            key="nav_page",
        )
        render_html(
            f"""
            <div class="sidebar-card">
              <div class="sidebar-card-title">Project snapshot</div>
              <div class="sidebar-row"><span>Dataset</span><strong>{dataset["records"]:,} customers</strong></div>
              <div class="sidebar-row"><span>Input features</span><strong>{len(dataset["features"])} features</strong></div>
              <div class="sidebar-row"><span>Best model</span><strong>{escape(best)}</strong></div>
              <div class="sidebar-row"><span>Test F1-score</span><strong>{best_metrics["F1-Score"]:.3f}</strong></div>
              <div class="sidebar-row"><span>Test ROC-AUC</span><strong>{best_metrics["ROC-AUC"]:.3f}</strong></div>
            </div>
            <div class="sidebar-foot">Built with Python, scikit-learn &amp; Streamlit<br/>Educational machine-learning project</div>
            """
        )
    return page


def render_setup_screen(error: Exception) -> None:
    """Friendly setup screen shown when model artefacts have not been created yet."""
    with st.sidebar:
        render_html(BRAND_HTML)
    page_header(
        "SETUP REQUIRED",
        "Model artefacts not found",
        "Train the three models once to create the files used by this dashboard. "
        "It only takes a few seconds.",
    )
    st.error(str(error))
    render_html(
        """
        <div class="note-card">
          Run <code>python -m src.train</code> from the project root, or use the button below.
          This loads the dataset, trains Logistic Regression, Decision Tree and Random Forest,
          and saves them to the <code>models/</code> folder.
        </div>
        """
    )
    if st.button("Train models now", type="primary"):
        with st.spinner("Training Logistic Regression, Decision Tree and Random Forest..."):
            try:
                run_training(verbose=False)
            except Exception as exc:  # show a helpful message instead of crashing
                st.error(f"Training failed: {exc}")
            else:
                get_artifacts.clear()
                get_data.clear()
                st.success("Models trained and saved. Loading the dashboard...")
                st.rerun()


# ---------------------------------------------------------------------------
# Page: Home
# ---------------------------------------------------------------------------
def page_home(clean_df: pd.DataFrame, metadata: dict) -> None:
    dataset = metadata["dataset"]
    best = metadata["best_model"]
    best_metrics = metadata["models"][best]["metrics"]
    training = metadata["training"]
    churn_pct = dataset["churn_rate"] * 100

    render_html(
        f"""
        <div class="hero">
          <div class="hero-badge">MACHINE LEARNING PROJECT · CUSTOMER RETENTION</div>
          <h1>Predict churn early.<br/>Keep customers longer.</h1>
          <p>
            An end-to-end customer churn prediction system trained on {dataset["records"]:,} real telecom
            customers. It compares three machine-learning models, explains what drives each prediction,
            and turns customer details into a clear churn risk score.
          </p>
          <div class="hero-tags">
            <span class="hero-tag">80/20 stratified split</span>
            <span class="hero-tag">Leakage-free pipelines</span>
            <span class="hero-tag">Explainable predictions</span>
            <span class="hero-tag">Blue / white dashboard</span>
          </div>
        </div>
        """
    )

    button_left, button_right, _ = st.columns([1.3, 1.25, 2.6])
    with button_left:
        st.button(
            "🎯  Predict a customer  →",
            type="primary",
            on_click=navigate,
            args=("Predict Churn",),
            width="stretch",
        )
    with button_right:
        st.button(
            "🤖  Explore the models",
            on_click=navigate,
            args=("Model Comparison",),
            width="stretch",
        )

    section_heading("Project at a glance")
    kpi_grid(
        [
            kpi_card(
                "Total customers",
                f"{dataset['records']:,}",
                "Clean records · 10 original columns",
                "#2563EB",
            ),
            kpi_card(
                "Churn rate",
                f"{churn_pct:.1f}%",
                f"{dataset['churners']:,} churned · {dataset['stayers']:,} stayed",
                "#F97316",
            ),
            kpi_card(
                "Models compared",
                "3",
                "Logistic Regression · Decision Tree · Random Forest",
                "#0EA5E9",
            ),
            kpi_card(
                "Best model",
                escape(best),
                f"Test F1 {best_metrics['F1-Score']:.3f} · Recall {best_metrics['Recall']:.3f}",
                "#1D4ED8",
                small=True,
            ),
            kpi_card(
                "Test ROC-AUC",
                f"{best_metrics['ROC-AUC']:.3f}",
                "Best model on unseen test data",
                "#059669",
            ),
        ]
    )

    section_heading("How the system works")
    steps = [
        (
            "01",
            "Clean &amp; prepare",
            "Whitespace, text-typed charges, 11 blank Total Charges for new customers and duplicate rows are handled before modelling.",
        ),
        (
            "02",
            "Explore the data",
            "Charts show how tenure, contract type, payment method, monthly charges and churn reasons relate to customer churn.",
        ),
        (
            "03",
            "Train &amp; compare",
            "Logistic Regression, Decision Tree and Random Forest are trained inside leakage-free pipelines and compared on a held-out test set.",
        ),
        (
            "04",
            "Predict &amp; explain",
            "The best model scores a customer, reports the churn probability and highlights which details pushed the prediction up or down.",
        ),
    ]
    steps_html = "".join(
        f'<div class="step-card"><div class="step-num">{number}</div>'
        f'<div class="step-title">{title}</div><div class="step-text">{text}</div></div>'
        for number, title, text in steps
    )
    render_html(f'<div class="steps-grid">{steps_html}</div>')

    section_heading("Model leaderboard")
    render_html(metrics_table_html(metadata))
    render_html(
        f"""
        <div class="note-card">
          <strong>How the best model is chosen:</strong> {escape(metadata["selection_rule"])}
          Churned customers are the positive class, so Recall shows how many real churners the model catches
          and F1-Score balances Precision and Recall. {escape(best)} is saved as the final model used in the
          Predict Churn page.
        </div>
        """
    )

    left, right = st.columns([1.15, 1], gap="large")
    with left:
        render_html('<div class="section-heading"><span class="bar"></span>Why these features?</div>')
        feature_pills = "".join(
            f'<span class="pill">{escape(feature)}</span>' for feature in dataset["features"]
        )
        render_html(
            f"""
            <div class="note-card">
              <strong>Input features (6):</strong> three numeric features
              (Tenure Months, Monthly Charges, Total Charges) and three categorical features
              (Gender, Contract, Payment Method).
              <div class="pill-row">{feature_pills}</div>
              <strong>Excluded to protect the model:</strong>
              <ul>
                <li><strong>CustomerID</strong> – an identifier with no predictive meaning.</li>
                <li><strong>Churn Label</strong> – a text copy of the target (leakage).</li>
                <li><strong>Churn Reason</strong> – only recorded after a customer leaves (leakage).</li>
              </ul>
            </div>
            """
        )
    with right:
        render_html('<div class="section-heading"><span class="bar"></span>Training setup</div>')
        render_html(
            f"""
            <div class="note-card">
              <strong>Split:</strong> 80/20 stratified train-test split
              ({training["train_rows"]:,} train / {training["test_rows"]:,} test, random_state = {training["random_state"]}).<br/>
              <strong>Leakage prevention:</strong> imputation, scaling and one-hot encoding live inside each
              scikit-learn Pipeline and are fitted on the training split only.<br/>
              <strong>Evaluation:</strong> Accuracy, Precision, Recall, F1-Score, ROC-AUC, confusion matrix and
              classification report on the unseen test set.<br/>
              <strong>Saved artefacts:</strong> each trained pipeline, the best model and the fitted
              preprocessing pipeline are stored with Joblib in <code>models/</code>.
            </div>
            """
        )


# ---------------------------------------------------------------------------
# Page: Dataset Preview
# ---------------------------------------------------------------------------
def churn_profile_frame(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """Return customer count, churners and churn rate for each category."""
    grouped = df.groupby(column)["Churn Value"].agg(Customers="count", Churned="sum")
    grouped["Churn Rate (%)"] = (grouped["Churned"] / grouped["Customers"] * 100).round(2)
    grouped = grouped.sort_values("Churn Rate (%)", ascending=False).reset_index()
    return grouped.rename(columns={column: "Category"})


def page_dataset(raw_df: pd.DataFrame, clean_df: pd.DataFrame, quality: dict, metadata: dict) -> None:
    dataset = metadata["dataset"]
    total = quality["clean_rows"]
    blanks = quality.get("non_numeric_total_charges", 0)
    filled = quality.get("total_charges_filled", 0)
    duplicates = quality.get("duplicate_rows_raw", 0)
    reason_blanks = quality["missing_values_raw"].get("Churn Reason", 0)

    page_header(
        "DATA EXPLORATION",
        "Dataset Preview",
        "Inspect the real Telco Customer Churn data used by the project, check its quality "
        "and review how it was cleaned before modelling.",
    )

    kpi_grid(
        [
            kpi_card("Records", f"{total:,}", "After cleaning · 7,043 in the original sheet", "#2563EB"),
            kpi_card("Columns", f"{quality['clean_columns']}", "10 original columns in the dataset", "#0EA5E9"),
            kpi_card(
                "Model features",
                f"{len(dataset['features'])}",
                "3 numeric + 3 categorical inputs",
                "#1D4ED8",
            ),
            kpi_card("Duplicate rows", f"{duplicates}", "Exact duplicates are removed when found", "#059669"),
            kpi_card(
                "Blank charges fixed",
                f"{filled}",
                "Total Charges for 0-tenure customers set to 0.00",
                "#F97316",
            ),
            kpi_card(
                "Churn rate",
                f"{quality['churn_rate'] * 100:.1f}%",
                f"{quality['churners']:,} churned · {quality['stayers']:,} stayed",
                "#DC2626",
            ),
        ]
    )

    render_html(
        f"""
        <div class="note-card">
          <strong>Data quality &amp; cleaning decisions</strong>
          <ul>
            <li><strong>Total Charges was stored as text.</strong> {blanks} blank cells (all for customers with
            0 months of tenure) were converted to numbers. Because those {filled} customers have not been billed yet,
            their Total Charges were set to <strong>0.00</strong>.</li>
            <li><strong>Duplicates:</strong> {duplicates} exact duplicate rows were found. Duplicate CustomerIDs: 0.
            The cleaning function removes exact duplicates automatically.</li>
            <li><strong>Churn Reason is blank for {reason_blanks:,} customers</strong> because a reason is only recorded
            after someone churns. It is shown in EDA but <strong>excluded from the model</strong> to prevent leakage.</li>
            <li><strong>Missing values:</strong> any remaining gaps are imputed inside the scikit-learn pipeline
            (median for numbers, most frequent value for categories) using training data only.</li>
            <li><strong>Excluded columns:</strong> CustomerID (identifier), Churn Label (text copy of the target)
            and Churn Reason (known only after churn).</li>
          </ul>
        </div>
        """
    )

    tab_table, tab_stats, tab_target = st.tabs(
        ["📋  Data table", "📐  Summary statistics", "🎯  Target profile"]
    )

    with tab_table:
        filter_col, rows_col, download_col = st.columns([1.3, 1, 1.2])
        with filter_col:
            churn_filter = st.selectbox(
                "Filter by churn status",
                ["All customers", "Churned only", "Stayed only"],
                key="dataset_churn_filter",
            )
        with rows_col:
            rows_to_show = st.selectbox(
                "Rows to display", [10, 25, 50, 100], index=1, key="dataset_rows"
            )
        with download_col:
            st.write("")
            st.download_button(
                "⬇️  Download cleaned CSV",
                data=clean_df.to_csv(index=False).encode("utf-8-sig"),
                file_name="telco_churn_cleaned.csv",
                mime="text/csv",
                width="stretch",
            )

        view = clean_df.copy()
        if churn_filter == "Churned only":
            view = view[view["Churn Value"] == 1]
        elif churn_filter == "Stayed only":
            view = view[view["Churn Value"] == 0]

        shown = view.head(rows_to_show)
        st.caption(
            f"Showing the first {len(shown):,} of {len(view):,} matching records "
            f"({len(clean_df):,} total, cleaned data)."
        )
        st.dataframe(
            shown,
            width="stretch",
            hide_index=True,
            height=450,
            column_config={
                "Monthly Charges": st.column_config.NumberColumn("Monthly Charges", format="%.2f"),
                "Total Charges": st.column_config.NumberColumn("Total Charges", format="%.2f"),
                "Churn Value": st.column_config.NumberColumn("Churn Value", format="%d"),
            },
        )

    with tab_stats:
        st.markdown("**Numeric feature summary**")
        summary = (
            clean_df[["Tenure Months", "Monthly Charges", "Total Charges", "Churn Value"]]
            .describe()
            .T
            .rename(
                columns={
                    "count": "Count",
                    "mean": "Mean",
                    "std": "Std",
                    "min": "Min",
                    "25%": "25%",
                    "50%": "Median",
                    "75%": "75%",
                    "max": "Max",
                }
            )
        )
        st.dataframe(summary.round(2), width="stretch")

        st.markdown("**Categorical feature breakdown**")
        rows = []
        for column in CATEGORICAL_FEATURES:
            counts = clean_df[column].value_counts()
            for category, count in counts.items():
                rows.append(
                    {
                        "Feature": column,
                        "Category": category,
                        "Customers": int(count),
                        "Share": f"{count / len(clean_df) * 100:.1f}%",
                    }
                )
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    with tab_target:
        st.markdown("**Churn rate by category**")
        columns = st.columns(3)
        for container, column in zip(columns, CATEGORICAL_FEATURES):
            with container:
                st.markdown(f"**{column}**")
                st.dataframe(
                    churn_profile_frame(clean_df, column),
                    width="stretch",
                    hide_index=True,
                )

        st.markdown("**Most common churn reasons (churned customers only)**")
        reasons = (
            clean_df.loc[clean_df["Churn Value"] == 1, "Churn Reason"]
            .dropna()
            .astype(str)
            .str.strip()
        )
        reasons = reasons[reasons != ""]
        reasons_table = (
            reasons.value_counts()
            .head(10)
            .rename_axis("Churn Reason")
            .reset_index(name="Customers")
        )
        reasons_table["Share of churners"] = (
            reasons_table["Customers"] / len(clean_df[clean_df["Churn Value"] == 1]) * 100
        ).round(1).astype(str) + "%"
        st.dataframe(reasons_table, width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# Page: EDA Dashboard
# ---------------------------------------------------------------------------
def chart_card(figure, caption_html: str) -> None:
    with st.container(border=True):
        show_chart(figure)
        chart_caption(caption_html)


def page_eda(clean_df: pd.DataFrame) -> None:
    page_header(
        "EXPLORE THE DATA",
        "EDA Dashboard",
        "Visual answers to who churns, when they leave and why. Every chart is generated live "
        "from the cleaned dataset — no hard-coded numbers.",
    )

    churners = int(clean_df["Churn Value"].sum())
    churn_rate = clean_df["Churn Value"].mean()
    contract_rates = clean_df.groupby("Contract")["Churn Value"].mean()
    payment_rates = clean_df.groupby("Payment Method")["Churn Value"].mean()
    high_contract, low_contract = contract_rates.idxmax(), contract_rates.idxmin()
    high_payment, low_payment = payment_rates.idxmax(), payment_rates.idxmin()
    tenure_churn = clean_df.loc[clean_df["Churn Value"] == 1, "Tenure Months"].mean()
    tenure_stay = clean_df.loc[clean_df["Churn Value"] == 0, "Tenure Months"].mean()
    monthly_churn = clean_df.loc[clean_df["Churn Value"] == 1, "Monthly Charges"].mean()
    monthly_stay = clean_df.loc[clean_df["Churn Value"] == 0, "Monthly Charges"].mean()
    reasons = (
        clean_df.loc[clean_df["Churn Value"] == 1, "Churn Reason"].dropna().astype(str).str.strip()
    )
    reasons = reasons[reasons != ""]
    top_reason = reasons.value_counts().idxmax()
    top_reason_count = int(reasons.value_counts().max())

    insights = [
        (
            f"{churn_rate:.1%} of customers churned",
            f"{churners:,} of {len(clean_df):,} customers left. This class imbalance is why F1-score and recall matter more than accuracy alone.",
        ),
        (
            f"{high_contract} contracts churn most",
            f"{contract_rates[high_contract]:.1%} churn rate versus {contract_rates[low_contract]:.1%} for {low_contract} contracts.",
        ),
        (
            "Newer customers are more likely to leave",
            f"Churners have {tenure_churn:.1f} months of tenure on average, compared with {tenure_stay:.1f} months for customers who stayed.",
        ),
        (
            "Higher monthly bills, higher churn",
            f"Churners pay &#36;{monthly_churn:,.2f} per month on average versus &#36;{monthly_stay:,.2f} for customers who stay.",
        ),
        (
            f"{high_payment} payments churn most",
            f"{payment_rates[high_payment]:.1%} churn rate versus {payment_rates[low_payment]:.1%} for {low_payment}.",
        ),
    ]
    insights_html = "".join(
        f'<div class="insight-card"><div class="insight-title">{title}</div>'
        f'<div class="insight-text">{text}</div></div>'
        for title, text in insights
    )
    render_html(f'<div class="insight-grid">{insights_html}</div>')

    tab_overview, tab_contracts, tab_charges, tab_reasons = st.tabs(
        ["Overview", "Contracts & payments", "Charges & tenure", "Churn reasons"]
    )

    with tab_overview:
        left, right = st.columns(2, gap="medium")
        with left:
            chart_card(
                plot_churn_distribution(clean_df),
                "<strong>Class balance.</strong> About one in four customers churned. Accuracy alone can look "
                "good by simply predicting “stayed”, so the project also tracks Precision, Recall and F1-Score.",
            )
        with right:
            chart_card(
                plot_gender_churn(clean_df),
                "<strong>Gender.</strong> Churn rates are almost identical for women and men, so gender carries "
                "little signal on its own — a useful finding before modelling.",
            )

    with tab_contracts:
        left, right = st.columns(2, gap="medium")
        with left:
            chart_card(
                plot_contract_churn(clean_df),
                "<strong>Contract type is a strong signal.</strong> Month-to-month customers leave far more often "
                "than customers on one- or two-year contracts.",
            )
        with right:
            chart_card(
                plot_payment_method_churn(clean_df),
                "<strong>Payment method.</strong> Customers paying by electronic check churn much more often than "
                "customers on automatic bank transfer or credit card payments.",
            )

    with tab_charges:
        row1_left, row1_right = st.columns(2, gap="medium")
        with row1_left:
            chart_card(
                plot_tenure_by_churn(clean_df),
                "<strong>Tenure.</strong> Churners are concentrated among newer customers, while long-tenured "
                "customers rarely leave.",
            )
        with row1_right:
            chart_card(
                plot_monthly_charges_by_churn(clean_df),
                "<strong>Monthly charges.</strong> Churners tend to have higher monthly charges — the median "
                "monthly bill is visibly higher for the churned group.",
            )
        row2_left, row2_right = st.columns(2, gap="medium")
        with row2_left:
            chart_card(
                plot_total_charges_vs_tenure(clean_df),
                "<strong>Total charges vs tenure.</strong> Churned customers (orange) cluster at low tenure and "
                "lower cumulative charges, while long-tenured customers are mostly blue (stayed).",
            )
        with row2_right:
            chart_card(
                plot_correlation_heatmap(clean_df),
                "<strong>Correlations.</strong> Tenure and Total Charges are negatively correlated with churn "
                "(longer-tenured, higher-lifetime-value customers leave less often), while Monthly Charges "
                "has a weaker positive correlation with churn.",
            )

    with tab_reasons:
        left, right = st.columns([1.45, 1], gap="medium")
        with left:
            chart_card(
                plot_churn_reasons(clean_df),
                "<strong>Post-churn reasons.</strong> Recorded only for churned customers: "
                f"“{escape(str(top_reason))}” is the most common reason ({top_reason_count:,} customers).",
            )
        with right:
            render_html(
                f"""
                <div class="note-card">
                  <strong>Why is Churn Reason not a model feature?</strong><br/>
                  A reason is only recorded <em>after</em> a customer cancels, so it is unknown at prediction time.
                  Using it would leak the answer into the model and produce unrealistic results. It is kept here
                  purely to understand why customers leave.
                  <br/><br/>
                  <strong>Most frequent reason:</strong> {escape(str(top_reason))} ({top_reason_count:,} churned customers).
                </div>
                """
            )


# ---------------------------------------------------------------------------
# Page: Model Comparison
# ---------------------------------------------------------------------------
def page_models(metadata: dict) -> None:
    models = metadata["models"]
    best = metadata["best_model"]
    best_metrics = models[best]["metrics"]
    names = list(models.keys())
    training = metadata["training"]

    page_header(
        "MODEL EVALUATION",
        "Model Comparison",
        "Logistic Regression, Decision Tree and Random Forest were trained on the same 80/20 "
        "stratified split and scored on the unseen 20% test set.",
    )

    render_html(
        f"""
        <div class="best-banner">
          <div class="best-icon">🏆</div>
          <div>
            <div class="best-eyebrow">SELECTED MODEL</div>
            <div class="best-title">{escape(best)} is the best-performing model</div>
            <div class="best-text">
              Test F1-Score <strong>{best_metrics["F1-Score"]:.3f}</strong> ·
              Recall <strong>{best_metrics["Recall"]:.3f}</strong> ·
              Precision <strong>{best_metrics["Precision"]:.3f}</strong> ·
              Accuracy <strong>{best_metrics["Accuracy"]:.3f}</strong> ·
              ROC-AUC <strong>{best_metrics["ROC-AUC"]:.3f}</strong><br/>
              Selection rule: {escape(metadata["selection_rule"])}
            </div>
          </div>
        </div>
        """
    )

    section_heading("Test-set performance")
    render_html(metrics_table_html(metadata))
    render_html(
        """
        <div class="note-card">
          <strong>Positive class = churned customers.</strong> Precision = of the customers flagged as churners,
          how many really churned. Recall = of all real churners, how many were caught. F1-Score is their harmonic
          mean. ROC-AUC measures how well the model ranks churners above stayers across every possible threshold.
        </div>
        """
    )

    metrics_frame = pd.DataFrame(
        {name: models[name]["metrics"] for name in names}
    ).T[metadata["metrics_columns"]]
    metrics_frame.index.name = "Model"

    left, right = st.columns([1.55, 1], gap="large")
    with left:
        with st.container(border=True):
            show_chart(plot_model_comparison(metrics_frame))
    with right:
        with st.container(border=True):
            render_html(
                f"""
                <div class="note-card" style="margin-top:0;">
                  <strong>How to read the comparison</strong><br/>
                  Every model is scored on the same {training["test_rows"]:,} unseen customers. The best value in
                  each column is highlighted in the table above.<br/><br/>
                  <strong>Why F1 and recall lead the decision:</strong> missing a customer who is about to leave
                  (a false negative) is usually more costly than a wasted retention offer. F1-Score balances
                  catching churners with keeping false alarms low, and recall is the tie-breaker.<br/><br/>
                  <strong>Threshold:</strong> a customer is predicted to churn when the model's churn probability is
                  at least {DECISION_THRESHOLD:.2f}.
                </div>
                """
            )

    left, right = st.columns([1.35, 1], gap="large")
    with left:
        with st.container(border=True):
            show_chart(
                plot_roc_curves(
                    {name: models[name]["roc_curve"] for name in names},
                    auc_scores={name: models[name]["metrics"]["ROC-AUC"] for name in names},
                )
            )
            chart_caption(
                "<strong>ROC curves.</strong> A curve closer to the top-left corner is better. "
                "The dashed diagonal is a random guess (AUC = 0.50)."
            )
    with right:
        render_html(
            f"""
            <div class="note-card" style="margin-top:0;">
              <strong>Training setup</strong><br/>
              <strong>Split:</strong> 80/20 stratified ·
              {training["train_rows"]:,} train / {training["test_rows"]:,} test ·
              random_state = {training["random_state"]}<br/>
              <strong>Churn rate:</strong> {training["train_churn_rate"]:.1%} in train ·
              {training["test_churn_rate"]:.1%} in test<br/>
              <strong>Preprocessing (inside each pipeline):</strong> median imputation + standard scaling for
              numeric features; most-frequent imputation + one-hot encoding for categorical features.<br/>
              <strong>Leakage prevention:</strong> imputers, scaler and encoder are fitted on the training split
              only, then applied to the test set.<br/>
              <strong>Saved artefacts:</strong> best_model.joblib, preprocessing.joblib, one joblib file per model,
              model_metadata.json and model_comparison.csv.
            </div>
            """
        )

    section_heading("Inspect a model")
    selected_model = st.selectbox(
        "Choose a model to inspect its confusion matrix, classification report and feature importance",
        options=names,
        index=names.index(best),
        key="inspect_model",
    )
    selected = models[selected_model]
    selected_metrics = selected["metrics"]
    cm = selected["confusion_matrix"]
    tn, fp, fn, tp = int(cm[0][0]), int(cm[0][1]), int(cm[1][0]), int(cm[1][1])
    actual_churners = tp + fn

    left, right = st.columns([1, 1.2], gap="large")
    with left:
        with st.container(border=True):
            show_chart(plot_confusion_matrix(cm, selected_model))
    with right:
        render_html(
            f'<div class="section-heading" style="margin-top:0.2rem;"><span class="bar"></span>'
            f'Classification report — {escape(selected_model)}</div>'
        )
        render_html(classification_table_html(selected["classification_report"]))
        render_html(
            f"""
            <div class="note-card">
              <strong>Confusion matrix in words.</strong> Of {actual_churners:,} customers who actually churned,
              the model correctly caught <strong>{tp:,}</strong> and missed <strong>{fn:,}</strong>
              (recall {selected_metrics["Recall"]:.1%}). It also flagged <strong>{fp:,}</strong> staying customers
              as churners (false positives) and correctly kept <strong>{tn:,}</strong> stayers.
              Training accuracy was {selected["train_accuracy"]:.3f} versus test accuracy {selected_metrics["Accuracy"]:.3f}.
            </div>
            """
        )

    section_heading("What the model relies on")
    importance = selected["feature_importance"]
    nowrap = 'style="text-align:left; white-space:normal;"'
    top_features = list(importance.items())[:3]
    top_features_html = "".join(
        f"<li><strong>{escape(feature.replace('_', ' = ', 1))}</strong> — {weight * 100:.1f}% of total importance</li>"
        for feature, weight in top_features
    )
    method_note = (
        "absolute logistic-regression coefficients"
        if selected_model == "Logistic Regression"
        else "impurity-based feature importances"
    )
    left, right = st.columns([1.35, 1], gap="large")
    with left:
        with st.container(border=True):
            show_chart(plot_feature_importance(importance, selected_model))
    with right:
        render_html(
            f"""
            <div class="note-card" style="margin-top:0;">
              <strong>Built-in importance</strong> ({method_note}), normalised so all features add up to 100%.
              One-hot encoded categories are shown separately (for example Contract = Two year).<br/><br/>
              <strong>Top factors for {escape(selected_model)}:</strong>
              <ul>{top_features_html}</ul>
              Importance shows what the model uses overall; the <em>Predict Churn</em> page explains each
              individual prediction separately.
            </div>
            """
        )

    with st.expander("Training setup & model configurations"):
        config_rows = "".join(
            f"<tr><td>{escape(name)}</td><td {nowrap}><code>{escape(config)}</code></td></tr>"
            for name, config in training["models"].items()
        )
        render_html(
            '<div class="table-wrap"><table class="data-table">'
            '<thead><tr><th>Model</th><th style="text-align:left;">Configuration</th></tr></thead>'
            f"<tbody>{config_rows}</tbody></table></div>"
        )
        render_html(
            f"""
            <div class="note-card">
              <strong>Reproducibility:</strong> random_state = {training["random_state"]} for the split and every
              model; <code>python -m src.train</code> rebuilds all artefacts.<br/>
              <strong>Preprocessing:</strong> numeric features → median imputation → StandardScaler;
              categorical features → most-frequent imputation → OneHotEncoder(handle_unknown="ignore").<br/>
              <strong>Test metrics:</strong> Accuracy, Precision, Recall, F1-Score and ROC-AUC are computed on the
              test split only. The saved model is the version trained on the 80% training split, so the reported
              scores stay honest.
            </div>
            """
        )


# ---------------------------------------------------------------------------
# Page: Predict Churn (form helpers and result rendering)
# ---------------------------------------------------------------------------
def _pick_option(options: list[str], preferred: list[str], fallback_index: int = 0) -> str:
    for option in preferred:
        if option in options:
            return option
    return options[fallback_index] if options else ""


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _round_money(value: float, step: float = 0.05) -> float:
    """Round a money value to the same 0.05 step used by the number inputs."""
    return round(round(value / step) * step, 2)


def profile_values(kind: str, metadata: dict) -> dict:
    """Return widget values for a 'typical', 'loyal' or 'at_risk' customer profile.

    All values are guaranteed to lie inside the training-data ranges from the
    saved input schema, so the example buttons can never produce invalid input.
    """
    schema = metadata["input_schema"]
    numeric = schema["numeric"]
    categorical = schema["categorical"]
    reference = metadata["reference_profile"]

    gender_options = categorical["Gender"]
    contract_options = categorical["Contract"]
    payment_options = categorical["Payment Method"]

    tenure_low, tenure_high = float(numeric["Tenure Months"]["min"]), float(numeric["Tenure Months"]["max"])
    monthly_low, monthly_high = float(numeric["Monthly Charges"]["min"]), float(numeric["Monthly Charges"]["max"])
    total_low, total_high = float(numeric["Total Charges"]["min"]), float(numeric["Total Charges"]["max"])
    monthly_median = float(numeric["Monthly Charges"]["median"])

    gender = reference.get("Gender", gender_options[0])
    contract = reference.get("Contract", contract_options[0])
    payment = reference.get("Payment Method", payment_options[0])
    tenure = float(reference.get("Tenure Months", numeric["Tenure Months"]["median"]))
    monthly = float(reference.get("Monthly Charges", monthly_median))
    total = float(reference.get("Total Charges", numeric["Total Charges"]["median"]))

    if kind == "loyal":
        contract = _pick_option(contract_options, ["Two year", "One year"], fallback_index=-1)
        payment = _pick_option(
            payment_options, ["Credit card (automatic)", "Bank transfer (automatic)"], fallback_index=0
        )
        tenure = tenure_high
        monthly = _round_money(_clamp(monthly_median * 0.65, monthly_low, monthly_high))
        total = _round_money(_clamp(tenure * monthly, total_low, total_high))
    elif kind == "at_risk":
        contract = _pick_option(contract_options, ["Month-to-month"], fallback_index=0)
        payment = _pick_option(payment_options, ["Electronic check"], fallback_index=0)
        tenure = _clamp(2.0, tenure_low, tenure_high)
        monthly = _round_money(_clamp(monthly_median * 1.35, monthly_low, monthly_high))
        total = _round_money(_clamp(tenure * monthly, total_low, total_high))

    return {
        "in_gender": gender,
        "in_contract": contract,
        "in_payment": payment,
        "in_tenure": int(round(_clamp(tenure, tenure_low, tenure_high))),
        "in_monthly": _round_money(_clamp(monthly, monthly_low, monthly_high)),
        "in_total": _round_money(_clamp(total, total_low, total_high)),
    }


def initialize_form_state(metadata: dict) -> None:
    """Set the default form values once per session (typical customer)."""
    for key, value in profile_values("typical", metadata).items():
        if key not in st.session_state:
            st.session_state[key] = value


def apply_profile(kind: str, metadata: dict) -> None:
    """Button callback: fill the form with an example profile and clear old results."""
    for key, value in profile_values(kind, metadata).items():
        st.session_state[key] = value
    st.session_state["prediction_errors"] = []
    st.session_state.pop("prediction_result", None)


def html_feature_value(feature: str, value) -> str:
    """Format a feature value safely for use inside HTML text."""
    return escape(format_feature_value(feature, value)).replace("$", "&#36;")


def render_prediction_placeholder() -> None:
    render_html(
        """
        <div class="placeholder-card">
          <div class="placeholder-icon">🧭</div>
          <div class="placeholder-title">Your prediction will appear here</div>
          <div class="placeholder-text">
            Fill in the customer's details and press <strong>Predict Churn</strong>.
            You will get a clear churn or stay result, the churn probability and the
            factors that pushed the prediction up or down.
          </div>
        </div>
        """
    )


def render_prediction_result(payload: dict, metadata: dict) -> None:
    """Render the prediction card, probabilities, customer summary and factor explanation."""
    customer = payload["customer"]
    result = payload["result"]
    impacts = pd.DataFrame(payload["impacts"])

    probability = float(result["churn_probability"])
    churn_pct = probability * 100.0
    stay_pct = 100.0 - churn_pct
    will_churn = bool(result["will_churn"])
    risk = result["risk_level"]
    threshold_pct = float(result["decision_threshold"]) * 100.0

    card_class = "result-churn" if will_churn else "result-stay"
    label = "WILL CHURN" if will_churn else "WILL STAY"
    badge = "⚠️ Predicted outcome" if will_churn else "✅ Predicted outcome"
    pill_class = RISK_PILL_CLASS.get(risk, "risk-moderate")
    fill = RISK_FILL.get(risk, RISK_FILL["Moderate"])
    if will_churn:
        explanation = (
            f"The estimated churn probability of <strong>{churn_pct:.1f}%</strong> is at or above the "
            f"{threshold_pct:.0f}% decision threshold. Consider a proactive retention offer or a check-in."
        )
    else:
        explanation = (
            f"The estimated churn probability of <strong>{churn_pct:.1f}%</strong> is below the "
            f"{threshold_pct:.0f}% decision threshold. This customer is more likely to stay."
        )

    render_html(
        f"""
        <div class="result-card {card_class}">
          <div class="result-top">
            <span class="result-badge">{badge}</span>
            <span class="risk-pill {pill_class}">{escape(str(risk))} risk</span>
          </div>
          <div class="result-label">{label}</div>
          <div class="result-prob">{churn_pct:.1f}%<span>churn probability</span></div>
          <div class="prob-track"><div class="prob-fill" style="width:{churn_pct:.1f}%; background:{fill};"></div></div>
          <div class="result-scale"><span>0%</span><span>{threshold_pct:.0f}% threshold</span><span>100%</span></div>
          <p class="result-text">{explanation}</p>
        </div>
        """
    )

    render_html(
        f"""
        <div class="prob-split">
          <div class="prob-tile">
            <div class="prob-tile-label">Churn probability</div>
            <div class="prob-tile-value">{churn_pct:.1f}%</div>
          </div>
          <div class="prob-tile">
            <div class="prob-tile-label">Stay probability</div>
            <div class="prob-tile-value">{stay_pct:.1f}%</div>
          </div>
        </div>
        """
    )

    summary = [
        ("Gender", str(customer["Gender"])),
        ("Tenure", html_feature_value("Tenure Months", customer["Tenure Months"])),
        ("Contract", escape(str(customer["Contract"]))),
        ("Payment", escape(str(customer["Payment Method"]))),
        ("Monthly", html_feature_value("Monthly Charges", customer["Monthly Charges"])),
        ("Total", html_feature_value("Total Charges", customer["Total Charges"])),
    ]
    pills = "".join(f'<span class="pill">{name}: <b>{value}</b></span>' for name, value in summary)
    render_html(f'<div class="pill-row">{pills}</div>')

    render_html(
        '<div class="section-heading" style="margin-top:0.9rem;"><span class="bar"></span>'
        "Important prediction factors</div>"
    )

    top = impacts.reindex(impacts["impact"].abs().sort_values(ascending=False).index).head(4)
    factor_items = []
    for _, row in top.iterrows():
        impact = float(row["impact"])
        feature_text = f"{escape(str(row['feature']))} = {html_feature_value(row['feature'], row['value'])}"
        if impact > 0.05:
            css, arrow = "up", "▲"
            sentence = (
                f"<strong>{feature_text}</strong> raises churn risk by "
                f"<strong>+{impact:.1f} pp</strong> compared with a typical customer."
            )
        elif impact < -0.05:
            css, arrow = "down", "▼"
            sentence = (
                f"<strong>{feature_text}</strong> lowers churn risk by "
                f"<strong>{abs(impact):.1f} pp</strong> compared with a typical customer."
            )
        else:
            css, arrow = "flat", "•"
            sentence = f"<strong>{feature_text}</strong> has a neutral effect compared with a typical customer."
        factor_items.append(
            f'<div class="factor-item {css}"><span class="factor-arrow">{arrow}</span><span>{sentence}</span></div>'
        )
    render_html(f'<div class="factor-list">{"".join(factor_items)}</div>')

    with st.container(border=True):
        show_chart(plot_factor_impacts(impacts, "How each detail moves the churn probability"))

    typical_text = " · ".join(
        f"{feature}: {html_feature_value(feature, value)}"
        for feature, value in metadata["reference_profile"].items()
    )
    render_html(
        f"""
        <div class="factor-note">
          <strong>How to read this:</strong> each bar is the change in churn probability (in percentage
          points, pp) when that single detail is replaced by a typical customer's value (training median
          or most frequent category), with everything else held constant. Impacts are not additive
          because features interact.<br/>
          <strong>Typical customer:</strong> {typical_text}.
        </div>
        <div class="footer-note">
          Model: {escape(str(payload["model_name"]))} · Decision threshold: {threshold_pct:.0f}% ·
          Predictions are based on historical patterns and are for educational decision support only.
        </div>
        """
    )


# ---------------------------------------------------------------------------
# Page: Predict Churn
# ---------------------------------------------------------------------------
def page_predict(model, metadata: dict) -> None:
    schema = metadata["input_schema"]
    numeric = schema["numeric"]
    categorical = schema["categorical"]
    reference = metadata["reference_profile"]

    page_header(
        "MAKE A PREDICTION",
        "Predict Customer Churn",
        "Enter a customer's details manually or load an example profile, then press Predict Churn. "
        "You will get a clear churn or stay result, the churn probability and the factors behind it.",
    )

    initialize_form_state(metadata)

    example_loyal, example_risk, example_typical = st.columns(3)
    with example_loyal:
        st.button(
            "🙂  Load a loyal-customer example",
            on_click=apply_profile,
            args=("loyal", metadata),
            width="stretch",
            key="example_loyal",
        )
    with example_risk:
        st.button(
            "⚠️  Load an at-risk example",
            on_click=apply_profile,
            args=("at_risk", metadata),
            width="stretch",
            key="example_risk",
        )
    with example_typical:
        st.button(
            "↺  Reset to a typical customer",
            on_click=apply_profile,
            args=("typical", metadata),
            width="stretch",
            key="example_typical",
        )
    st.caption(
        "Optional shortcuts: the buttons only fill the form. You can still edit every field before predicting."
    )

    form_col, result_col = st.columns([1.05, 1], gap="large")

    with form_col:
        with st.form("churn_prediction_form"):
            render_html(
                '<div class="section-heading" style="margin-top:0;"><span class="bar"></span>'
                "Customer details</div>"
            )
            left_inputs, right_inputs = st.columns(2)

            with left_inputs:
                st.selectbox(
                    "Gender",
                    options=categorical["Gender"],
                    key="in_gender",
                    help="Customer's gender as recorded in the dataset.",
                )
                st.selectbox(
                    "Contract",
                    options=categorical["Contract"],
                    key="in_contract",
                    help="Type of the customer's current contract.",
                )
                st.selectbox(
                    "Payment Method",
                    options=categorical["Payment Method"],
                    key="in_payment",
                    help="How the customer pays the bill.",
                )

            with right_inputs:
                tenure_low = int(numeric["Tenure Months"]["min"])
                tenure_high = int(numeric["Tenure Months"]["max"])
                st.slider(
                    "Tenure Months",
                    min_value=tenure_low,
                    max_value=tenure_high,
                    step=1,
                    key="in_tenure",
                    help=f"Months the customer has been with the company ({tenure_low} to {tenure_high}).",
                )

                monthly_low = float(numeric["Monthly Charges"]["min"])
                monthly_high = float(numeric["Monthly Charges"]["max"])
                st.number_input(
                    "Monthly Charges ($)",
                    min_value=monthly_low,
                    max_value=monthly_high,
                    step=0.05,
                    format="%.2f",
                    key="in_monthly",
                    help=(
                        "Current monthly bill in US dollars "
                        f"(valid range: {monthly_low:,.2f} to {monthly_high:,.2f})."
                    ),
                )

                total_low = float(numeric["Total Charges"]["min"])
                total_high = float(numeric["Total Charges"]["max"])
                st.number_input(
                    "Total Charges ($)",
                    min_value=total_low,
                    max_value=total_high,
                    step=0.05,
                    format="%.2f",
                    key="in_total",
                    help=(
                        "Total billed to date in US dollars "
                        f"(valid range: {total_low:,.2f} to {total_high:,.2f})."
                    ),
                )

            submitted = st.form_submit_button("🔮  Predict Churn", type="primary", width="stretch")

    if submitted:
        customer = {
            "Gender": st.session_state.get("in_gender"),
            "Tenure Months": st.session_state.get("in_tenure"),
            "Contract": st.session_state.get("in_contract"),
            "Payment Method": st.session_state.get("in_payment"),
            "Monthly Charges": st.session_state.get("in_monthly"),
            "Total Charges": st.session_state.get("in_total"),
        }
        errors = validate_customer_input(customer, schema)
        if errors:
            st.session_state["prediction_errors"] = errors
            st.session_state.pop("prediction_result", None)
        else:
            try:
                with st.spinner("Scoring the customer..."):
                    result = predict_churn(model, customer)
                    impacts = explain_prediction(model, customer, reference)
            except Exception as exc:  # surface a useful message instead of crashing the app
                st.session_state["prediction_errors"] = [
                    f"The prediction could not be completed: {exc}"
                ]
                st.session_state.pop("prediction_result", None)
            else:
                st.session_state["prediction_errors"] = []
                st.session_state["prediction_result"] = {
                    "customer": customer,
                    "result": result,
                    "impacts": impacts.to_dict(orient="records"),
                    "model_name": metadata["best_model"],
                }

    with result_col:
        errors = st.session_state.get("prediction_errors") or []
        payload = st.session_state.get("prediction_result")
        if errors:
            st.error(
                "**Please fix these inputs before predicting:**\n\n"
                + "\n".join(f"- {error}" for error in errors)
            )
        if payload:
            render_prediction_result(payload, metadata)
        elif not errors:
            render_prediction_placeholder()


# ---------------------------------------------------------------------------
# Main application
# ---------------------------------------------------------------------------
def main() -> None:
    st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)

    try:
        model, metadata = get_artifacts()
    except FileNotFoundError as error:
        render_setup_screen(error)
        return

    try:
        raw_df, clean_df, quality = get_data()
    except (FileNotFoundError, ValueError) as error:
        with st.sidebar:
            render_html(BRAND_HTML)
        page_header(
            "DATA ERROR",
            "Dataset could not be loaded",
            "The dashboard needs the cleaned 10-column Telco churn dataset before predictions can be made.",
        )
        st.error(str(error))
        st.code("python -m src.prepare_data", language="bash")
        return

    page = render_sidebar(metadata)
    if page == "Home":
        page_home(clean_df, metadata)
    elif page == "Dataset Preview":
        page_dataset(raw_df, clean_df, quality, metadata)
    elif page == "EDA Dashboard":
        page_eda(clean_df)
    elif page == "Model Comparison":
        page_models(metadata)
    else:
        page_predict(model, metadata)


if __name__ == "__main__":
    main()





