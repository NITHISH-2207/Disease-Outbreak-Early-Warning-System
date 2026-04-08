# =============================================================================
# AI-Based Disease Outbreak Early Warning System
# Author: Built with Python + Streamlit
# Description: Analyzes global disease outbreak data to detect trends,
#              identify high-risk regions, and provide early warnings.
# =============================================================================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
from datetime import datetime, timedelta
import io

# ─────────────────────────────────────────────
# PAGE CONFIGURATION
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Disease Outbreak Early Warning System",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────
# CUSTOM CSS STYLING
# ─────────────────────────────────────────────
st.markdown("""
<style>
    /* ---- Base ---- */
    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;600;700&family=IBM+Plex+Mono:wght@400;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'Space Grotesk', sans-serif;
    }

    /* ---- Background ---- */
    .stApp {
        background: linear-gradient(135deg, #0a0f1e 0%, #0d1b2a 50%, #0a1628 100%);
        color: #e2e8f0;
    }

    /* ---- Sidebar ---- */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0d1b2a 0%, #112240 100%);
        border-right: 1px solid #1e3a5f;
    }
    [data-testid="stSidebar"] * {
        color: #a8c7e8 !important;
    }

    /* ---- Header ---- */
    .main-header {
        background: linear-gradient(135deg, #0d2137 0%, #1a3a5c 50%, #0d2137 100%);
        border: 1px solid #1e4976;
        border-radius: 16px;
        padding: 28px 36px;
        margin-bottom: 28px;
        position: relative;
        overflow: hidden;
    }
    .main-header::before {
        content: '';
        position: absolute;
        top: -50%;
        left: -10%;
        width: 120%;
        height: 200%;
        background: radial-gradient(ellipse at 30% 50%, rgba(56, 189, 248, 0.07) 0%, transparent 60%);
        pointer-events: none;
    }
    .main-header h1 {
        color: #38bdf8;
        font-size: 2rem;
        font-weight: 700;
        margin: 0;
        letter-spacing: -0.5px;
    }
    .main-header p {
        color: #7fb3d3;
        margin: 6px 0 0 0;
        font-size: 0.95rem;
    }
    .header-badge {
        display: inline-block;
        background: rgba(239, 68, 68, 0.15);
        border: 1px solid rgba(239, 68, 68, 0.4);
        color: #f87171;
        padding: 3px 12px;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 600;
        letter-spacing: 1px;
        text-transform: uppercase;
        margin-bottom: 10px;
    }

    /* ---- Metric Cards ---- */
    .metric-card {
        background: linear-gradient(135deg, #0f2235 0%, #1a3454 100%);
        border: 1px solid #1e4976;
        border-radius: 12px;
        padding: 20px 22px;
        position: relative;
        overflow: hidden;
        transition: transform 0.2s ease;
    }
    .metric-card:hover { transform: translateY(-2px); }
    .metric-card::after {
        content: '';
        position: absolute;
        top: 0; left: 0; right: 0;
        height: 3px;
        border-radius: 12px 12px 0 0;
    }
    .metric-card.blue::after  { background: linear-gradient(90deg, #38bdf8, #0ea5e9); }
    .metric-card.red::after   { background: linear-gradient(90deg, #ef4444, #dc2626); }
    .metric-card.green::after { background: linear-gradient(90deg, #22c55e, #16a34a); }
    .metric-card.orange::after{ background: linear-gradient(90deg, #f97316, #ea580c); }

    .metric-label {
        color: #7fb3d3;
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.8px;
        margin-bottom: 8px;
    }
    .metric-value {
        color: #e2e8f0;
        font-size: 1.75rem;
        font-weight: 700;
        line-height: 1;
    }
    .metric-delta {
        font-size: 0.78rem;
        margin-top: 6px;
        font-weight: 600;
    }
    .delta-up   { color: #ef4444; }
    .delta-down { color: #22c55e; }

    /* ---- Section Titles ---- */
    .section-title {
        color: #38bdf8;
        font-size: 1.05rem;
        font-weight: 700;
        letter-spacing: 0.5px;
        text-transform: uppercase;
        border-left: 3px solid #38bdf8;
        padding-left: 12px;
        margin: 28px 0 18px 0;
    }

    /* ---- Alert Boxes ---- */
    .alert-critical {
        background: rgba(239, 68, 68, 0.1);
        border: 1px solid rgba(239, 68, 68, 0.4);
        border-left: 4px solid #ef4444;
        border-radius: 8px;
        padding: 14px 18px;
        margin: 8px 0;
        color: #fca5a5;
    }
    .alert-warning {
        background: rgba(251, 191, 36, 0.08);
        border: 1px solid rgba(251, 191, 36, 0.35);
        border-left: 4px solid #fbbf24;
        border-radius: 8px;
        padding: 14px 18px;
        margin: 8px 0;
        color: #fde68a;
    }
    .alert-safe {
        background: rgba(34, 197, 94, 0.08);
        border: 1px solid rgba(34, 197, 94, 0.3);
        border-left: 4px solid #22c55e;
        border-radius: 8px;
        padding: 14px 18px;
        margin: 8px 0;
        color: #86efac;
    }

    /* ---- Chart Container ---- */
    .chart-container {
        background: linear-gradient(135deg, #0f2235 0%, #0d1b2a 100%);
        border: 1px solid #1e4976;
        border-radius: 12px;
        padding: 20px;
        margin-bottom: 20px;
    }

    /* ---- Insight Box ---- */
    .insight-box {
        background: rgba(56, 189, 248, 0.05);
        border: 1px solid rgba(56, 189, 248, 0.2);
        border-radius: 10px;
        padding: 16px 20px;
        margin: 10px 0;
    }
    .insight-box strong { color: #38bdf8; }

    /* ---- Divider ---- */
    hr { border-color: #1e3a5f !important; }

    /* ---- Streamlit overrides ---- */
    .stSelectbox > div > div,
    .stMultiSelect > div > div {
        background-color: #0d2137 !important;
        border-color: #1e4976 !important;
        color: #e2e8f0 !important;
    }
    .stDateInput > div > div > input {
        background-color: #0d2137 !important;
        border-color: #1e4976 !important;
        color: #e2e8f0 !important;
    }
    .stDownloadButton > button {
        background: linear-gradient(135deg, #0369a1 0%, #0284c7 100%) !important;
        color: white !important;
        border: none !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
    }
    .stDownloadButton > button:hover {
        background: linear-gradient(135deg, #0284c7 0%, #0ea5e9 100%) !important;
    }

    /* ---- File Upload Styling ---- */
    .stFileUploader {
        background: linear-gradient(135deg, #0f2235 0%, #1a3454 100%) !important;
        border: 2px dashed #1e4976 !important;
        border-radius: 12px !important;
        padding: 20px !important;
    }
    
    .stFileUploader > div {
        background: transparent !important;
    }

    /* ---- Multiselect & Filter Improvements ---- */
    [data-baseweb="select"] {
        background-color: #0d2137 !important;
    }
    
    [data-baseweb="select"] [role="combobox"] {
        background-color: #0d2137 !important;
        border-color: #1e4976 !important;
        color: #e2e8f0 !important;
    }

    [data-baseweb="tag"] {
        background-color: #ef4444 !important;
        color: white !important;
    }

    /* ---- Column Layout ---- */
    [data-testid="column"] {
        padding: 0 8px;
    }
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# DATA FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════════

@st.cache_data
def load_data(filepath: str = "dataset.csv") -> pd.DataFrame:
    """Load and return the raw CSV dataset."""
    df = pd.read_csv(filepath)
    return df


def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean and preprocess the raw DataFrame.
    - Parse dates
    - Fill/drop missing values
    - Derive helper columns
    """
    df = df.copy()

    # 1. Parse date column
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

    # 2. Drop rows where Date parsing failed
    df.dropna(subset=["Date"], inplace=True)

    # 3. Fill numeric NaNs with 0 (conservative assumption)
    for col in ["Cases", "Deaths", "Recovered"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)

    # 4. Fill string NaNs with 'Unknown'
    df["Country"] = df["Country"].fillna("Unknown")
    df["Disease"] = df["Disease"].fillna("Unknown")

    # 5. Derived columns
    df["Active"] = df["Cases"] - df["Deaths"] - df["Recovered"]
    df["Active"] = df["Active"].clip(lower=0)
    df["CFR (%)"] = np.where(df["Cases"] > 0,
                             (df["Deaths"] / df["Cases"] * 100).round(2), 0)
    df["Recovery Rate (%)"] = np.where(df["Cases"] > 0,
                                       (df["Recovered"] / df["Cases"] * 100).round(2), 0)
    df["Month"] = df["Date"].dt.to_period("M").astype(str)
    df["YearWeek"] = df["Date"].dt.strftime("%Y-W%U")

    return df.sort_values("Date").reset_index(drop=True)


def filter_data(df: pd.DataFrame,
                countries: list,
                diseases: list,
                start_date, end_date) -> pd.DataFrame:
    """Apply sidebar filters and return the filtered DataFrame."""
    mask = (
        df["Date"].between(pd.Timestamp(start_date), pd.Timestamp(end_date))
    )
    if countries:
        mask &= df["Country"].isin(countries)
    if diseases:
        mask &= df["Disease"].isin(diseases)
    return df[mask].copy()


# ══════════════════════════════════════════════════════════════════════════════
# VISUALIZATION FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════════

DARK_BG   = "#0a0f1e"
CARD_BG   = "#0f2235"
ACCENT    = "#38bdf8"
RED       = "#ef4444"
GREEN     = "#22c55e"
ORANGE    = "#f97316"
PURPLE    = "#a78bfa"
YELLOW    = "#fbbf24"
TEXT      = "#e2e8f0"
MUTED     = "#7fb3d3"
GRID      = "#1e3a5f"

PALETTE = [ACCENT, RED, GREEN, ORANGE, PURPLE, YELLOW,
           "#34d399", "#f472b6", "#60a5fa", "#fb923c"]


def _apply_dark_style(fig, ax_list=None):
    """Apply the unified dark theme to any matplotlib figure."""
    fig.patch.set_facecolor(CARD_BG)
    if ax_list is None:
        ax_list = fig.get_axes()
    for ax in ax_list:
        ax.set_facecolor(CARD_BG)
        ax.tick_params(colors=MUTED, labelsize=9)
        ax.xaxis.label.set_color(MUTED)
        ax.yaxis.label.set_color(MUTED)
        if ax.get_title():
            ax.set_title(ax.get_title(), color=TEXT, fontsize=12, fontweight="bold", pad=12)
        for spine in ax.spines.values():
            spine.set_edgecolor(GRID)
        ax.grid(color=GRID, linewidth=0.5, linestyle="--", alpha=0.7)
    return fig


def plot_cases_over_time(df: pd.DataFrame) -> plt.Figure:
    """Line chart: total cases over time, coloured by disease."""
    grouped = (df.groupby(["Date", "Disease"])["Cases"]
                 .sum().reset_index())

    fig, ax = plt.subplots(figsize=(11, 4.5))
    for i, disease in enumerate(grouped["Disease"].unique()):
        sub = grouped[grouped["Disease"] == disease]
        ax.plot(sub["Date"], sub["Cases"],
                label=disease, color=PALETTE[i % len(PALETTE)],
                linewidth=2.2, marker="o", markersize=3.5, alpha=0.9)
        # Shaded fill under the line
        ax.fill_between(sub["Date"], sub["Cases"],
                        alpha=0.07, color=PALETTE[i % len(PALETTE)])

    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b '%y"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    plt.xticks(rotation=30, ha="right")
    ax.set_title("Cases Over Time by Disease")
    ax.set_xlabel("Date")
    ax.set_ylabel("Reported Cases")
    ax.legend(fontsize=8, framealpha=0.2, facecolor=CARD_BG,
              edgecolor=GRID, labelcolor=TEXT)
    _apply_dark_style(fig)
    plt.tight_layout()
    return fig


def plot_cases_by_region(df: pd.DataFrame) -> plt.Figure:
    """Horizontal bar chart: total cases by country."""
    by_country = (df.groupby("Country")["Cases"]
                    .sum().sort_values(ascending=True))

    fig, ax = plt.subplots(figsize=(10, max(4, len(by_country) * 0.6)))
    colors = [RED if v == by_country.max() else ACCENT for v in by_country.values]
    bars = ax.barh(by_country.index, by_country.values,
                   color=colors, edgecolor="none", height=0.6)

    # Value labels
    for bar in bars:
        w = bar.get_width()
        ax.text(w * 1.01, bar.get_y() + bar.get_height() / 2,
                f"{int(w):,}", va="center", color=TEXT, fontsize=8)

    ax.set_title("Total Cases by Country/Region")
    ax.set_xlabel("Total Reported Cases")
    ax.set_ylabel("")
    _apply_dark_style(fig)
    plt.tight_layout()
    return fig


def plot_heatmap(df: pd.DataFrame) -> plt.Figure:
    """Heatmap: monthly cases per country (risk intensity matrix)."""
    pivot = df.groupby(["Country", "Month"])["Cases"].sum().unstack(fill_value=0)

    # Keep columns sorted chronologically
    pivot = pivot[sorted(pivot.columns)]

    fig, ax = plt.subplots(figsize=(max(10, len(pivot.columns) * 0.9),
                                    max(5, len(pivot.index) * 0.65)))
    sns.heatmap(
        pivot,
        ax=ax,
        cmap="YlOrRd",
        linewidths=0.4,
        linecolor="#0a0f1e",
        annot=(len(pivot.columns) <= 14 and len(pivot.index) <= 15),
        fmt=".0f",
        annot_kws={"size": 7, "color": "#111"},
        cbar_kws={"shrink": 0.6},
    )
    ax.set_title("Risk Intensity Heatmap  (Monthly Cases per Region)")
    ax.set_xlabel("Month")
    ax.set_ylabel("Country / Region")
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.yticks(rotation=0, fontsize=9)
    _apply_dark_style(fig, ax_list=[ax])
    ax.collections[0].colorbar.ax.yaxis.set_tick_params(color=MUTED)
    plt.setp(ax.collections[0].colorbar.ax.yaxis.get_ticklabels(), color=MUTED)
    plt.tight_layout()
    return fig


def plot_cfr_comparison(df: pd.DataFrame) -> plt.Figure:
    """Grouped bar: avg Case-Fatality Rate by disease and country."""
    cfr = (df.groupby(["Country", "Disease"])["CFR (%)"]
             .mean().unstack(fill_value=0))

    fig, ax = plt.subplots(figsize=(11, 4.5))
    x = np.arange(len(cfr.index))
    width = 0.8 / max(len(cfr.columns), 1)

    for i, disease in enumerate(cfr.columns):
        offset = (i - len(cfr.columns) / 2 + 0.5) * width
        ax.bar(x + offset, cfr[disease], width=width * 0.9,
               label=disease, color=PALETTE[i % len(PALETTE)],
               edgecolor="none", alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels(cfr.index, rotation=35, ha="right", fontsize=9)
    ax.set_title("Avg Case-Fatality Rate (%) by Country & Disease")
    ax.set_ylabel("CFR (%)")
    ax.legend(fontsize=8, framealpha=0.2, facecolor=CARD_BG,
              edgecolor=GRID, labelcolor=TEXT)
    _apply_dark_style(fig)
    plt.tight_layout()
    return fig


def plot_trend_prediction(df: pd.DataFrame, country: str, disease: str) -> plt.Figure:
    """
    Simple linear-regression trend line for a single country + disease.
    Uses numpy polyfit as a lightweight 'prediction'.
    """
    sub = (df[(df["Country"] == country) & (df["Disease"] == disease)]
             .groupby("Date")["Cases"].sum().reset_index())

    if len(sub) < 3:
        return None

    fig, ax = plt.subplots(figsize=(10, 4))

    # Actual line
    ax.plot(sub["Date"], sub["Cases"], color=ACCENT,
            linewidth=2, marker="o", markersize=4, label="Actual Cases")

    # Trend / prediction
    x_num = mdates.date2num(sub["Date"])
    coef   = np.polyfit(x_num, sub["Cases"], 1)
    trend  = np.poly1d(coef)

    # Extend 4 weeks forward
    future_dates = [sub["Date"].max() + timedelta(weeks=w) for w in range(1, 5)]
    all_dates    = list(sub["Date"]) + future_dates
    all_x        = mdates.date2num(all_dates)
    all_y        = trend(all_x)

    # Plot predicted values for future dates only
    ax.plot(future_dates, all_y[len(sub):],
            color=RED, linewidth=2, linestyle="--",
            marker="s", markersize=5, label="Predicted (next 4 wks)")
    # Plot trend line through historical data
    ax.plot(sub["Date"], all_y[:len(sub)],
            color=ORANGE, linewidth=1.5, linestyle=":",
            alpha=0.6, label="Trend line")

    # Shade prediction zone
    ax.axvspan(sub["Date"].max(), future_dates[-1],
               alpha=0.07, color=RED, label="_nolegend_")
    ax.axvline(sub["Date"].max(), color=YELLOW,
               linewidth=1.2, linestyle="--", alpha=0.6)
    ax.text(sub["Date"].max(), ax.get_ylim()[1] * 0.95,
            "  forecast →", color=YELLOW, fontsize=8)

    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b '%y"))
    plt.xticks(rotation=30, ha="right")
    ax.set_title(f"Trend & Prediction — {country} / {disease}")
    ax.set_ylabel("Cases")
    ax.legend(fontsize=8, framealpha=0.2, facecolor=CARD_BG,
              edgecolor=GRID, labelcolor=TEXT)
    _apply_dark_style(fig)
    plt.tight_layout()
    return fig


# ══════════════════════════════════════════════════════════════════════════════
# INSIGHT GENERATORS
# ══════════════════════════════════════════════════════════════════════════════

def get_high_risk_region(df: pd.DataFrame) -> str:
    if df.empty:
        return "N/A"
    return df.groupby("Country")["Cases"].sum().idxmax()


def get_fastest_growing(df: pd.DataFrame) -> str:
    """Country with highest week-over-week case growth."""
    if df.empty or df["Date"].nunique() < 2:
        return "N/A"
    df2 = df.sort_values("Date")
    half = df2["Date"].median()
    early = df2[df2["Date"] <= half].groupby("Country")["Cases"].sum()
    late  = df2[df2["Date"] >  half].groupby("Country")["Cases"].sum()
    growth = (late - early).dropna()
    if growth.empty:
        return "N/A"
    return growth.idxmax()


def compute_risk_level(df: pd.DataFrame, country: str) -> str:
    """Simple risk classification based on CFR and case volume."""
    sub = df[df["Country"] == country]
    if sub.empty:
        return "Unknown"
    cfr         = sub["CFR (%)"].mean()
    total_cases = sub["Cases"].sum()
    all_cases   = df["Cases"].sum()
    case_share  = total_cases / all_cases * 100 if all_cases else 0

    if cfr >= 15 or case_share >= 20:
        return "🔴 CRITICAL"
    elif cfr >= 5 or case_share >= 10:
        return "🟠 HIGH"
    elif cfr >= 2 or case_share >= 5:
        return "🟡 MODERATE"
    else:
        return "🟢 LOW"


# ══════════════════════════════════════════════════════════════════════════════
# MAIN STREAMLIT APP
# ══════════════════════════════════════════════════════════════════════════════

def main():
    # ── HEADER ─────────────────────────────────────────────────────────────
    st.markdown("""
    <div class="main-header">
        <div class="header-badge">⚡ Live Monitoring</div>
        <h1> Disease Outbreak Early Warning System</h1>
        <p>Real-time analysis of global disease trends · High-risk region detection · Predictive alerting</p>
    </div>
    """, unsafe_allow_html=True)

    # Initialize session state
    if "data_loaded" not in st.session_state:
        st.session_state.data_loaded = False
    
    # ── FILE UPLOAD SECTION (ALWAYS VISIBLE) ──────────────────────────────
    st.markdown('<div class="section-title">📤 Upload Your Dataset</div>', 
                unsafe_allow_html=True)
    
    col_upload, col_info = st.columns([3, 1])
    with col_upload:
        uploaded_file = st.file_uploader(
            "Choose a CSV file with disease outbreak data",
            type="csv",
            help="Expected columns: Date, Country, Disease, Cases, Deaths, Recovered"
        )
    
    with col_info:
        st.info("ℹ️ Upload to start analysis")
    
    # ── HANDLE FILE UPLOAD ──────────────────────────────────────────────────
    if uploaded_file is not None:
        try:
            raw_df = pd.read_csv(uploaded_file)
            df = preprocess_data(raw_df)
            st.session_state.data_loaded = True
            st.session_state.df = df
            st.success("✅ File uploaded successfully! Now exploring your data...")
        except Exception as e:
            st.error(f"❌ Error loading file: {str(e)}")
            st.session_state.data_loaded = False
            return
    
    # ── IF NO DATA, STOP HERE ──────────────────────────────────────────────
    if not st.session_state.data_loaded:
        st.markdown("""
        <br>
        <div class="insight-box" style="text-align: center;">
            👆 <strong>Please upload a CSV file to start</strong><br>
            Expected columns: Date, Country, Disease, Cases, Deaths, Recovered
        </div>
        """, unsafe_allow_html=True)
        return
    
    # ── DATA LOADED - SHOW DASHBOARD ────────────────────────────────────────
    df = st.session_state.df
    all_countries = sorted(df["Country"].unique().tolist())
    all_diseases  = sorted(df["Disease"].unique().tolist())
    min_date      = df["Date"].min().date()
    max_date      = df["Date"].max().date()

    st.markdown("<hr>", unsafe_allow_html=True)

    # ── FILTER SECTION (IN EXPANDER FOR CLEANER UI) ────────────────────────
    with st.expander("🎛️ Filter Data", expanded=True):
        filter_col1, filter_col2, filter_col3 = st.columns(3)
        
        with filter_col1:
            selected_countries = st.multiselect(
                "🌍 Country / Region",
                options=all_countries,
                default=all_countries[:min(6, len(all_countries))],
                key="countries_filter"
            )
        
        with filter_col2:
            selected_diseases = st.multiselect(
                "🧬 Disease",
                options=all_diseases,
                default=all_diseases,
                key="diseases_filter"
            )
        
        with filter_col3:
            date_range = st.date_input(
                "📅 Date Range",
                value=(min_date, max_date),
                min_value=min_date,
                max_value=max_date,
                key="date_filter"
            )
            start_date = date_range[0] if len(date_range) > 0 else min_date
            end_date   = date_range[1] if len(date_range) > 1 else max_date

    st.markdown("")

    # ── PREDICTION SETTINGS (IN EXPANDER) ──────────────────────────────────
    with st.expander("🔮 Prediction Settings", expanded=False):
        pred_col1, pred_col2 = st.columns(2)
        
        with pred_col1:
            pred_country = st.selectbox(
                "Select Country for Forecast",
                options=all_countries,
                index=0,
                key="pred_country"
            )
        
        with pred_col2:
            pred_disease = st.selectbox(
                "Select Disease for Forecast",
                options=df[df["Country"] == pred_country]["Disease"].unique().tolist(),
                key="pred_disease"
            )

    st.markdown("<hr>", unsafe_allow_html=True)
    
    # ── Filter data ────────────────────────────────────────────────────────
    filtered = filter_data(df, selected_countries, selected_diseases,
                           start_date, end_date)

    if filtered.empty:
        st.warning("⚠️ No data matches the current filters. Please adjust your selections.")
        return

    # ── KEY METRICS ────────────────────────────────────────────────────────
    st.markdown('<div class="section-title">📊 Key Metrics</div>',
                unsafe_allow_html=True)
    total_cases    = int(filtered["Cases"].sum())
    total_deaths   = int(filtered["Deaths"].sum())
    total_recovered= int(filtered["Recovered"].sum())
    total_active   = int(filtered["Active"].sum())
    avg_cfr        = filtered["CFR (%)"].mean()
    high_risk      = get_high_risk_region(filtered)
    fastest        = get_fastest_growing(filtered)

    m1, m2 = st.columns(2)
    with m1:
        m1_a, m1_b = st.columns(2)
        with m1_a:
            st.markdown(f"""
            <div class="metric-card blue">
                <div class="metric-label">Total Cases</div>
                <div class="metric-value">{total_cases:,}</div>
                <div class="metric-delta">{len(filtered['Country'].unique())} regions tracked</div>
            </div>""", unsafe_allow_html=True)
        with m1_b:
            st.markdown(f"""
            <div class="metric-card red">
                <div class="metric-label">Total Deaths</div>
                <div class="metric-value">{total_deaths:,}</div>
                <div class="metric-delta delta-up">CFR: {avg_cfr:.2f}%</div>
            </div>""", unsafe_allow_html=True)
    
    with m2:
        m2_a, m2_b = st.columns(2)
        with m2_a:
            st.markdown(f"""
            <div class="metric-card green">
                <div class="metric-label">Recovered</div>
                <div class="metric-value">{total_recovered:,}</div>
                <div class="metric-delta delta-down">
                    {(total_recovered/total_cases*100):.1f}% recovery rate
                </div>
            </div>""", unsafe_allow_html=True)
        with m2_b:
            st.markdown(f"""
            <div class="metric-card orange">
                <div class="metric-label">Active Cases</div>
                <div class="metric-value">{total_active:,}</div>
                <div class="metric-delta">{len(filtered['Disease'].unique())} disease(s)</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("<hr>", unsafe_allow_html=True)

    # ── EARLY WARNING ALERTS ───────────────────────────────────────────────
    st.markdown('<div class="section-title">⚠️ Early Warning Alerts</div>',
                unsafe_allow_html=True)

    risk_level = compute_risk_level(filtered, high_risk)
    alert_class = (
        "alert-critical" if "CRITICAL" in risk_level
        else "alert-warning" if "HIGH" in risk_level or "MODERATE" in risk_level
        else "alert-safe"
    )

    alert_col1, alert_col2 = st.columns([1, 1.2])
    with alert_col1:
        st.markdown(f"""
        <div class="{alert_class}">
            <strong>🔥 Highest Risk Region:</strong><br> {high_risk}<br>
            <small>{risk_level}</small>
        </div>""", unsafe_allow_html=True)
        st.markdown(f"""
        <div class="alert-warning">
            <strong>📈 Fastest Growing:</strong><br> {fastest}
        </div>""", unsafe_allow_html=True)
    
    with alert_col2:
        st.markdown("<strong>🧬 Disease Breakdown:</strong>", unsafe_allow_html=True)
        for disease in filtered["Disease"].unique()[:3]:
            sub  = filtered[filtered["Disease"] == disease]
            cfr  = sub["CFR (%)"].mean()
            cls  = "alert-critical" if cfr >= 15 else "alert-warning" if cfr >= 5 else "alert-safe"
            icon = "🔴" if cfr >= 15 else "🟡" if cfr >= 5 else "🟢"
            st.markdown(f"""
            <div class="{cls}">
                {icon} <strong>{disease}</strong><br>
                <small>CFR: {cfr:.2f}% | Cases: {int(sub['Cases'].sum()):,}</small>
            </div>""", unsafe_allow_html=True)

    st.markdown("<hr>", unsafe_allow_html=True)

    # ── CHARTS ─────────────────────────────────────────────────────────────
    st.markdown('<div class="section-title">📈 Cases Over Time</div>',
                unsafe_allow_html=True)
    fig1 = plot_cases_over_time(filtered)
    st.pyplot(fig1, use_container_width=True)
    plt.close(fig1)

    # Insight
    peak_disease = (filtered.groupby("Disease")["Cases"]
                            .sum().idxmax())
    peak_month   = (filtered.groupby("Month")["Cases"]
                            .sum().idxmax())
    st.markdown(f"""
    <div class="insight-box">
        💡 <strong>Insight:</strong> <strong>{peak_disease}</strong> had the highest
        cumulative cases. Peak activity: <strong>{peak_month}</strong>.
    </div>""", unsafe_allow_html=True)

    st.markdown("<hr>", unsafe_allow_html=True)

    # Two-column chart layout
    left, right = st.columns([1, 1])

    with left:
        st.markdown('<div class="section-title">🌍 Cases by Region</div>',
                    unsafe_allow_html=True)
        fig2 = plot_cases_by_region(filtered)
        st.pyplot(fig2, use_container_width=True)
        plt.close(fig2)

    with right:
        st.markdown('<div class="section-title">💀 Case-Fatality Rate</div>',
                    unsafe_allow_html=True)
        fig4 = plot_cfr_comparison(filtered)
        st.pyplot(fig4, use_container_width=True)
        plt.close(fig4)

    st.markdown("<hr>", unsafe_allow_html=True)

    # ── HEATMAP ────────────────────────────────────────────────────────────
    st.markdown('<div class="section-title">🔥 Risk Intensity Heatmap</div>',
                unsafe_allow_html=True)
    fig3 = plot_heatmap(filtered)
    st.pyplot(fig3, use_container_width=True)
    plt.close(fig3)

    st.markdown(f"""
    <div class="insight-box">
        💡 <strong>Heatmap Insight:</strong>
        Darker cells = higher case counts. <strong>{high_risk}</strong> shows persistent activity — priority monitoring zone.
    </div>""", unsafe_allow_html=True)

    st.markdown("<hr>", unsafe_allow_html=True)

    # ── TREND PREDICTION ───────────────────────────────────────────────────
    st.markdown('<div class="section-title">🔮 Trend Prediction (4-Week Forecast)</div>',
                unsafe_allow_html=True)
    fig_pred = plot_trend_prediction(df, pred_country, pred_disease)
    if fig_pred:
        st.pyplot(fig_pred, use_container_width=True)
        plt.close(fig_pred)

        # Compute slope direction
        sub_pred = (df[(df["Country"] == pred_country) &
                       (df["Disease"] == pred_disease)]
                      .groupby("Date")["Cases"].sum().reset_index())
        if len(sub_pred) >= 2:
            x_num  = mdates.date2num(sub_pred["Date"])
            coef   = np.polyfit(x_num, sub_pred["Cases"], 1)
            direction = "📈 Increasing" if coef[0] > 0 else "📉 Decreasing"
            weekly_change = abs(coef[0]) * 7
            st.markdown(f"""
            <div class="insight-box">
                🔮 <strong>Forecast:</strong> Cases in <strong>{pred_country} / {pred_disease}</strong>
                trending <strong>{direction}</strong>.
                Estimated weekly change: <strong>~{weekly_change:,.0f} cases/week</strong>.
            </div>""", unsafe_allow_html=True)
    else:
        st.info("Not enough data points for this country/disease combination to generate a prediction.")

    st.markdown("<hr>", unsafe_allow_html=True)

    # ── DETAILED DATA TABLE ────────────────────────────────────────────────
    st.markdown('<div class="section-title">📋 Filtered Data Table</div>',
                unsafe_allow_html=True)
    display_cols = ["Date", "Country", "Disease", "Cases",
                    "Deaths", "Recovered", "Active", "CFR (%)"]
    st.dataframe(
        filtered[display_cols].sort_values("Date", ascending=False).reset_index(drop=True),
        use_container_width=True,
        height=300,
    )

    # ── DOWNLOAD BUTTON ────────────────────────────────────────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    csv_buffer = io.StringIO()
    filtered[display_cols].to_csv(csv_buffer, index=False)
    st.download_button(
        label="⬇️  Download Filtered Report as CSV",
        data=csv_buffer.getvalue(),
        file_name=f"outbreak_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
        mime="text/csv",
    )

    # ── FOOTER ─────────────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown(
        "<center><small style='color:#3b6b8c'>"
        "🦠 Disease Outbreak Early Warning System · "
        "Data is illustrative and for educational/demo purposes only · "
        f"Records in view: {len(filtered):,}"
        "</small></center>",
        unsafe_allow_html=True
    )


# ── Entry point ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    main()
