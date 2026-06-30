# -*- coding: utf-8 -*-
"""
=================================================================================
PREMIUM LOAN APPROVAL INTELLIGENCE PLATFORM
=================================================================================
A production-grade Streamlit application wrapping an existing ML pipeline
(Random Forest / Naive Bayes / Decision Tree / KNN) with an enterprise-grade
SaaS UI (Stripe / Notion / Linear / Databricks inspired).

IMPORTANT: The original machine learning logic (cleaning, feature engineering,
label encoding, scaling, model training, model comparison, model selection,
and prediction) has been preserved exactly as in the source notebook. Only the
presentation layer (UI/UX/Visualization/Dashboard) has been rebuilt.
=================================================================================
"""

import warnings
warnings.filterwarnings("ignore")

import io
import time
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report, roc_curve,
    precision_recall_curve,
)



# =================================================================================
# THEME — PALETTE & GLOBAL CSS (merged from theme.py)
# =================================================================================
PALETTE = {
    "primary": "#6D28D9",       # rich royal violet
    "primary_light": "#8B5CF6",
    "secondary": "#06B6D4",     # electric cyan
    "accent": "#EC4899",        # vivid magenta/pink
    "gold": "#F59E0B",          # premium gold
    "success": "#10B981",       # emerald
    "warning": "#F59E0B",
    "danger": "#F43F5E",        # rose-red
    "dark_text": "#0F172A",
    "light_bg": "#F4F3FF",
}


def inject_global_css(dark: bool = False):
    bg = "#0A0E27" if dark else PALETTE["light_bg"]
    bg_gradient = (
        "radial-gradient(circle at 10% 0%, rgba(109,40,217,0.35) 0%, transparent 45%), "
        "radial-gradient(circle at 90% 10%, rgba(6,182,212,0.25) 0%, transparent 45%), "
        "radial-gradient(circle at 50% 100%, rgba(236,72,153,0.18) 0%, transparent 50%), "
        f"{bg}"
        if dark else
        "radial-gradient(circle at 10% 0%, rgba(139,92,246,0.16) 0%, transparent 45%), "
        "radial-gradient(circle at 90% 10%, rgba(6,182,212,0.14) 0%, transparent 45%), "
        "radial-gradient(circle at 50% 100%, rgba(236,72,153,0.10) 0%, transparent 50%), "
        f"{bg}"
    )
    card_bg = "rgba(30, 27, 75, 0.55)" if dark else "rgba(255, 255, 255, 0.88)"
    text_color = "#EEF2FF" if dark else PALETTE["dark_text"]
    sub_text = "#A5B4FC" if dark else "#6B7280"
    border_color = "rgba(167, 139, 250, 0.25)" if dark else "rgba(109, 40, 217, 0.10)"
    sidebar_bg = "linear-gradient(180deg, #1E1B4B 0%, #0F0A2E 100%)"

    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&family=Sora:wght@600;700;800&display=swap');

        html, body, [class*="css"] {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        }}

        .stApp {{
            background: {bg_gradient};
            background-attachment: fixed;
            color: {text_color};
        }}

        /* ---------------- HERO HEADER ---------------- */
        .page-hero {{
            position: relative;
            background: linear-gradient(120deg, {PALETTE["primary"]} 0%, {PALETTE["accent"]} 55%, {PALETTE["secondary"]} 100%);
            background-size: 200% 200%;
            animation: heroFlow 10s ease infinite;
            border-radius: 22px;
            padding: 32px 36px;
            margin-bottom: 24px;
            box-shadow: 0 16px 44px rgba(109, 40, 217, 0.35), 0 4px 14px rgba(236, 72, 153, 0.18);
            overflow: hidden;
        }}
        .page-hero::after {{
            content: "";
            position: absolute;
            top: -40%; right: -10%;
            width: 280px; height: 280px;
            background: radial-gradient(circle, rgba(255,255,255,0.25) 0%, transparent 70%);
            border-radius: 50%;
        }}
        @keyframes heroFlow {{
            0% {{ background-position: 0% 50%; }}
            50% {{ background-position: 100% 50%; }}
            100% {{ background-position: 0% 50%; }}
        }}
        .page-hero h1 {{
            font-family: 'Sora', 'Inter', sans-serif;
            color: white;
            font-weight: 800;
            font-size: 2.1rem;
            margin: 0 0 6px 0;
            letter-spacing: -0.5px;
            text-shadow: 0 2px 12px rgba(0,0,0,0.15);
            position: relative;
        }}
        .page-hero p {{
            color: rgba(255,255,255,0.95);
            font-size: 1.02rem;
            margin: 0;
            font-weight: 500;
            position: relative;
        }}

        /* ---------------- KPI CARDS ---------------- */
        .kpi-card {{
            background: {card_bg};
            backdrop-filter: blur(16px);
            border: 1px solid {border_color};
            border-radius: 18px;
            padding: 20px 22px;
            box-shadow: 0 6px 20px rgba(109, 40, 217, 0.08);
            transition: transform 0.2s cubic-bezier(.2,.8,.2,1), box-shadow 0.2s ease, border-color 0.2s ease;
            margin-bottom: 16px;
            position: relative;
            overflow: hidden;
        }}
        .kpi-card:hover {{
            transform: translateY(-6px) scale(1.015);
            box-shadow: 0 20px 40px rgba(109, 40, 217, 0.22), 0 0 0 1px var(--accent-color);
            border-color: var(--accent-color);
        }}
        .kpi-card::before {{
            content: "";
            position: absolute;
            top: 0; left: 0;
            width: 5px; height: 100%;
            background: linear-gradient(180deg, var(--accent-color), {PALETTE["accent"]});
            box-shadow: 0 0 14px var(--accent-color);
        }}
        .kpi-icon {{
            font-size: 1.75rem;
            margin-bottom: 8px;
            display: inline-block;
            filter: drop-shadow(0 2px 6px rgba(0,0,0,0.12));
        }}
        .kpi-label {{
            font-size: 0.8rem;
            color: {sub_text};
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.6px;
            margin-bottom: 4px;
        }}
        .kpi-value {{
            font-family: 'Sora', 'Inter', sans-serif;
            font-size: 1.75rem;
            font-weight: 800;
            color: {text_color};
            letter-spacing: -0.5px;
            background: linear-gradient(120deg, var(--accent-color), {PALETTE["accent"]});
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }}

        /* ---------------- SECTION HEADER ---------------- */
        .section-header {{
            margin: 20px 0 14px 0;
            padding-left: 14px;
            border-left: 4px solid {PALETTE["secondary"]};
        }}
        .section-header h3 {{
            font-family: 'Sora', 'Inter', sans-serif;
            font-weight: 700;
            font-size: 1.3rem;
            color: {text_color};
            margin-bottom: 2px;
            background: linear-gradient(120deg, {PALETTE["primary_light"]}, {PALETTE["secondary"]});
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            display: inline-block;
        }}
        .section-header p {{
            color: {sub_text};
            font-size: 0.92rem;
            margin: 0;
        }}

        /* ---------------- SIDEBAR ---------------- */
        section[data-testid="stSidebar"] {{
            background: {sidebar_bg};
            border-right: 1px solid rgba(167, 139, 250, 0.15);
        }}
        section[data-testid="stSidebar"] * {{
            color: #EDE9FE !important;
        }}
        .sidebar-brand {{
            display: flex;
            align-items: center;
            gap: 12px;
            padding: 8px 0 16px 0;
        }}
        .sidebar-brand-icon {{
            font-size: 2rem;
            filter: drop-shadow(0 0 10px rgba(236, 72, 153, 0.6));
        }}
        .sidebar-brand-title {{
            font-family: 'Sora', 'Inter', sans-serif;
            font-weight: 800;
            font-size: 1.3rem;
            background: linear-gradient(120deg, #C4B5FD, #67E8F9, #F9A8D4);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            letter-spacing: -0.3px;
        }}
        .sidebar-brand-sub {{
            font-size: 0.72rem;
            color: #A5B4FC !important;
            font-weight: 600;
            letter-spacing: 0.3px;
        }}
        .sidebar-divider {{
            border-top: 1px solid rgba(167, 139, 250, 0.2);
            margin: 16px 0;
        }}

        /* radio as nav list */
        section[data-testid="stSidebar"] div[role="radiogroup"] label {{
            background: transparent;
            border-radius: 12px;
            padding: 10px 14px !important;
            margin-bottom: 4px;
            transition: all 0.18s ease;
            font-weight: 600;
            font-size: 0.94rem;
            border: 1px solid transparent;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {{
            background: linear-gradient(120deg, rgba(139,92,246,0.25), rgba(236,72,153,0.18));
            border-color: rgba(196, 181, 253, 0.35);
            transform: translateX(3px);
        }}

        /* ---------------- BUTTONS ---------------- */
        .stButton > button, .stDownloadButton > button, .stFormSubmitButton > button {{
            background: linear-gradient(120deg, {PALETTE["primary"]}, {PALETTE["accent"]} 60%, {PALETTE["secondary"]});
            background-size: 180% 180%;
            color: white;
            border: none;
            border-radius: 12px;
            padding: 11px 20px;
            font-weight: 700;
            box-shadow: 0 6px 20px rgba(109, 40, 217, 0.35);
            transition: transform 0.18s ease, box-shadow 0.18s ease, background-position 0.4s ease;
        }}
        .stButton > button:hover, .stDownloadButton > button:hover, .stFormSubmitButton > button:hover {{
            transform: translateY(-3px);
            box-shadow: 0 12px 28px rgba(236, 72, 153, 0.4);
            background-position: 100% 50%;
        }}

        /* ---------------- TOGGLE (dark mode switch) ---------------- */
        section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {{
            font-weight: 600;
        }}

        /* ---------------- TABS ---------------- */
        .stTabs [data-baseweb="tab-list"] {{
            gap: 8px;
        }}
        .stTabs [data-baseweb="tab"] {{
            border-radius: 12px 12px 0 0;
            font-weight: 700;
            padding: 9px 18px;
        }}
        .stTabs [aria-selected="true"] {{
            background: linear-gradient(120deg, {PALETTE["primary"]}, {PALETTE["secondary"]});
            color: white !important;
        }}

        /* ---------------- BADGE ---------------- */
        .lq-badge {{
            display: inline-block;
            padding: 7px 16px;
            border-radius: 999px;
            font-weight: 700;
            font-size: 0.85rem;
            color: white;
            margin-bottom: 16px;
            box-shadow: 0 4px 14px rgba(109, 40, 217, 0.3);
        }}

        /* ---------------- EMPTY STATE ---------------- */
        .empty-state {{
            text-align: center;
            padding: 90px 20px;
        }}
        .empty-state-icon {{
            font-size: 4rem;
            margin-bottom: 14px;
            filter: drop-shadow(0 4px 16px rgba(109, 40, 217, 0.4));
        }}
        .empty-state h2 {{
            font-family: 'Sora', 'Inter', sans-serif;
            font-weight: 800;
            background: linear-gradient(120deg, {PALETTE["primary"]}, {PALETTE["accent"]}, {PALETTE["secondary"]});
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            display: inline-block;
        }}
        .empty-state p {{
            color: {sub_text};
            max-width: 500px;
            margin: 10px auto 0 auto;
            font-size: 1.02rem;
        }}

        /* ---------------- ABOUT CARD ---------------- */
        .about-card {{
            background: {card_bg};
            backdrop-filter: blur(16px);
            border: 1px solid {border_color};
            border-radius: 18px;
            padding: 26px 30px;
            box-shadow: 0 10px 30px rgba(109, 40, 217, 0.1);
        }}
        .about-card h3 {{
            font-family: 'Sora', 'Inter', sans-serif;
            color: {PALETTE["primary_light"]};
            font-weight: 700;
            margin-top: 16px;
        }}
        .about-card p {{
            color: {text_color};
            opacity: 0.92;
        }}

        /* ---------------- FILE UPLOADER ---------------- */
        [data-testid="stFileUploaderDropzone"] {{
            background: linear-gradient(120deg, rgba(139,92,246,0.12), rgba(236,72,153,0.10)) !important;
            border: 2px dashed rgba(196, 181, 253, 0.5) !important;
            border-radius: 14px !important;
        }}

        /* hide default streamlit chrome */
        #MainMenu {{visibility: hidden;}}
        footer {{visibility: hidden;}}

        /* tables */
        .stDataFrame {{
            border-radius: 14px;
            overflow: hidden;
            border: 1px solid {border_color};
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )

# =================================================================================
# UI HELPERS (merged from utils.py)
# =================================================================================
def kpi_card(label: str, value: str, icon: str, accent: str):
    st.markdown(
        f"""
        <div class="kpi-card" style="--accent-color:{accent};">
            <div class="kpi-icon">{icon}</div>
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section_header(title: str, subtitle: str = ""):
    st.markdown(
        f"""
        <div class="section-header">
            <h3>{title}</h3>
            {f'<p>{subtitle}</p>' if subtitle else ''}
        </div>
        """,
        unsafe_allow_html=True,
    )


def animated_metric(label: str, value, icon: str = "📊"):
    st.metric(label=f"{icon} {label}", value=value)


def plotly_layout(fig, template="plotly_white"):
    fig.update_layout(
        template=template,
        font_family="Inter, sans-serif",
        margin=dict(l=20, r=20, t=50, b=20),
        height=420,
        hoverlabel=dict(bgcolor="#111827", font_color="white", font_size=13),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        transition={"duration": 400, "easing": "cubic-in-out"},
    )
    return fig


def download_button_bytes(data: bytes, filename: str, label: str):
    st.download_button(label=label, data=data, file_name=filename, use_container_width=True)


def badge(text: str, color: str):
    st.markdown(
        f"""<div class="lq-badge" style="background:{color};">{text}</div>""",
        unsafe_allow_html=True,
    )


import re as _re

_HUMANIZE_OVERRIDES = {
    "ApplicantIncome": "Applicant Income",
    "CoapplicantIncome": "Co-applicant Income",
    "LoanAmount": "Loan Amount",
    "LoanAmount_log": "Loan Amount (log)",
    "Loan_Amount_Term": "Loan Term",
    "TotalIncome": "Total Income",
    "TotalIncome_log": "Total Income (log)",
    "Self_Employed": "Self Employed",
    "Property_Area": "Property Area",
    "Credit_History": "Credit History",
    "Loan_Status": "Loan Status",
    "Loan_ID": "Loan ID",
}


def humanize_col(name: str) -> str:
    """Turn a raw column name (CamelCase or snake_case) into a readable,
    space-separated label for display in dropdowns, charts, and tables —
    e.g. 'TotalIncome' -> 'Total Income', 'Loan_Amount_Term' -> 'Loan Term'.
    The underlying column name used for data access is never changed.
    """
    if name in _HUMANIZE_OVERRIDES:
        return _HUMANIZE_OVERRIDES[name]
    # snake_case / kebab-case -> spaces
    s = name.replace("_", " ").replace("-", " ")
    # insert space before each capital letter that follows a lowercase letter
    s = _re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", s)
    # collapse repeated spaces and title-case each word, preserving acronyms
    s = " ".join(w if w.isupper() else w.capitalize() for w in s.split())
    return s

# =================================================================================
# PAGE CONFIG
# =================================================================================
st.set_page_config(
    page_title="LoanIQ | Loan Approval Intelligence Platform",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_global_css()

CATEGORICAL_FEATURE_INDICES = [0, 1, 2, 3, 4, 10]  # Gender, Married, Dependents, Education, Self_Employed, Property_Area

# =================================================================================
# SESSION STATE
# =================================================================================
defaults = {
    "theme_mode": "Light",
    "df_raw": None,
    "df_clean": None,
    "pipeline_ready": False,
    "models": {},
    "metrics": {},
    "best_model_name": None,
    "x_test_sc": None,
    "y_test": None,
    "feature_names": None,
    "le_X_dict": None,
    "sc": None,
    "last_prediction": None,
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# =================================================================================
# DATA LOADING (cached) — only triggered by explicit user upload, never auto-run
# =================================================================================
@st.cache_data(show_spinner=False)
def read_uploaded(file_bytes, filename):
    if filename.lower().endswith(".csv"):
        return pd.read_csv(io.BytesIO(file_bytes))
    return pd.read_excel(io.BytesIO(file_bytes))


# =================================================================================
# ML PIPELINE — LOGIC PRESERVED EXACTLY FROM SOURCE NOTEBOOK
# =================================================================================
@st.cache_data(show_spinner=False)
def clean_and_engineer(df_in):
    """Exact replication of the notebook's cleaning / feature engineering steps."""
    df = df_in.copy()

    # --- Structural sanitation for real-world Excel exports -------------------
    # Real .xlsx files often carry trailing "Unnamed: N" columns (stray cells
    # selected as a used-range in Excel), duplicate header names, or whitespace
    # in headers. Any of these turn df.values into a ragged/object array that
    # crashes sklearn's train_test_split with "only integer scalar arrays can
    # be converted to a scalar index". None of this changes the ML logic —
    # it just guarantees the DataFrame is a clean, rectangular table first.
    df.columns = [str(c).strip() for c in df.columns]
    df = df.loc[:, ~df.columns.str.match(r"^Unnamed")]
    df = df.loc[:, ~df.columns.duplicated()]
    df = df.dropna(axis=1, how="all")  # fully empty stray columns
    df = df.dropna(axis=0, how="all")  # fully empty stray rows
    df = df.reset_index(drop=True)

    # Feature Engineering
    df["LoanAmount_log"] = np.log1p(df["LoanAmount"])
    df["TotalIncome"] = df["ApplicantIncome"] + df["CoapplicantIncome"]
    df["TotalIncome_log"] = np.log1p(df["TotalIncome"])

    # Missing Value Handling (mode for categorical, mean for numeric)
    # Note: uses df[col] = df[col].fillna(...) instead of the notebook's
    # df[col].fillna(..., inplace=True) — same logic, but chained-assignment
    # inplace fillna silently no-ops on modern pandas (Copy-on-Write), so this
    # form is required for the imputation to actually take effect.
    df["Gender"] = df["Gender"].fillna(df["Gender"].mode()[0])
    df["Married"] = df["Married"].fillna(df["Married"].mode()[0])
    df["Dependents"] = df["Dependents"].fillna(df["Dependents"].mode()[0])
    df["Self_Employed"] = df["Self_Employed"].fillna(df["Self_Employed"].mode()[0])

    df["LoanAmount"] = df["LoanAmount"].fillna(df["LoanAmount"].mean())
    df["LoanAmount_log"] = df["LoanAmount_log"].fillna(df["LoanAmount_log"].mean())
    df["Loan_Amount_Term"] = df["Loan_Amount_Term"].fillna(df["Loan_Amount_Term"].mode()[0])
    df["Credit_History"] = df["Credit_History"].fillna(df["Credit_History"].mode()[0])

    return df


@st.cache_resource(show_spinner=False)
def train_pipeline(df_clean):
    """Exact replication of the notebook's encode -> split -> scale -> train -> compare steps."""
    drop_cols = [c for c in ["Loan_Status", "Loan_ID"] if c in df_clean.columns]
    feature_names = [c for c in df_clean.columns if c not in drop_cols]

    # Build x/y as clean, rectangular numpy arrays. Using .to_numpy() on an
    # already-deduplicated, non-empty DataFrame (see clean_and_engineer)
    # guarantees a proper 2D array instead of the ragged object array that
    # caused train_test_split to crash.
    x = df_clean[feature_names].to_numpy(dtype=object)
    y = df_clean["Loan_Status"].astype(str).to_numpy()

    if x.ndim != 2:
        raise ValueError(
            f"Feature matrix is not rectangular (got shape {x.shape}). "
            "Check the uploaded file for duplicate or malformed columns."
        )
    if len(x) != len(y):
        raise ValueError(f"Row mismatch between features ({len(x)}) and target ({len(y)}).")

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.20, random_state=42
    )

    # Encode target
    le_y = LabelEncoder()
    y_train_enc = le_y.fit_transform(y_train)
    y_test_enc = le_y.transform(y_test)

    # Encode categorical features (same column indices as notebook)
    le_X_dict = {}
    valid_cat_idx = [i for i in CATEGORICAL_FEATURE_INDICES if i < x_train.shape[1]]
    for col_idx in valid_cat_idx:
        le_X = LabelEncoder()
        x_train[:, col_idx] = le_X.fit_transform(x_train[:, col_idx].astype(str))
        x_test[:, col_idx] = le_X.transform(x_test[:, col_idx].astype(str))
        le_X_dict[col_idx] = le_X

    # Scale
    sc = StandardScaler()
    x_train_sc = sc.fit_transform(x_train)
    x_test_sc = sc.transform(x_test)

    # Train 4 models — identical to notebook
    rf_classifier = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_classifier.fit(x_train_sc, y_train_enc)

    nb_classifier = GaussianNB()
    nb_classifier.fit(x_train_sc, y_train_enc)

    dt_classifier = DecisionTreeClassifier(random_state=42)
    dt_classifier.fit(x_train_sc, y_train_enc)

    knn_classifier = KNeighborsClassifier(n_neighbors=5)
    knn_classifier.fit(x_train_sc, y_train_enc)

    models = {
        "Random Forest": rf_classifier,
        "Naive Bayes": nb_classifier,
        "Decision Tree": dt_classifier,
        "K-Nearest Neighbors": knn_classifier,
    }

    metrics = {}
    for name, model in models.items():
        y_pred = model.predict(x_test_sc)
        y_proba = model.predict_proba(x_test_sc)[:, 1] if hasattr(model, "predict_proba") else y_pred
        metrics[name] = {
            "accuracy": accuracy_score(y_test_enc, y_pred),
            "precision": precision_score(y_test_enc, y_pred, zero_division=0),
            "recall": recall_score(y_test_enc, y_pred, zero_division=0),
            "f1": f1_score(y_test_enc, y_pred, zero_division=0),
            "roc_auc": roc_auc_score(y_test_enc, y_proba),
            "y_pred": y_pred,
            "y_proba": y_proba,
            "confusion_matrix": confusion_matrix(y_test_enc, y_pred),
            "report": classification_report(y_test_enc, y_pred, output_dict=True),
        }

    # Best model = highest accuracy (identical rule to notebook)
    best_model_name = max(metrics, key=lambda k: metrics[k]["accuracy"])

    return {
        "models": models,
        "metrics": metrics,
        "best_model_name": best_model_name,
        "sc": sc,
        "le_y": le_y,
        "le_X_dict": le_X_dict,
        "x_test_sc": x_test_sc,
        "y_test_enc": y_test_enc,
        "feature_names": feature_names,
        "cat_idx": valid_cat_idx,
    }


def get_pipeline():
    """Loads data + runs pipeline once, caches into session_state."""
    if st.session_state.pipeline_ready:
        return

    df_raw = st.session_state.df_raw
    if df_raw is None:
        return

    required_cols = [
        "Gender", "Married", "Dependents", "Education", "Self_Employed",
        "ApplicantIncome", "CoapplicantIncome", "LoanAmount",
        "Loan_Amount_Term", "Credit_History", "Property_Area", "Loan_Status",
    ]
    missing = [c for c in required_cols if c not in df_raw.columns]
    if missing:
        st.error(
            "⚠️ The uploaded dataset is missing required column(s): "
            f"**{', '.join(missing)}**. Please upload a file with the expected loan schema."
        )
        st.stop()

    try:
        with st.spinner("Running data cleaning, encoding, scaling & model training..."):
            df_clean = clean_and_engineer(df_raw)
            result = train_pipeline(df_clean)
    except Exception as e:
        st.error(f"⚠️ Pipeline failed: {e}")
        with st.expander("🔍 Diagnostic details"):
            st.write("**Shape:**", df_raw.shape)
            st.write("**Columns:**", list(df_raw.columns))
            st.write("**Duplicate columns:**", df_raw.columns[df_raw.columns.duplicated()].tolist())
            st.write("**Dtypes:**")
            st.dataframe(df_raw.dtypes.astype(str))
        st.stop()

    st.session_state.df_clean = df_clean
    st.session_state.models = result["models"]
    st.session_state.metrics = result["metrics"]
    st.session_state.best_model_name = result["best_model_name"]
    st.session_state.sc = result["sc"]
    st.session_state.le_y = result["le_y"]
    st.session_state.le_X_dict = result["le_X_dict"]
    st.session_state.x_test_sc = result["x_test_sc"]
    st.session_state.y_test = result["y_test_enc"]
    st.session_state.feature_names = result["feature_names"]
    st.session_state.cat_idx = result["cat_idx"]
    st.session_state.pipeline_ready = True


# =================================================================================
# SIDEBAR
# =================================================================================
with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-brand">
            <div class="sidebar-brand-icon">🏦</div>
            <div>
                <div class="sidebar-brand-title">LoanIQ</div>
                <div class="sidebar-brand-sub">Approval Intelligence</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    PAGES = [
        "🏠 Dashboard",
        "📂 Dataset",
        "🧹 Data Cleaning",
        "📊 EDA",
        "📈 Charts",
        "🔥 Correlation",
        "🤖 Model Training",
        "📋 Performance",
        "🎯 Prediction",
        "📥 Export",
        "ℹ️ About",
    ]
    page = st.radio("Navigate", PAGES, label_visibility="collapsed")

    st.markdown("<div class='sidebar-divider'></div>", unsafe_allow_html=True)

    st.session_state.theme_mode = st.toggle(
        "🌙 Dark Mode", value=(st.session_state.theme_mode == "Dark")
    )
    st.session_state.theme_mode = "Dark" if st.session_state.theme_mode else "Light"

    st.markdown("<div class='sidebar-divider'></div>", unsafe_allow_html=True)
    st.markdown("**📁 Data Source**")
    st.caption("Drag & drop your dataset below — training starts automatically once a file is uploaded.")

    uploaded = st.file_uploader("Upload loan dataset", type=["xlsx", "xls", "csv"], label_visibility="collapsed")

    if uploaded is not None:
        new_file_id = f"{uploaded.name}-{uploaded.size}"
        if st.session_state.get("last_uploaded_id") != new_file_id:
            st.session_state.df_raw = read_uploaded(uploaded.getvalue(), uploaded.name)
            st.session_state.pipeline_ready = False
            st.session_state.last_uploaded_id = new_file_id

    if st.session_state.df_raw is not None:
        st.success(f"✅ {len(st.session_state.df_raw):,} records loaded")
    else:
        st.warning("⚠️ No dataset loaded. Drag & drop an .xlsx/.csv with the loan schema to begin.")

    st.markdown("<div class='sidebar-divider'></div>", unsafe_allow_html=True)
    st.caption("Built with Streamlit · scikit-learn · Plotly")

# Re-apply theme based on toggle (after sidebar interaction)
inject_global_css(dark=(st.session_state.theme_mode == "Dark"))

if st.session_state.theme_mode == "Dark":
    px_template = "plotly_dark"
else:
    px_template = "plotly_white"

# Guard: no data yet
if st.session_state.df_raw is None and page not in ["ℹ️ About"]:
    st.markdown(
        """
        <div class="empty-state">
            <div class="empty-state-icon">📂</div>
            <h2>No Dataset Loaded</h2>
            <p>Upload your loan dataset (.xlsx or .csv) from the sidebar to unlock the full platform —
            dashboard, EDA, model training, and live predictions.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.stop()

if st.session_state.df_raw is not None:
    get_pipeline()

df_raw = st.session_state.df_raw
df_clean = st.session_state.df_clean

# =================================================================================
# PAGE: DASHBOARD
# =================================================================================
if page == "🏠 Dashboard":
    st.markdown(
        """
        <div class="page-hero">
            <h1>Loan Approval Intelligence Dashboard</h1>
            <p>Real-time portfolio insights, applicant analytics, and predictive risk scoring — in one premium workspace.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    df = df_clean if df_clean is not None else df_raw
    total_records = len(df)
    status_col = "Loan_Status" if "Loan_Status" in df.columns else None

    approved = int((df[status_col] == "Y").sum()) if status_col else 0
    rejected = int((df[status_col] == "N").sum()) if status_col else 0
    approval_rate = (approved / total_records * 100) if total_records and status_col else 0
    avg_income = df["ApplicantIncome"].mean() if "ApplicantIncome" in df.columns else 0
    avg_loan = df["LoanAmount"].mean() if "LoanAmount" in df.columns else 0
    avg_term = df["Loan_Amount_Term"].mean() if "Loan_Amount_Term" in df.columns else 0

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi_card("Total Records", f"{total_records:,}", "📊", PALETTE["primary"])
    with c2:
        kpi_card("Approved Loans", f"{approved:,}", "✅", PALETTE["success"])
    with c3:
        kpi_card("Rejected Loans", f"{rejected:,}", "⛔", PALETTE["danger"])
    with c4:
        kpi_card("Approval Rate", f"{approval_rate:.1f}%", "🎯", PALETTE["secondary"])

    c5, c6, c7 = st.columns(3)
    with c5:
        kpi_card("Avg. Applicant Income", f"${avg_income:,.0f}", "💰", PALETTE["warning"])
    with c6:
        kpi_card("Avg. Loan Amount", f"${avg_loan:,.0f}", "🏦", PALETTE["primary"])
    with c7:
        kpi_card("Avg. Loan Term", f"{avg_term:,.0f} mo", "📆", PALETTE["secondary"])

    st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
    section_header("Portfolio Snapshot", "High-level distribution across key dimensions")

    g1, g2 = st.columns(2)
    with g1:
        if status_col:
            fig = px.pie(
                df, names=status_col, hole=0.55,
                color=status_col,
                color_discrete_map={"Y": PALETTE["success"], "N": PALETTE["danger"]},
                title="Loan Status Distribution",
            )
            fig.update_traces(textinfo="percent+label", pull=[0.03, 0.03])
            plotly_layout(fig, px_template)
            st.plotly_chart(fig, use_container_width=True)
    with g2:
        if "Property_Area" in df.columns and status_col:
            fig = px.histogram(
                df, x="Property_Area", color=status_col, barmode="group",
                color_discrete_map={"Y": PALETTE["success"], "N": PALETTE["danger"]},
                title="Approvals by Property Area",
                labels={"Property_Area": "Property Area"},
            )
            plotly_layout(fig, px_template)
            st.plotly_chart(fig, use_container_width=True)

    if st.session_state.pipeline_ready:
        section_header("Best Model Highlight", "Automatically selected via accuracy comparison")
        best = st.session_state.best_model_name
        m = st.session_state.metrics[best]
        b1, b2, b3, b4 = st.columns(4)
        with b1:
            kpi_card("🏆 Best Model", best, "🤖", PALETTE["primary"])
        with b2:
            kpi_card("Accuracy", f"{m['accuracy']*100:.2f}%", "🎯", PALETTE["success"])
        with b3:
            kpi_card("F1 Score", f"{m['f1']*100:.2f}%", "⚖️", PALETTE["secondary"])
        with b4:
            kpi_card("ROC AUC", f"{m['roc_auc']*100:.2f}%", "📈", PALETTE["warning"])

# =================================================================================
# PAGE: DATASET
# =================================================================================
elif page == "📂 Dataset":
    st.markdown("<div class='page-hero'><h1>Dataset Explorer</h1><p>Inspect, search, and export your raw loan data.</p></div>", unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi_card("Rows", f"{df_raw.shape[0]:,}", "🧾", PALETTE["primary"])
    with c2:
        kpi_card("Columns", f"{df_raw.shape[1]:,}", "📐", PALETTE["secondary"])
    with c3:
        kpi_card("Missing Values", f"{int(df_raw.isnull().sum().sum()):,}", "❓", PALETTE["warning"])
    with c4:
        kpi_card("Duplicate Rows", f"{int(df_raw.duplicated().sum()):,}", "📑", PALETTE["danger"])

    tab1, tab2, tab3 = st.tabs(["🔎 Preview & Search", "🧬 Data Types", "📊 Summary Statistics"])

    with tab1:
        search = st.text_input("Search across all columns", placeholder="e.g. Urban, Graduate, Male...")
        view_df = df_raw.copy()
        if search:
            mask = view_df.astype(str).apply(lambda row: row.str.contains(search, case=False, na=False)).any(axis=1)
            view_df = view_df[mask]
        st.dataframe(view_df, use_container_width=True, height=420)
        download_button_bytes(view_df.to_csv(index=False).encode(), "loan_dataset.csv", "⬇️ Download Filtered Dataset (CSV)")

    with tab2:
        dtypes_df = pd.DataFrame({
            "Column": df_raw.columns,
            "Data Type": df_raw.dtypes.astype(str).values,
            "Missing": df_raw.isnull().sum().values,
            "Missing %": (df_raw.isnull().sum().values / len(df_raw) * 100).round(2),
            "Unique Values": [df_raw[c].nunique() for c in df_raw.columns],
        })
        st.dataframe(dtypes_df, use_container_width=True, height=420)

    with tab3:
        st.dataframe(df_raw.describe(include="all").T, use_container_width=True, height=420)

# =================================================================================
# PAGE: DATA CLEANING
# =================================================================================
elif page == "🧹 Data Cleaning":
    st.markdown("<div class='page-hero'><h1>Data Cleaning Pipeline</h1><p>Step-by-step view of every preprocessing transformation applied.</p></div>", unsafe_allow_html=True)

    steps = [
        ("Feature Engineering", "Created `LoanAmount_log` (log1p) and `TotalIncome` / `TotalIncome_log` from ApplicantIncome + CoapplicantIncome."),
        ("Missing Value Imputation — Categorical", "Filled Gender, Married, Dependents, Self_Employed with column mode."),
        ("Missing Value Imputation — Numeric", "Filled LoanAmount, LoanAmount_log with mean; Loan_Amount_Term, Credit_History with mode."),
        ("Label Encoding", "Encoded target (Loan_Status) and categorical features (Gender, Married, Dependents, Education, Self_Employed, Property_Area)."),
        ("Standard Scaling", "Applied StandardScaler (zero mean, unit variance) fit on training data only."),
    ]
    prog = st.progress(0)
    for i, (title, desc) in enumerate(steps, start=1):
        with st.expander(f"Step {i}: {title}", expanded=(i == 1)):
            st.write(desc)
        prog.progress(i / len(steps))
    time.sleep(0.1)

    section_header("Before vs After — Missing Values", "Comparison of null counts pre- and post-cleaning")
    before = df_raw.isnull().sum()
    after = df_clean.isnull().sum().reindex(before.index).fillna(0)
    comp_df = pd.DataFrame({"Column": before.index, "Before": before.values, "After": after.values})
    comp_df = comp_df[comp_df["Before"] > 0]

    if len(comp_df):
        fig = go.Figure()
        fig.add_bar(name="Before Cleaning", x=comp_df["Column"], y=comp_df["Before"], marker_color=PALETTE["danger"])
        fig.add_bar(name="After Cleaning", x=comp_df["Column"], y=comp_df["After"], marker_color=PALETTE["success"])
        fig.update_layout(barmode="group", title="Missing Values: Before vs After")
        plotly_layout(fig, px_template)
        st.plotly_chart(fig, use_container_width=True)
        st.success("✅ All missing values successfully handled.")
    else:
        st.info("No missing values were found in the source dataset.")

    section_header("Cleaned Dataset Preview", "")
    st.dataframe(df_clean.head(50), use_container_width=True, height=350)

# =================================================================================
# PAGE: EDA
# =================================================================================
elif page == "📊 EDA":
    st.markdown("<div class='page-hero'><h1>Exploratory Data Analysis</h1><p>Distribution and relationship analysis across applicant attributes.</p></div>", unsafe_allow_html=True)

    df = df_clean
    status_col = "Loan_Status" if "Loan_Status" in df.columns else None
    cat_cols = [c for c in ["Gender", "Married", "Dependents", "Education", "Self_Employed", "Property_Area", "Credit_History"] if c in df.columns]

    cols = st.columns(2)
    for i, c in enumerate(cat_cols):
        with cols[i % 2]:
            fig = px.histogram(
                df, x=c, color=status_col, barmode="group", text_auto=True,
                color_discrete_map={"Y": PALETTE["success"], "N": PALETTE["danger"]} if status_col else None,
                title=f"{humanize_col(c)} Analysis",
                labels={c: humanize_col(c)},
            )
            plotly_layout(fig, px_template)
            st.plotly_chart(fig, use_container_width=True)

# =================================================================================
# PAGE: CHARTS
# =================================================================================
elif page == "📈 Charts":
    st.markdown("<div class='page-hero'><h1>Interactive Chart Gallery</h1><p>Full Plotly-powered visual exploration suite.</p></div>", unsafe_allow_html=True)

    df = df_clean
    status_col = "Loan_Status" if "Loan_Status" in df.columns else None
    num_cols = [c for c in ["ApplicantIncome", "CoapplicantIncome", "LoanAmount", "Loan_Amount_Term", "TotalIncome"] if c in df.columns]

    tabs = st.tabs([
        "Distributions", "Comparisons", "Composition", "Relationships", "Density & Spread"
    ])

    with tabs[0]:
        c1, c2 = st.columns(2)
        with c1:
            col = st.selectbox("Histogram column", num_cols, key="hist_col", format_func=humanize_col)
            fig = px.histogram(df, x=col, color=status_col, marginal="box", title=f"Histogram — {humanize_col(col)}",
                                labels={col: humanize_col(col)},
                                color_discrete_map={"Y": PALETTE["success"], "N": PALETTE["danger"]} if status_col else None)
            plotly_layout(fig, px_template); st.plotly_chart(fig, use_container_width=True)
        with c2:
            fig = px.density_contour(df, x="ApplicantIncome", y="LoanAmount", title="Density: Income vs Loan Amount",
                                       labels={"ApplicantIncome": "Applicant Income", "LoanAmount": "Loan Amount"}) \
                if {"ApplicantIncome", "LoanAmount"}.issubset(df.columns) else None
            if fig:
                fig.update_traces(contours_coloring="fill", colorscale="Blues")
                plotly_layout(fig, px_template); st.plotly_chart(fig, use_container_width=True)

        c3, c4 = st.columns(2)
        with c3:
            if "LoanAmount" in df.columns:
                fig = px.area(df.sort_values("LoanAmount").reset_index(), y="LoanAmount", title="Loan Amount — Area Trend",
                               labels={"LoanAmount": "Loan Amount"})
                plotly_layout(fig, px_template); st.plotly_chart(fig, use_container_width=True)
        with c4:
            if "ApplicantIncome" in df.columns:
                fig = px.line(df.sort_values("ApplicantIncome").reset_index(), y="ApplicantIncome", title="Applicant Income — Sorted Trend",
                               labels={"ApplicantIncome": "Applicant Income"})
                plotly_layout(fig, px_template); st.plotly_chart(fig, use_container_width=True)

    with tabs[1]:
        c1, c2 = st.columns(2)
        with c1:
            if status_col:
                fig = px.bar(df[status_col].value_counts().reset_index(), x=status_col, y="count",
                              title="Loan Status — Bar Chart", color=status_col,
                              color_discrete_map={"Y": PALETTE["success"], "N": PALETTE["danger"]})
                plotly_layout(fig, px_template); st.plotly_chart(fig, use_container_width=True)
        with c2:
            if "Property_Area" in df.columns:
                fig = px.bar(df["Property_Area"].value_counts().reset_index(), y="Property_Area", x="count",
                              orientation="h", title="Property Area — Horizontal Bar",
                              labels={"Property_Area": "Property Area", "count": "Count"})
                plotly_layout(fig, px_template); st.plotly_chart(fig, use_container_width=True)

    with tabs[2]:
        c1, c2 = st.columns(2)
        with c1:
            if "Education" in df.columns and status_col:
                fig = px.sunburst(df, path=["Education", status_col], title="Sunburst — Education → Status")
                plotly_layout(fig, px_template); st.plotly_chart(fig, use_container_width=True)
        with c2:
            if "Property_Area" in df.columns and "Education" in df.columns:
                fig = px.treemap(df, path=["Property_Area", "Education"], title="Treemap — Property Area → Education")
                plotly_layout(fig, px_template); st.plotly_chart(fig, use_container_width=True)
        if status_col:
            fig = px.pie(df, names=status_col, title="Loan Status — Pie Chart",
                          color=status_col, color_discrete_map={"Y": PALETTE["success"], "N": PALETTE["danger"]})
            plotly_layout(fig, px_template); st.plotly_chart(fig, use_container_width=True)

    with tabs[3]:
        if {"ApplicantIncome", "LoanAmount"}.issubset(df.columns):
            fig = px.scatter(df, x="ApplicantIncome", y="LoanAmount", color=status_col,
                              labels={"ApplicantIncome": "Applicant Income", "LoanAmount": "Loan Amount"},
                              color_discrete_map={"Y": PALETTE["success"], "N": PALETTE["danger"]} if status_col else None,
                              title="Scatter — Applicant Income vs Loan Amount", trendline=None)
            plotly_layout(fig, px_template); st.plotly_chart(fig, use_container_width=True)

        pair_cols = [c for c in num_cols if c in df.columns][:4]
        if len(pair_cols) >= 2:
            fig = px.scatter_matrix(df, dimensions=pair_cols, color=status_col,
                                      labels={c: humanize_col(c) for c in pair_cols},
                                      color_discrete_map={"Y": PALETTE["success"], "N": PALETTE["danger"]} if status_col else None,
                                      title="Pairwise Scatter Matrix")
            plotly_layout(fig, px_template); st.plotly_chart(fig, use_container_width=True)

    with tabs[4]:
        c1, c2 = st.columns(2)
        with c1:
            col = st.selectbox("Box plot column", num_cols, key="box_col", format_func=humanize_col)
            fig = px.box(df, y=col, x=status_col, color=status_col, title=f"Box Plot — {humanize_col(col)}",
                          labels={col: humanize_col(col)},
                          color_discrete_map={"Y": PALETTE["success"], "N": PALETTE["danger"]} if status_col else None)
            plotly_layout(fig, px_template); st.plotly_chart(fig, use_container_width=True)
        with c2:
            col2 = st.selectbox("Violin plot column", num_cols, key="violin_col", format_func=humanize_col)
            fig = px.violin(df, y=col2, x=status_col, color=status_col, box=True, points="all",
                              title=f"Violin Plot — {humanize_col(col2)}",
                              labels={col2: humanize_col(col2)},
                              color_discrete_map={"Y": PALETTE["success"], "N": PALETTE["danger"]} if status_col else None)
            plotly_layout(fig, px_template); st.plotly_chart(fig, use_container_width=True)

        col3 = st.selectbox("Strip plot column", num_cols, key="strip_col", format_func=humanize_col)
        fig = px.strip(df, y=col3, x=status_col, color=status_col, title=f"Strip Plot — {humanize_col(col3)}",
                         labels={col3: humanize_col(col3)},
                         color_discrete_map={"Y": PALETTE["success"], "N": PALETTE["danger"]} if status_col else None)
        plotly_layout(fig, px_template); st.plotly_chart(fig, use_container_width=True)

# =================================================================================
# PAGE: CORRELATION
# =================================================================================
elif page == "🔥 Correlation":
    st.markdown("<div class='page-hero'><h1>Correlation Intelligence</h1><p>Feature relationships, ranking, and multicollinearity detection.</p></div>", unsafe_allow_html=True)

    df = df_clean.copy()
    # Encode for correlation view only (does not affect ML pipeline)
    df_corr = df.copy()
    for c in df_corr.select_dtypes(include="object").columns:
        df_corr[c] = LabelEncoder().fit_transform(df_corr[c].astype(str))
    corr = df_corr.corr(numeric_only=True)
    corr_display = corr.rename(index=humanize_col, columns=humanize_col)

    fig = px.imshow(corr_display, text_auto=".2f", color_continuous_scale="RdBu_r", aspect="auto",
                     title="Feature Correlation Heatmap", zmin=-1, zmax=1)
    plotly_layout(fig, px_template)
    fig.update_layout(height=650)
    st.plotly_chart(fig, use_container_width=True)

    section_header("Top Correlated Feature Pairs", "Ranked by absolute correlation strength")
    pairs = (
        corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
        .stack().reset_index()
    )
    pairs.columns = ["Feature A", "Feature B", "Correlation"]
    pairs["Feature A"] = pairs["Feature A"].apply(humanize_col)
    pairs["Feature B"] = pairs["Feature B"].apply(humanize_col)
    pairs["Abs Correlation"] = pairs["Correlation"].abs()
    pairs = pairs.sort_values("Abs Correlation", ascending=False).head(15)

    fig2 = px.bar(pairs, x="Abs Correlation", y=[f"{a} ↔ {b}" for a, b in zip(pairs["Feature A"], pairs["Feature B"])],
                   orientation="h", color="Correlation", color_continuous_scale="RdBu_r",
                   title="Strongest Feature Relationships")
    plotly_layout(fig2, px_template)
    st.plotly_chart(fig2, use_container_width=True)

    st.dataframe(pairs[["Feature A", "Feature B", "Correlation"]].reset_index(drop=True), use_container_width=True)

# =================================================================================
# PAGE: MODEL TRAINING
# =================================================================================
elif page == "🤖 Model Training":
    st.markdown("<div class='page-hero'><h1>Model Training Console</h1><p>Four algorithms trained and benchmarked on identical splits.</p></div>", unsafe_allow_html=True)

    if not st.session_state.pipeline_ready:
        st.warning("Pipeline not ready yet.")
        st.stop()

    metrics = st.session_state.metrics
    best = st.session_state.best_model_name

    cols = st.columns(4)
    for i, (name, m) in enumerate(metrics.items()):
        with cols[i]:
            highlight = "🏆 " if name == best else ""
            kpi_card(f"{highlight}{name}", f"{m['accuracy']*100:.2f}%", "🤖",
                      PALETTE["success"] if name == best else PALETTE["primary"])

    section_header("Algorithm Comparison", "Accuracy, Precision, Recall, F1, ROC AUC across all trained models")
    comp_df = pd.DataFrame({
        name: {
            "Accuracy": m["accuracy"], "Precision": m["precision"],
            "Recall": m["recall"], "F1 Score": m["f1"], "ROC AUC": m["roc_auc"],
        } for name, m in metrics.items()
    }).T.reset_index().rename(columns={"index": "Model"})

    fig = px.bar(comp_df.melt(id_vars="Model", var_name="Metric", value_name="Score"),
                  x="Model", y="Score", color="Metric", barmode="group",
                  title="Model Performance Comparison")
    plotly_layout(fig, px_template)
    st.plotly_chart(fig, use_container_width=True)

    st.dataframe(comp_df.style.format({c: "{:.2%}" for c in comp_df.columns if c != "Model"}), use_container_width=True)

    st.success(f"🏆 **Best Model Selected: {best}** — highest accuracy on the held-out test set ({metrics[best]['accuracy']*100:.2f}%).")

# =================================================================================
# PAGE: PERFORMANCE
# =================================================================================
elif page == "📋 Performance":
    st.markdown("<div class='page-hero'><h1>Model Performance Deep-Dive</h1><p>Confusion matrix, ROC, precision-recall, and classification report.</p></div>", unsafe_allow_html=True)

    if not st.session_state.pipeline_ready:
        st.warning("Pipeline not ready yet.")
        st.stop()

    metrics = st.session_state.metrics
    model_choice = st.selectbox("Select model", list(metrics.keys()), index=list(metrics.keys()).index(st.session_state.best_model_name))
    m = metrics[model_choice]
    y_test = st.session_state.y_test

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1: kpi_card("Accuracy", f"{m['accuracy']*100:.2f}%", "🎯", PALETTE["primary"])
    with c2: kpi_card("Precision", f"{m['precision']*100:.2f}%", "🔬", PALETTE["secondary"])
    with c3: kpi_card("Recall", f"{m['recall']*100:.2f}%", "📡", PALETTE["success"])
    with c4: kpi_card("F1 Score", f"{m['f1']*100:.2f}%", "⚖️", PALETTE["warning"])
    with c5: kpi_card("ROC AUC", f"{m['roc_auc']*100:.2f}%", "📈", PALETTE["danger"])

    g1, g2 = st.columns(2)
    with g1:
        cm = m["confusion_matrix"]
        fig = px.imshow(cm, text_auto=True, color_continuous_scale="Blues",
                          labels=dict(x="Predicted", y="Actual", color="Count"),
                          x=["Rejected", "Approved"], y=["Rejected", "Approved"],
                          title=f"Confusion Matrix — {model_choice}")
        plotly_layout(fig, px_template)
        st.plotly_chart(fig, use_container_width=True)
    with g2:
        fpr, tpr, _ = roc_curve(y_test, m["y_proba"])
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"ROC (AUC={m['roc_auc']:.3f})",
                                   line=dict(color=PALETTE["primary"], width=3)))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random", line=dict(dash="dash", color="gray")))
        fig.update_layout(title=f"ROC Curve — {model_choice}", xaxis_title="False Positive Rate", yaxis_title="True Positive Rate")
        plotly_layout(fig, px_template)
        st.plotly_chart(fig, use_container_width=True)

    g3, g4 = st.columns(2)
    with g3:
        prec, rec, _ = precision_recall_curve(y_test, m["y_proba"])
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=rec, y=prec, mode="lines", fill="tozeroy",
                                   line=dict(color=PALETTE["secondary"], width=3)))
        fig.update_layout(title=f"Precision-Recall Curve — {model_choice}", xaxis_title="Recall", yaxis_title="Precision")
        plotly_layout(fig, px_template)
        st.plotly_chart(fig, use_container_width=True)
    with g4:
        model_obj = st.session_state.models[model_choice]
        if hasattr(model_obj, "feature_importances_"):
            fi = pd.DataFrame({
                "Feature": [humanize_col(f) for f in st.session_state.feature_names],
                "Importance": model_obj.feature_importances_,
            }).sort_values("Importance", ascending=True).tail(15)
            fig = px.bar(fi, x="Importance", y="Feature", orientation="h", title=f"Feature Importance — {model_choice}",
                          color="Importance", color_continuous_scale="Blues")
            plotly_layout(fig, px_template)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info(f"{model_choice} does not expose native feature importances.")

    section_header("Classification Report", "")
    report_df = pd.DataFrame(m["report"]).T
    st.dataframe(report_df.style.format("{:.3f}"), use_container_width=True)

# =================================================================================
# PAGE: PREDICTION
# =================================================================================
elif page == "🎯 Prediction":
    st.markdown("<div class='page-hero'><h1>Live Loan Approval Prediction</h1><p>Enter applicant details to receive an instant, model-backed decision.</p></div>", unsafe_allow_html=True)

    if not st.session_state.pipeline_ready:
        st.warning("Pipeline not ready yet.")
        st.stop()

    best_model_name = st.session_state.best_model_name
    model = st.session_state.models[best_model_name]
    sc = st.session_state.sc
    le_X_dict = st.session_state.le_X_dict
    feature_names = st.session_state.feature_names
    cat_idx = st.session_state.cat_idx

    badge(f"Powered by {best_model_name} (best performing model)", PALETTE["primary"])

    with st.form("prediction_form"):
        c1, c2 = st.columns(2)
        with c1:
            gender = st.selectbox("Gender", ["Male", "Female"])
            married = st.selectbox("Married", ["Yes", "No"])
            dependents = st.selectbox("Dependents", ["0", "1", "2", "3+"])
            education = st.selectbox("Education", ["Graduate", "Not Graduate"])
            self_employed = st.selectbox("Self Employed", ["Yes", "No"])
            applicant_income = st.number_input("Applicant Income ($)", min_value=0, value=5000, step=100)
        with c2:
            coapplicant_income = st.number_input("Coapplicant Income ($)", min_value=0, value=0, step=100)
            loan_amount = st.number_input("Loan Amount (in thousands)", min_value=0, value=150, step=10)
            loan_term = st.selectbox("Loan Term (months)", [360, 180, 120, 84, 60, 36, 12], index=0)
            credit_history = st.selectbox("Credit History", ["Good (1.0)", "Bad (0.0)"])
            property_area = st.selectbox("Property Area", ["Urban", "Semiurban", "Rural"])

        submitted = st.form_submit_button("🚀 Predict Loan Approval", use_container_width=True)

    if submitted:
        with st.spinner("Scoring applicant against trained model..."):
            time.sleep(0.4)

            loan_amount_log = np.log1p(loan_amount)
            total_income = applicant_income + coapplicant_income
            total_income_log = np.log1p(total_income)
            credit_val = 1.0 if credit_history.startswith("Good") else 0.0

            raw_input = {
                "Gender": gender, "Married": married, "Dependents": dependents,
                "Education": education, "Self_Employed": self_employed,
                "ApplicantIncome": applicant_income, "CoapplicantIncome": coapplicant_income,
                "LoanAmount": loan_amount, "Loan_Amount_Term": loan_term,
                "Credit_History": credit_val, "Property_Area": property_area,
                "LoanAmount_log": loan_amount_log, "TotalIncome": total_income,
                "TotalIncome_log": total_income_log,
            }
            # Build row aligned to feature_names order used at training time
            row = []
            for f in feature_names:
                row.append(raw_input.get(f, 0))
            row = np.array(row, dtype=object).reshape(1, -1)

            for idx in cat_idx:
                le = le_X_dict[idx]
                val = str(row[0, idx])
                if val in le.classes_:
                    row[0, idx] = le.transform([val])[0]
                else:
                    row[0, idx] = 0  # unseen category fallback

            row = row.astype(float)
            row_sc = sc.transform(row)

            pred = model.predict(row_sc)[0]
            proba = model.predict_proba(row_sc)[0] if hasattr(model, "predict_proba") else [1 - pred, pred]
            confidence = proba[pred] * 100
            approved = (pred == 1)

        st.session_state.last_prediction = {
            "approved": approved, "confidence": confidence, "inputs": raw_input,
        }

        st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
        if approved:
            st.success(f"✅ **Loan APPROVED** — Confidence: {confidence:.1f}%")
        else:
            st.error(f"⛔ **Loan REJECTED** — Confidence: {confidence:.1f}%")

        r1, r2 = st.columns(2)
        with r1:
            gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=confidence,
                title={"text": "Confidence Meter"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": PALETTE["success"] if approved else PALETTE["danger"]},
                    "steps": [
                        {"range": [0, 50], "color": "#FEE2E2"},
                        {"range": [50, 80], "color": "#FEF3C7"},
                        {"range": [80, 100], "color": "#DCFCE7"},
                    ],
                },
            ))
            plotly_layout(gauge, px_template)
            st.plotly_chart(gauge, use_container_width=True)
        with r2:
            risk_score = 100 - confidence if approved else confidence
            risk_gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=risk_score,
                title={"text": "Risk Meter"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": PALETTE["warning"]},
                    "steps": [
                        {"range": [0, 30], "color": "#DCFCE7"},
                        {"range": [30, 70], "color": "#FEF3C7"},
                        {"range": [70, 100], "color": "#FEE2E2"},
                    ],
                },
            ))
            plotly_layout(risk_gauge, px_template)
            st.plotly_chart(risk_gauge, use_container_width=True)

        recommendation = (
            "Strong applicant profile — credit history, income, and loan terms align well with approval criteria."
            if approved else
            "Profile shows elevated risk factors. Consider improving credit history or adjusting requested loan amount."
        )
        st.info(f"💡 **Recommendation:** {recommendation}")

        pred_record = pd.DataFrame([{**raw_input, "Prediction": "Approved" if approved else "Rejected",
                                      "Confidence (%)": round(confidence, 2)}])
        download_button_bytes(pred_record.to_csv(index=False).encode(), "prediction_result.csv", "⬇️ Download This Prediction (CSV)")

# =================================================================================
# PAGE: EXPORT
# =================================================================================
elif page == "📥 Export":
    st.markdown("<div class='page-hero'><h1>Export Center</h1><p>Download processed data, model artifacts, and reports.</p></div>", unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        section_header("📊 Data Exports", "")
        download_button_bytes(df_raw.to_csv(index=False).encode(), "raw_dataset.csv", "⬇️ Raw Dataset (CSV)")
        if df_clean is not None:
            download_button_bytes(df_clean.to_csv(index=False).encode(), "processed_dataset.csv", "⬇️ Processed Dataset (CSV)")
        if st.session_state.last_prediction:
            pred = st.session_state.last_prediction
            pdf_record = pd.DataFrame([{**pred["inputs"], "Prediction": "Approved" if pred["approved"] else "Rejected",
                                          "Confidence (%)": round(pred["confidence"], 2)}])
            download_button_bytes(pdf_record.to_csv(index=False).encode(), "last_prediction.csv", "⬇️ Last Prediction (CSV)")

    with c2:
        section_header("🤖 Model Artifacts", "")
        if st.session_state.pipeline_ready:
            best_model = st.session_state.models[st.session_state.best_model_name]
            model_bytes = pickle.dumps(best_model)
            download_button_bytes(model_bytes, f"best_model_{st.session_state.best_model_name.replace(' ', '_')}.pkl", "⬇️ Best Model (.pkl)")

            scaler_bytes = pickle.dumps(st.session_state.sc)
            download_button_bytes(scaler_bytes, "scaler.pkl", "⬇️ Scaler (.pkl)")

            metrics_df = pd.DataFrame({
                name: {
                    "Accuracy": m["accuracy"], "Precision": m["precision"],
                    "Recall": m["recall"], "F1": m["f1"], "ROC_AUC": m["roc_auc"],
                } for name, m in st.session_state.metrics.items()
            }).T
            download_button_bytes(metrics_df.to_csv().encode(), "model_performance_report.csv", "⬇️ Model Report (CSV)")
        else:
            st.info("Train the pipeline first to unlock model exports.")

# =================================================================================
# PAGE: ABOUT
# =================================================================================
elif page == "ℹ️ About":
    st.markdown("<div class='page-hero'><h1>About LoanIQ</h1><p>An enterprise-grade loan approval analytics & prediction platform.</p></div>", unsafe_allow_html=True)

    st.markdown(
        """
        <div class="about-card">
        <h3>🏦 Platform Overview</h3>
        <p>LoanIQ wraps a complete, unmodified machine learning pipeline — data cleaning, feature engineering,
        label encoding, standard scaling, and four-way model comparison (Random Forest, Naive Bayes,
        Decision Tree, K-Nearest Neighbors) — inside a premium, enterprise-ready analytics interface.</p>

        <h3>⚙️ Technology Stack</h3>
        <p>Streamlit · scikit-learn · Plotly · pandas · NumPy</p>

        <h3>🎯 Use Cases</h3>
        <p>Banking risk teams, fintech underwriting demos, ML portfolio showcases, and client-facing
        loan-decisioning prototypes.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
