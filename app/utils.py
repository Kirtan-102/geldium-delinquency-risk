"""Shared helpers for the Streamlit dashboard."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from geldium import config  # noqa: E402
from geldium.data_loader import load_clean, load_raw  # noqa: E402
from geldium.features import FeatureEngineer, add_age_band  # noqa: E402
from geldium.predict import load_model  # noqa: E402
from geldium.training import artifacts_exist, load_metadata, load_table, run_training  # noqa: E402

COLORS = {"delinquent": "#C0392B", "ok": "#2E86AB", "neutral": "#7F8C8D", "accent": "#E67E22"}
TIER_COLORS = {"Low": "#2E8B57", "Medium": "#E6A23C", "High": "#C0392B"}


def page_setup(title: str, icon: str = "📊") -> None:
    st.set_page_config(page_title=f"{title} | Geldium Risk", page_icon=icon, layout="wide")
    sidebar()


def sidebar() -> None:
    with st.sidebar:
        st.markdown("### Geldium Delinquency Risk")
        st.caption("Tata iQ × Geldium Finance")
        if artifacts_exist():
            m = load_metadata()
            st.caption(f"Model trained {m['trained_at_utc'][:16].replace('T', ' ')} UTC")
            st.caption(f"Validation gate: **{m['gate']['status']}**")
        if st.button("Retrain model", help="Re-runs the full training pipeline (~20 s)"):
            with st.spinner("Training..."):
                run_training(verbose=False)
            st.cache_data.clear()
            st.cache_resource.clear()
            st.rerun()


def ensure_artifacts() -> dict:
    """Train on first run so the dashboard works straight after unzipping."""
    if not artifacts_exist():
        with st.spinner("First run: training the model (about 20 seconds)..."):
            run_training(verbose=False)
        st.cache_data.clear()
        st.cache_resource.clear()
    return load_metadata()


@st.cache_data(show_spinner=False)
def get_raw() -> pd.DataFrame:
    return load_raw()


@st.cache_data(show_spinner=False)
def get_clean() -> pd.DataFrame:
    """Cleaned data with Age_Band and engineered payment features (for exploration)."""
    df = add_age_band(load_clean())
    return FeatureEngineer().fit_transform(df)


@st.cache_resource(show_spinner=False)
def get_model(_mtime: float) -> dict:
    return load_model()


def model_artifact() -> dict:
    ensure_artifacts()
    return get_model(config.MODEL_PATH.stat().st_mtime)


def table(name: str) -> pd.DataFrame:
    return load_table(name)


def gate_banner(meta: dict) -> None:
    g = meta["gate"]
    text = f"**Validation gate: {g['status']}**  ·  CV AUC {g['cv_auc_mean']:.2f}  ·  test AUC {g['test_auc']:.2f}  \n{g['message']}"
    {"FAIL": st.error, "REVIEW": st.warning, "PASS": st.success}[g["status"]](text)


def pct(x: float, digits: int = 1) -> str:
    return f"{x * 100:.{digits}f}%"
