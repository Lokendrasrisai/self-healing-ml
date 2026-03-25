import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

from src.config import HEALTH_LOG_PATH, MODEL_REGISTRY_PATH, PRODUCTION_LOG_PATH, PRODUCTION_MODEL_PATH
from src.utils import load_json

st.set_page_config(page_title="Self-Healing ML", layout="wide")

st.title("Self-Healing ML")
st.subheader("Adaptive Drift Detection, Retraining, and Challenger Promotion Dashboard")

if not PRODUCTION_LOG_PATH.exists():
    st.warning("Run `python -m src.pipeline` first to generate the outputs.")
    st.stop()

production_log = pd.read_csv(PRODUCTION_LOG_PATH)
health_log = pd.read_csv(HEALTH_LOG_PATH)
registry = load_json(MODEL_REGISTRY_PATH, {"production_model": None, "versions": []})
active_artifact = joblib.load(PRODUCTION_MODEL_PATH)

col1, col2, col3, col4 = st.columns(4)
col1.metric("Active Production Model", registry.get("production_model", "N/A"))
col2.metric("Final Batch F1", f"{production_log['f1'].iloc[-1]:.4f}")
col3.metric("Retraining Events", int(production_log["retrain_required"].sum()))
col4.metric("Promotions", int((production_log["decision"] == "promote_challenger").sum()))

st.markdown("### Batch-by-Batch Health")
fig_f1 = px.line(production_log, x="batch_id", y="f1", markers=True, title="Production F1 Over Time")
st.plotly_chart(fig_f1, use_container_width=True)

fig_drift = px.bar(production_log, x="batch_id", y="drift_feature_count", color="decision", title="Detected Drifted Features per Batch")
st.plotly_chart(fig_drift, use_container_width=True)

left, right = st.columns([1.2, 1])
with left:
    st.markdown("### Production Decisions")
    st.dataframe(production_log, use_container_width=True)

with right:
    st.markdown("### Top Drifted Features")
    feature_summary = (
        health_log.groupby("feature", as_index=False)["drift_flag"]
        .sum()
        .sort_values("drift_flag", ascending=False)
    )
    st.dataframe(feature_summary, use_container_width=True)

st.markdown("### Current Production Model Snapshot")
st.json(
    {
        "version": active_artifact.get("version"),
        "metrics": active_artifact.get("metrics"),
        "training_rows": active_artifact.get("training_rows"),
        "registry_versions": len(registry.get("versions", [])),
    }
)
