"""
Page 7: Sprint 4 – Data Quality & Statistical Validation
Smart Exam Monitoring & Integrity Analytics Platform - Team 4
14-point data quality audit, Chi-Square goodness-of-fit test,
out-of-order timestamp detection, correlation matrix, descriptive statistics.
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np
import plotly.express as px
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.data_loader import get_session_platform_data
from src.preprocessing import audit_data_quality
from src.statistical_validation import (
    validate_event_distributions,
    check_missing_duplicate_events,
    detect_out_of_order_timestamps,
    validate_numerical_metrics,
    evaluate_test_datasets,
    generate_data_quality_score,
    compute_descriptive_statistics,
    compute_correlation_analysis,
)
from src.outlier_detection import build_outlier_feature_matrix
from src.stitch_ui import (
    inject_stitch_theme_css,
    render_stitch_14pt_audit_matrix,
    render_stitch_gof_charts,
    render_stitch_hero,
    style_stitch_plotly,
)

st.set_page_config(page_title="Data Quality & Stats | ExamGuard", page_icon="🛡️", layout="wide")
inject_stitch_theme_css()
apply_dark_theme = style_stitch_plotly

render_stitch_hero(
    kicker="MODULE 07 // 14-POINT QUALITY & VALIDATION",
    title="Sprint 4: 14-Point Data Quality Audit & Statistical Validation",
    subtitle="Automated completeness checks, grouped 14-point audit matrix, Chi-Square goodness-of-fit, and correlation analysis.",
    right_badges=[("14-Point Audit", "st-pill-live"), ("Chi-Square Verified", "st-pill-cyan")],
)

raw_data, pipeline_data, _ = get_session_platform_data(st.session_state)
candidates = pipeline_data["candidates"]
sessions = pipeline_data["sessions"]
events = pipeline_data["events"]
scores = pipeline_data["scores"]
risk = pipeline_data["risk"]

# 1. High-Level Data Quality Score
dq_score_res = generate_data_quality_score(events, sessions, scores, candidates)

k1, k2, k3, k4, k5 = st.columns(5)
with k1:
    st.markdown(f"""<div class="kpi-card"><div class="kpi-title">Overall Quality Score</div>
    <div class="kpi-value" style="color:#10b981;">{dq_score_res['overall_score']}%</div>
    <div class="kpi-delta" style="color:#10b981;">● Weighted Health</div></div>""", unsafe_allow_html=True)
with k2:
    st.markdown(f"""<div class="kpi-card"><div class="kpi-title">Completeness</div>
    <div class="kpi-value">{dq_score_res['completeness_score']}%</div>
    <div class="kpi-delta" style="color:#6366f1;">● Null Free Rate</div></div>""", unsafe_allow_html=True)
with k3:
    st.markdown(f"""<div class="kpi-card"><div class="kpi-title">Consistency</div>
    <div class="kpi-value">{dq_score_res['consistency_score']}%</div>
    <div class="kpi-delta" style="color:#8b5cf6;">● Foreign Keys Valid</div></div>""", unsafe_allow_html=True)
with k4:
    st.markdown(f"""<div class="kpi-card"><div class="kpi-title">Accuracy</div>
    <div class="kpi-value">{dq_score_res['accuracy_score']}%</div>
    <div class="kpi-delta" style="color:#10b981;">● Domain Constraints</div></div>""", unsafe_allow_html=True)
with k5:
    st.markdown(f"""<div class="kpi-card"><div class="kpi-title">Uniqueness</div>
    <div class="kpi-value">{dq_score_res['uniqueness_score']}%</div>
    <div class="kpi-delta" style="color:#10b981;">● No Duplicates</div></div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# 2. 14-Point Systematic Quality Audit Matrix (Grouped Cards)
st.markdown("**14-Point Systematic Audit Matrix**")
dq_audit = pipeline_data.get("data_quality_report", {})
if dq_audit:
    checks_df = dq_audit.get("checks_table", pd.DataFrame())
    render_stitch_14pt_audit_matrix(checks_df)

# 3. Statistical Event Distribution Validation (Chi-Square Goodness-of-Fit + Residuals) & Chronology
chi_res = render_stitch_gof_charts(events)
st.info(chi_res["interpretation"])

c1, c2 = st.columns(2)
with c1:
    st.markdown("**Distribution Table**")
    if not chi_res["distribution_table"].empty:
        st.dataframe(chi_res["distribution_table"], width="stretch", hide_index=True)

with c2:
    st.markdown("**Out-of-Order Timestamp & Numerical Validation**")
    ooo_df = detect_out_of_order_timestamps(events, sessions)
    if not ooo_df.empty:
        st.warning(f"Detected {len(ooo_df)} chronological timestamp violations.")
        st.dataframe(ooo_df, width="stretch", hide_index=True)
    else:
        st.success("Zero out-of-order timestamps detected. All events fall strictly within exam duration windows.")
    num_valid_df = validate_numerical_metrics(sessions, scores)
    st.dataframe(num_valid_df, width="stretch", hide_index=True)

# 4. Correlation Matrix & Descriptive Statistics
col_cr, col_ds = st.columns(2)

with col_cr:
    st.markdown("""<div class="content-card"><div class="content-card-title">Feature Correlation Heatmap</div>
    <div class="content-card-subtitle">Pearson correlation coefficients among numerical metrics</div>""", unsafe_allow_html=True)
    feat_matrix = build_outlier_feature_matrix(sessions, events, scores)
    corr_matrix = compute_correlation_analysis(feat_matrix)
    if not corr_matrix.empty:
        fig_heat = px.imshow(
            corr_matrix, text_auto=True, aspect="auto",
            color_continuous_scale="Viridis",
            labels=dict(color="Correlation")
        )
        apply_dark_theme(fig_heat, height=300)
        st.plotly_chart(fig_heat, width="stretch")
    st.markdown("</div>", unsafe_allow_html=True)

with col_ds:
    st.markdown("""<div class="content-card"><div class="content-card-title">Descriptive Statistics & Higher Moments</div>
    <div class="content-card-subtitle">Mean, Std Dev, Min/Max, Skewness, Kurtosis</div>""", unsafe_allow_html=True)
    desc_stats = compute_descriptive_statistics(sessions, events, scores)
    if not desc_stats["summary_table"].empty:
        st.dataframe(desc_stats["summary_table"], width="stretch", hide_index=True)
    st.markdown("</div>", unsafe_allow_html=True)

# 5. Independent Test Dataset Evaluation Benchmark
st.markdown("""<div class="content-card"><div class="content-card-title">Independent Synthetic Test Evaluation Benchmark</div>
<div class="content-card-subtitle">Precision, Recall, F1 against reproducible injected anomalies (seed=42)</div>""", unsafe_allow_html=True)
test_eval = evaluate_test_datasets(events, sessions)
tb1, tb2 = st.columns([1, 1.5])
with tb1:
    st.dataframe(test_eval["metrics_table"], width="stretch", hide_index=True)
with tb2:
    st.markdown(f"""
    - **True Positives (TP):** {test_eval['tp']} correctly identified anomalous exam sessions
    - **False Positives (FP):** {test_eval['fp']} nominal sessions flagged as anomalous
    - **False Negatives (FN):** {test_eval['fn']} anomalous sessions missed by detector
    - **True Negatives (TN):** {test_eval['tn']} nominal sessions correctly cleared
    """)
st.markdown("</div>", unsafe_allow_html=True)

