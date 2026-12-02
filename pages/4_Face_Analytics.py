"""
Page 4: Sprint 3 – Face Monitoring Analytics
Smart Exam Monitoring & Integrity Analytics Platform - Team 4
Analyzes existing face monitoring telemetry: presence/absence frequencies,
absence durations, lighting condition impacts, accuracy metrics with labeled ground truth,
confusion matrix, and model limitations report.
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.data_loader import get_session_platform_data
from src.face_analysis import (
    analyze_face_frequencies,
    analyze_absence_durations,
    compare_lighting_conditions,
    evaluate_face_detection_accuracy,
    generate_model_limitations_report,
)
from src.stitch_ui import (
    inject_stitch_theme_css,
    render_stitch_confusion_quadrants,
    render_stitch_dropout_quarantine_card,
    render_stitch_hero,
    style_stitch_plotly,
)

st.set_page_config(page_title="Sprint 3 - Face Monitoring | ExamGuard", page_icon="👤", layout="wide")
inject_stitch_theme_css()
apply_dark_theme = style_stitch_plotly

render_stitch_hero(
    kicker="MODULE 03 // SPRINT 3 BENCHMARK",
    title="Sprint 3: Face Monitoring & Benchmark Diagnostics",
    subtitle="Analyzes face monitoring telemetry, labeled ground-truth confusion matrix, and Ethical Rule 2.1 dropout quarantining.",
    right_badges=[("Seed 42 Benchmark", "st-pill-live")],
)

_, _face_pipeline, _ = get_session_platform_data(st.session_state)
ground_truth = _face_pipeline.get("face_ground_truth", pd.DataFrame())
events = _face_pipeline.get("events", pd.DataFrame())

# 1. Frequency Analysis & KPIs
freq_res = analyze_face_frequencies(events, ground_truth)
dur_res = analyze_absence_durations(events, ground_truth)

k1, k2, k3, k4, k5 = st.columns(5)
with k1:
    st.markdown(f"""<div class="kpi-card"><div class="kpi-title">Total Face Checks</div>
    <div class="kpi-value">{freq_res['total_checks']}</div>
    <div class="kpi-delta" style="color:#6366f1;">● Telemetry Samples</div></div>""", unsafe_allow_html=True)
with k2:
    st.markdown(f"""<div class="kpi-card"><div class="kpi-title">Face Present</div>
    <div class="kpi-value">{freq_res['face_present_count']}</div>
    <div class="kpi-delta" style="color:#10b981;">● {freq_res['face_present_pct']}% of checks</div></div>""", unsafe_allow_html=True)
with k3:
    st.markdown(f"""<div class="kpi-card"><div class="kpi-title">Face Absent</div>
    <div class="kpi-value">{freq_res['face_absent_count']}</div>
    <div class="kpi-delta" style="color:#ef4444;">● {freq_res['face_absent_pct']}% of checks</div></div>""", unsafe_allow_html=True)
with k4:
    st.markdown(f"""<div class="kpi-card"><div class="kpi-title">Detection Unavailable</div>
    <div class="kpi-value">{freq_res['detection_unavailable_count']}</div>
    <div class="kpi-delta" style="color:#f59e0b;">● {freq_res['detection_unavailable_pct']}% obscure</div></div>""", unsafe_allow_html=True)
with k5:
    st.markdown(f"""<div class="kpi-card"><div class="kpi-title">Avg Absence Time</div>
    <div class="kpi-value">{dur_res['mean_duration_seconds']:.1f}s</div>
    <div class="kpi-delta" style="color:#8b5cf6;">● Max: {dur_res['max_duration_seconds']:.0f}s</div></div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# 2. Charts: Detection Frequency Pie + Absence Timeline
c1, c2 = st.columns([1, 1.3])

with c1:
    st.markdown("""<div class="content-card"><div class="content-card-title">Detection Frequency Breakdown</div>
    <div class="content-card-subtitle">Distribution of face detection states</div>""", unsafe_allow_html=True)
    if not freq_res["frequency_table"].empty:
        fig_pie = px.pie(
            freq_res["frequency_table"], values="Count", names="State",
            color="State",
            color_discrete_map={
                "Face Present": "#10b981",
                "Face Absent": "#ef4444",
                "Detection Unavailable": "#f59e0b"
            },
            hole=0.5
        )
        apply_dark_theme(fig_pie, height=280)
        st.plotly_chart(fig_pie, width="stretch")
    st.markdown("</div>", unsafe_allow_html=True)

with c2:
    st.markdown("""<div class="content-card"><div class="content-card-title">Face Presence Timeline</div>
    <div class="content-card-subtitle">Chronological sequence of face verification states</div>""", unsafe_allow_html=True)
    if not ground_truth.empty and "timestamp" in ground_truth.columns:
        sample_gt = ground_truth.head(60).copy()
        sample_gt["timestamp"] = pd.to_datetime(sample_gt["timestamp"])
        fig_tl = px.scatter(
            sample_gt, x="timestamp", y="detected_state",
            color="detected_state",
            color_discrete_map={
                "face_present": "#10b981",
                "face_absent": "#ef4444",
                "detection_unavailable": "#f59e0b"
            },
            size=[10]*len(sample_gt),
            hover_data=["session_id", "confidence"]
        )
        apply_dark_theme(fig_tl, height=280)
        st.plotly_chart(fig_tl, width="stretch")
    else:
        st.info("Ground-truth timeline logs not available.")
    st.markdown("</div>", unsafe_allow_html=True)

# 3. Formal Ground-Truth Model Evaluation Metrics
st.markdown("""<div class="content-card"><div class="content-card-title">Ground-Truth Detection Accuracy & Error Rates</div>
<div class="content-card-subtitle">Rigorous statistical evaluation against labeled ground truth</div>""", unsafe_allow_html=True)

eval_res = evaluate_face_detection_accuracy(ground_truth)

if eval_res["reliable"]:
    c_cm, c_quar = st.columns([1.35, 1])
    with c_cm:
        st.markdown("**Ground-Truth Confusion Matrix & Error Rates**")
        render_stitch_confusion_quadrants(eval_res)
        with st.expander("Detailed Metric Breakdown", expanded=False):
            st.dataframe(eval_res["metrics_table"], width="stretch", hide_index=True)
    with c_quar:
        render_stitch_dropout_quarantine_card(ground_truth, dur_res)
else:
    st.warning(eval_res["message"])
    render_stitch_dropout_quarantine_card(ground_truth, dur_res)

st.markdown("</div>", unsafe_allow_html=True)

# 4. Lighting Condition Impact & Absence by Session
l1, l2 = st.columns(2)

with l1:
    st.markdown("""<div class="content-card"><div class="content-card-title">Detection Comparison Across Lighting Conditions</div>
    <div class="content-card-subtitle">Normal vs Low Light vs Overexposed evaluation</div>""", unsafe_allow_html=True)
    light_df = compare_lighting_conditions(ground_truth)
    if not light_df.empty:
        st.dataframe(light_df, width="stretch", hide_index=True)
    else:
        st.info("Lighting condition telemetry not available.")
    st.markdown("</div>", unsafe_allow_html=True)

with l2:
    st.markdown("""<div class="content-card"><div class="content-card-title">Face Absence Duration by Session</div>
    <div class="content-card-subtitle">Top sessions with accumulated camera absence</div>""", unsafe_allow_html=True)
    sess_abs = dur_res["session_absence_summary"]
    if not sess_abs.empty:
        st.dataframe(sess_abs.head(10), width="stretch", hide_index=True)
    else:
        st.info("No face absence sessions detected.")
    st.markdown("</div>", unsafe_allow_html=True)

# 5. Model Limitations Report
st.markdown("""<div class="content-card"><div class="content-card-title">Engineering Limitations & Technical Safeguards</div>
<div class="content-card-subtitle">Documented model boundaries, environmental constraints, and ethical safeguards</div>""", unsafe_allow_html=True)
lims = generate_model_limitations_report()
st.dataframe(lims["limitations_table"], width="stretch", hide_index=True)
st.markdown("</div>", unsafe_allow_html=True)

