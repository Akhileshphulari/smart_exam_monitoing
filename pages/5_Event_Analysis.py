"""
Page 5: Sprint 4 – Event Distribution Analysis
Smart Exam Monitoring & Integrity Analytics Platform - Team 4
Analyzes frequency of tab switch, focus lost, face absent, reconnection,
and normal activity. Severity classification and temporal patterns.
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
from src.event_analysis import (
    analyze_event_distributions,
    analyze_event_severities,
    analyze_hourly_patterns,
)
from src.stitch_ui import inject_stitch_theme_css, render_stitch_hero, style_stitch_plotly

st.set_page_config(page_title="Sprint 4 - Event Analysis | ExamGuard", page_icon="📡", layout="wide")
inject_stitch_theme_css()
apply_dark_theme = style_stitch_plotly

render_stitch_hero(
    kicker="MODULE 04 // SPRINT 4 TELEMETRY",
    title="Sprint 4: Event Distribution Analysis",
    subtitle="Frequency of Tab Switches, Focus Losses, Face Absences, Reconnections, and Severity Breakdown",
    right_badges=[("Normalized Taxonomy", "st-pill-cyan")],
)

_, _ev_pipeline, _ = get_session_platform_data(st.session_state)
events = _ev_pipeline["events"]

# 1. Event Distribution Analysis
dist_res = analyze_event_distributions(events)
sp_counts = dist_res["specific_counts"]

k1, k2, k3, k4, k5 = st.columns(5)
with k1:
    st.markdown(f"""<div class="kpi-card"><div class="kpi-title">Normal Activity</div>
    <div class="kpi-value">{sp_counts.get('normal_activity', 0)}</div>
    <div class="kpi-delta" style="color:#10b981;">● Baseline Presence</div></div>""", unsafe_allow_html=True)
with k2:
    st.markdown(f"""<div class="kpi-card"><div class="kpi-title">Tab Switches</div>
    <div class="kpi-value">{sp_counts.get('tab_switch', 0)}</div>
    <div class="kpi-delta" style="color:#f59e0b;">● App Switching</div></div>""", unsafe_allow_html=True)
with k3:
    st.markdown(f"""<div class="kpi-card"><div class="kpi-title">Focus Losses</div>
    <div class="kpi-value">{sp_counts.get('focus_lost', 0)}</div>
    <div class="kpi-delta" style="color:#f59e0b;">● Attention Drops</div></div>""", unsafe_allow_html=True)
with k4:
    st.markdown(f"""<div class="kpi-card"><div class="kpi-title">Face Absences</div>
    <div class="kpi-value">{sp_counts.get('face_absent', 0)}</div>
    <div class="kpi-delta" style="color:#ef4444;">● Out of Frame</div></div>""", unsafe_allow_html=True)
with k5:
    st.markdown(f"""<div class="kpi-card"><div class="kpi-title">Reconnections</div>
    <div class="kpi-value">{sp_counts.get('reconnect', 0)}</div>
    <div class="kpi-delta" style="color:#6366f1;">● Network Resumes</div></div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# 2. Charts: Raw Frequency & Specific Categories
c1, c2 = st.columns(2)

with c1:
    st.markdown("""<div class="content-card"><div class="content-card-title">Event Category Breakdown</div>
    <div class="content-card-subtitle">Volume and percentage across all monitoring vectors</div>""", unsafe_allow_html=True)
    if not dist_res["frequency_table"].empty:
        fig_bar = px.bar(
            dist_res["frequency_table"], x="event_type", y="count",
            color="event_type", text="percentage",
            color_discrete_sequence=px.colors.qualitative.Safe
        )
        fig_bar.update_traces(texttemplate="%{text}%", textposition="outside")
        fig_bar.update_layout(showlegend=False, xaxis_title="Event Type", yaxis_title="Occurrences")
        apply_dark_theme(fig_bar, height=290)
        st.plotly_chart(fig_bar, width="stretch")
    st.markdown("</div>", unsafe_allow_html=True)

with c2:
    st.markdown("""<div class="content-card"><div class="content-card-title">Severity Level Distribution</div>
    <div class="content-card-subtitle">Tier 0 (Normal) vs Tier 1 (Warning) vs Tier 2 (Critical)</div>""", unsafe_allow_html=True)
    sev_df = analyze_event_severities(events)
    if not sev_df.empty:
        fig_pie = px.pie(
            sev_df, values="count", names="severity_label",
            color="severity_label",
            color_discrete_map={
                "Normal (Tier 0)": "#10b981",
                "Warning (Tier 1)": "#f59e0b",
                "Critical (Tier 2)": "#ef4444"
            },
            hole=0.5
        )
        apply_dark_theme(fig_pie, height=290)
        st.plotly_chart(fig_pie, width="stretch")
    st.markdown("</div>", unsafe_allow_html=True)

# 3. Detailed Summary Table & Hourly Patterns
t1, t2 = st.columns([1.3, 1])

with t1:
    st.markdown("""<div class="content-card"><div class="content-card-title">Target Event Frequency Audit Table</div>
    <div class="content-card-subtitle">Mapped directly to requirement specifications</div>""", unsafe_allow_html=True)
    if "specific_summary_df" in dist_res:
        st.dataframe(dist_res["specific_summary_df"], width="stretch", hide_index=True)
    st.markdown("</div>", unsafe_allow_html=True)

with t2:
    st.markdown("""<div class="content-card"><div class="content-card-title">Hourly Pattern Breakdown</div>
    <div class="content-card-subtitle">Distribution of telemetry by examination hour</div>""", unsafe_allow_html=True)
    hourly_df = analyze_hourly_patterns(events)
    if not hourly_df.empty:
        st.dataframe(hourly_df, width="stretch", hide_index=True)
    else:
        st.info("No temporal patterns found.")
    st.markdown("</div>", unsafe_allow_html=True)

