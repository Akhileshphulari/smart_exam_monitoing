"""
Page 6: Sprint 4 – Suspicious Event Detection
Smart Exam Monitoring & Integrity Analytics Platform - Team 4
Identifies repeated tab switches, prolonged focus loss, repeated face absence,
and unusual event combinations. Presents findings as analytical risk indicators
requiring human review (never automated accusations).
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
from src.suspicious_detection import (
    detect_candidate_patterns,
    detect_suspicious_patterns,
)
from src.outlier_detection import (
    build_outlier_feature_matrix,
    detect_iqr_outliers,
    detect_zscore_outliers,
    explain_outliers,
)
from src.stitch_ui import (
    inject_stitch_theme_css,
    render_stitch_charter_banner,
    render_stitch_hero,
    render_stitch_outlier_workbench,
    render_stitch_pattern_cards,
    style_stitch_plotly,
)

st.set_page_config(page_title="Sprint 4 - Suspicious Event Detection | ExamGuard", page_icon="🚨", layout="wide")
inject_stitch_theme_css()
apply_dark_theme = style_stitch_plotly

render_stitch_hero(
    kicker="MODULE 04 // SPRINT 4 DETECTION ENGINE",
    title="Sprint 4: Vectorized Anomaly & Suspicious Pattern Detection",
    subtitle="Multi-vector behavioral pattern triggers, IQR/Z-Score dual-method outlier verification, and non-punitive session forensics.",
    right_badges=[("Vectorized Engine", "st-pill-live"), ("Human Review Only", "st-pill-cyan")],
)
render_stitch_charter_banner()

_, data, _ = get_session_platform_data(st.session_state)
sessions = data["sessions"]
events = data["events"]
scores = data["scores"]

# 1. Configurable Pattern Thresholds
with st.expander("⚙️ Configure Pattern Detection Sensitivity Thresholds", expanded=False):
    tc1, tc2, tc3 = st.columns(3)
    with tc1:
        tab_thresh = st.slider("Repeated Tab Switches Threshold", 1, 10, 3)
    with tc2:
        face_thresh = st.slider("Repeated Face Absence Threshold", 1, 10, 2)
    with tc3:
        focus_thresh = st.slider("Prolonged Focus Loss Threshold", 1, 10, 2)

patterns_df = detect_suspicious_patterns(events, sessions, tab_thresh, face_thresh, focus_thresh)

# 2. Stitch Pattern Cards & Review Priority Strip
high_prio = int((patterns_df["analytical_alert_priority"] == "High Priority Review").sum()) if not patterns_df.empty else 0
mod_prio = int((patterns_df["analytical_alert_priority"] == "Moderate Monitoring").sum()) if not patterns_df.empty else 0
combo_count = int(patterns_df["unusual_event_combination"].sum()) if not patterns_df.empty else 0
rep_tabs = int(patterns_df["repeated_tab_switches"].sum()) if not patterns_df.empty else 0
rep_face = int(patterns_df["repeated_face_absences"].sum()) if not patterns_df.empty else 0
rep_foc = int(patterns_df["repeated_focus_losses"].sum()) if not patterns_df.empty else 0

render_stitch_pattern_cards(
    [
        {
            "code": "PATTERN #1",
            "title": "Frequent Tab Switching",
            "description": "Repeated application or browser tab switching events.",
            "count": rep_tabs,
            "rule": f">= {tab_thresh} events",
            "accent": "#00d2ff",
        },
        {
            "code": "PATTERN #2",
            "title": "Repeated Camera Absence",
            "description": "Missing face intervals logged during active examination.",
            "count": rep_face,
            "rule": f">= {face_thresh} events",
            "accent": "#ef4444",
        },
        {
            "code": "PATTERN #3",
            "title": "Prolonged Focus Disruption",
            "description": "Repeated gaze drift or window focus-loss events.",
            "count": rep_foc,
            "rule": f">= {focus_thresh} events",
            "accent": "#f59e0b",
        },
        {
            "code": "PATTERN #4",
            "title": "Multi-Vector Concurrence",
            "description": "Simultaneous tab switching + camera/focus indicator overlap.",
            "count": combo_count,
            "rule": "Composite Trigger",
            "accent": "#10b981",
        },
    ]
)

p_c1, p_c2 = st.columns(2)
p_c1.metric("High Priority Review", high_prio)
p_c2.metric("Moderate Monitoring", mod_prio)

# 3. Session Patterns Table with Explanations
st.markdown("""<div class="content-card"><div class="content-card-title">Session-Level Suspicious Pattern Indicators</div>
<div class="content-card-subtitle">Transparent indicators with human review recommendations</div>""", unsafe_allow_html=True)

if not patterns_df.empty:
    display_cols = [
        "session_id", "candidate_id", "total_events", "tab_switches",
        "face_absences", "focus_losses", "analytical_alert_priority",
        "detected_indicators", "human_review_recommendation"
    ]
    st.dataframe(patterns_df[display_cols], width="stretch", hide_index=True, height=350)
st.markdown("</div>", unsafe_allow_html=True)

# 4. Outlier Detection Pipeline & Session Forensics Drawer (Step 3: IQR & Z-Score)
render_stitch_outlier_workbench(
    sessions=sessions,
    events=events,
    scores=scores,
    candidates=data.get("candidates", pd.DataFrame()),
    risk=data.get("risk", pd.DataFrame()),
    key_prefix="p6_outlier",
)

# 5. Candidate Pattern Aggregation
st.markdown("**Candidate-Level Event Aggregation**")
cand_patterns = detect_candidate_patterns(events)
if not cand_patterns.empty:
    st.dataframe(cand_patterns, width="stretch", hide_index=True, height=280)

