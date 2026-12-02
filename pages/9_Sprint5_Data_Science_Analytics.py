"""
Sprint 5 – Team 4: Data Science Analytics Platform
Smart Exam Monitoring & Integrity Analytics Platform

Modules Implemented:
1. Score Distribution Analysis (Histogram, Box plot, Risk breakdown, Summary table)
2. Weight Sensitivity Analysis (Interactive weights, Score diffs, Category shifts, Sensitivity charts)
3. Threshold Sensitivity Analysis (Interactive low/medium/high thresholds, Sweep curves, Candidate aggregation)
4. Scenario Comparison (6 Standardized synthetic examination scenarios A–F, Provenance tagging)
5. Bias and Misleading Proxy Analysis (Quantified proxy risks, Debiasing recommendations, Non-misconduct rule)
6. Calibration Recommendations (Weight, Threshold, Distribution, Scenario, Stability methods)
7. Validation Metrics (Empirical CV ground-truth metrics, Bootstrap stability, Ethical integrity)
8. Export Sprint 5 Reports (CSV export of distribution, sensitivity, scenario, and bias tables)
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
from src.sprint5_analytics import (
    calculate_score_distribution_statistics,
    analyze_weight_sensitivity,
    analyze_threshold_sensitivity,
    generate_synthetic_scenarios,
    compare_scenarios,
    analyze_bias_and_misleading_proxies,
    get_calibration_recommendations,
    evaluate_validation_metrics,
    DEFAULT_EVENT_WEIGHTS,
)
from src.stitch_ui import inject_stitch_theme_css, style_stitch_plotly

st.set_page_config(
    page_title="Sprint 5 Analytics | ExamGuard",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_stitch_theme_css()


def apply_dark_theme(fig, height=360):
    return style_stitch_plotly(fig, height=height)


RISK_PALETTE = {"High": "#ef4444", "Medium": "#f59e0b", "Low": "#10b981", "Unknown": "#64748b"}

# ─────────────────────────────────────────────────────────────────────────────
# Cached Data Loader
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_data(ttl=600, show_spinner=False)
def cached_dist_stats(scores_df, cache_key=""):
    return calculate_score_distribution_statistics(scores_df, score_col="integrity_score")

@st.cache_data(ttl=600, show_spinner=False)
def cached_weight_sensitivity(_sessions, _events, _scores, weights_tuple, cache_key=""):
    return analyze_weight_sensitivity(
        _sessions, _events, _scores,
        weights=dict(weights_tuple),
        baseline_weights=DEFAULT_EVENT_WEIGHTS
    )

@st.cache_data(ttl=600, show_spinner=False)
def cached_threshold_sensitivity(_scores, _sessions, low_th: float, high_th: float, cache_key=""):
    return analyze_threshold_sensitivity(
        _scores,
        low_risk_threshold=low_th,
        high_risk_threshold=high_th,
        candidates_sessions=_sessions
    )

@st.cache_data(ttl=600, show_spinner=False)
def cached_scenarios():
    return compare_scenarios()

@st.cache_data(ttl=600, show_spinner=False)
def cached_bias_analysis(_sessions, _events, _scores, cache_key=""):
    return analyze_bias_and_misleading_proxies(_sessions, _events, _scores)

@st.cache_data(ttl=600, show_spinner=False)
def cached_calibration():
    return get_calibration_recommendations()

@st.cache_data(ttl=600, show_spinner=False)
def cached_validation(_gt_face, _scores, _events, cache_key=""):
    return evaluate_validation_metrics(gt_face=_gt_face, scores_df=_scores, events_df=_events)

_, pipeline_dict, _ = get_session_platform_data(st.session_state)
candidates = pipeline_dict.get("candidates", pd.DataFrame())
sessions = pipeline_dict.get("sessions", pd.DataFrame())
events = pipeline_dict.get("events", pd.DataFrame())
scores = pipeline_dict.get("scores", pd.DataFrame())
gt_face = pipeline_dict.get("face_ground_truth", pd.DataFrame())
s5_cache_key = (st.session_state.get("loaded_source_key", ""), len(sessions), len(events), len(scores), len(gt_face))

# ─────────────────────────────────────────────────────────────────────────────
# Header
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<div style="background: linear-gradient(135deg, #13194a 0%, #1e2566 100%); border: 1px solid #2e3880; border-radius: 14px; padding: 20px 24px; margin-bottom: 20px; display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px;">
    <div>
        <h1 style="margin:0; font-size:1.6rem; color:#ffffff !important;">Sprint 5: Data Science Analytics</h1>
        <p style="margin:4px 0 0 0; font-size:0.88rem; color:#94a3b8;">
            Score Distributions • Sensitivity Testing • Scenario Modeling • Bias Mitigation • Calibration &amp; Validation
        </p>
    </div>
    <div style="display:inline-flex; align-items:center; gap:8px; padding:6px 14px; background:rgba(99,102,241,0.18); border:1px solid #6366f1; color:#a5b4fc; border-radius:9999px; font-size:0.8rem; font-weight:600;">
        <span style="width:8px; height:8px; border-radius:50%; background:#6366f1;"></span> Sprint 5 Active
    </div>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Tab Navigation for All 7 Sprint 5 Modules + Reports
# ─────────────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8 = st.tabs([
    "📊 1. Score Distribution",
    "⚖️ 2. Weight Sensitivity",
    "🎯 3. Threshold Sensitivity",
    "🧪 4. Scenario Comparison",
    "🔍 5. Bias & Misleading Proxies",
    "📐 6. Calibration Recommendations",
    "✅ 7. Validation Metrics",
    "📑 8. Sprint 5 Reports"
])

# =============================================================================
# MODULE 1: SCORE DISTRIBUTION ANALYSIS
# =============================================================================
with tab1:
    st.markdown("""
    <div class="content-card">
        <div class="content-card-title">Module 1: Synthetic Score Distribution Analysis</div>
        <div class="content-card-subtitle">
            Parametric and non-parametric statistical evaluation of integrity scores across monitored sessions.
        </div>
    """, unsafe_allow_html=True)

    dist_stats = cached_dist_stats(scores, cache_key=s5_cache_key)

    # KPI Metric Row
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    with c1:
        st.markdown(f"""<div class="kpi-card"><div class="kpi-title">Sample Size</div><div class="kpi-value">{dist_stats['total_records']}</div><div class="kpi-delta" style="color:#6366f1;">Sessions</div></div>""", unsafe_allow_html=True)
    with c2:
        st.markdown(f"""<div class="kpi-card"><div class="kpi-title">Mean Score</div><div class="kpi-value">{dist_stats['mean']:.1f}</div><div class="kpi-delta" style="color:#10b981;">Average</div></div>""", unsafe_allow_html=True)
    with c3:
        st.markdown(f"""<div class="kpi-card"><div class="kpi-title">Median (Q2)</div><div class="kpi-value">{dist_stats['median']:.1f}</div><div class="kpi-delta" style="color:#8b5cf6;">50th Pct</div></div>""", unsafe_allow_html=True)
    with c4:
        st.markdown(f"""<div class="kpi-card"><div class="kpi-title">Std Deviation</div><div class="kpi-value">{dist_stats['std']:.2f}</div><div class="kpi-delta" style="color:#f59e0b;">Var: {dist_stats['variance']:.1f}</div></div>""", unsafe_allow_html=True)
    with c5:
        st.markdown(f"""<div class="kpi-card"><div class="kpi-title">IQR Spread</div><div class="kpi-value">{dist_stats['iqr']:.1f}</div><div class="kpi-delta" style="color:#94a3b8;">Q1:{dist_stats['q1']:.0f} | Q3:{dist_stats['q3']:.0f}</div></div>""", unsafe_allow_html=True)
    with c6:
        st.markdown(f"""<div class="kpi-card"><div class="kpi-title">Score Range</div><div class="kpi-value">{dist_stats['min']:.0f}–{dist_stats['max']:.0f}</div><div class="kpi-delta" style="color:#ef4444;">Min – Max</div></div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    col_hist, col_box = st.columns([1.2, 1])

    with col_hist:
        st.markdown("##### 📈 Integrity Score Histogram & Density")
        s_vals = pd.to_numeric(scores["integrity_score"], errors="coerce").dropna()
        if not s_vals.empty:
            fig_hist = px.histogram(
                scores,
                x="integrity_score",
                nbins=20,
                color_discrete_sequence=["#6366f1"],
                labels={"integrity_score": "Integrity Score"},
                opacity=0.85
            )
            # Add vertical reference lines for Mean and Median
            fig_hist.add_vline(x=dist_stats["mean"], line_dash="dash", line_color="#10b981", annotation_text=f"Mean: {dist_stats['mean']:.1f}", annotation_position="top left")
            fig_hist.add_vline(x=dist_stats["median"], line_dash="dot", line_color="#f59e0b", annotation_text=f"Median: {dist_stats['median']:.1f}", annotation_position="top right")
            apply_dark_theme(fig_hist, height=340)
            st.plotly_chart(fig_hist, width="stretch")

    with col_box:
        st.markdown("##### 📦 Score Dispersion & Quartiles (Box Plot)")
        if not s_vals.empty:
            fig_box = px.box(
                scores,
                y="integrity_score",
                points="all",
                color_discrete_sequence=["#8b5cf6"],
                labels={"integrity_score": "Integrity Score"}
            )
            apply_dark_theme(fig_box, height=340)
            st.plotly_chart(fig_box, width="stretch")

    st.markdown("<hr style='border:0; border-top:1px solid #1e265c; margin:20px 0;'>", unsafe_allow_html=True)

    c_freq, c_risk = st.columns([1.2, 1])

    with c_freq:
        st.markdown("##### 📊 Score Frequency & Distribution Percentages")
        st.dataframe(dist_stats["frequency_table"], width="stretch", hide_index=True)

    with c_risk:
        st.markdown("##### 🛡️ Standard Risk Category Breakdown")
        st.dataframe(dist_stats["risk_distribution"], width="stretch", hide_index=True)

    st.markdown("<hr style='border:0; border-top:1px solid #1e265c; margin:20px 0;'>", unsafe_allow_html=True)
    st.markdown("##### 📋 Comprehensive Statistical Summary Table")
    st.dataframe(dist_stats["summary_table"], width="stretch", hide_index=True)

    st.markdown("</div>", unsafe_allow_html=True)


# =============================================================================
# MODULE 2: WEIGHT SENSITIVITY ANALYSIS
# =============================================================================
with tab2:
    st.markdown("""
    <div class="content-card">
        <div class="content-card-title">Module 2: Weight Sensitivity Analysis</div>
        <div class="content-card-subtitle">
            Evaluate how varying behavioral event penalty weights alters integrity scores, candidate rank order, and risk tiers.
        </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="warning-box">
        <strong>⚖️ Ethical Proctoring Guardrail:</strong>
        Missing webcam information is strictly treated as a technical data gap / unverified period.
        It is NEVER treated as confirmed misconduct, and hardware disconnections do not trigger automated cheating penalties.
    </div>
    """, unsafe_allow_html=True)

    # Interactive Weight Experimentation Controls
    st.markdown("##### 🎛️ Interactive Weight Calibration Panel")
    w_col1, w_col2, w_col3, w_col4, w_col5 = st.columns(5)
    with w_col1:
        w_tab = st.slider("Tab Switch Weight", 0.0, 1.0, float(DEFAULT_EVENT_WEIGHTS["tab_switch"]), 0.05, key="w_tab")
    with w_col2:
        w_focus = st.slider("Focus Lost Weight", 0.0, 1.0, float(DEFAULT_EVENT_WEIGHTS["focus_lost"]), 0.05, key="w_focus")
    with w_col3:
        w_face = st.slider("Face Not Visible Weight", 0.0, 1.0, float(DEFAULT_EVENT_WEIGHTS["face_not_visible"]), 0.05, key="w_face")
    with w_col4:
        w_multi = st.slider("Multiple Faces Weight", 0.0, 1.0, float(DEFAULT_EVENT_WEIGHTS["multiple_faces"]), 0.05, key="w_multi")
    with w_col5:
        w_rep = st.slider("Repeated Events Weight", 0.0, 1.0, float(DEFAULT_EVENT_WEIGHTS["repeated_suspicious"]), 0.05, key="w_rep")

    user_weights = {
        "tab_switch": w_tab,
        "focus_lost": w_focus,
        "face_not_visible": w_face,
        "multiple_faces": w_multi,
        "repeated_suspicious": w_rep
    }

    # Run Weight Sensitivity Engine (cached)
    weight_res = cached_weight_sensitivity(
        sessions, events, scores,
        weights_tuple=(
            ("tab_switch", w_tab),
            ("focus_lost", w_focus),
            ("face_not_visible", w_face),
            ("multiple_faces", w_multi),
            ("repeated_suspicious", w_rep),
        ),
        cache_key=s5_cache_key,
    )
    comp_df = weight_res["comparison_df"]
    metrics = weight_res["summary_metrics"]

    # KPI summary of shifts
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(f"""<div class="kpi-card"><div class="kpi-title">Category Shifts</div><div class="kpi-value">{metrics.get('sessions_with_category_shift', 0)}</div><div class="kpi-delta" style="color:#ef4444;">{metrics.get('shift_percentage', 0):.1f}% of cohort</div></div>""", unsafe_allow_html=True)
    with k2:
        st.markdown(f"""<div class="kpi-card"><div class="kpi-title">Mean Absolute Shift</div><div class="kpi-value">{metrics.get('mean_absolute_score_diff', 0):.2f} pts</div><div class="kpi-delta" style="color:#f59e0b;">Average Δ</div></div>""", unsafe_allow_html=True)
    with k3:
        st.markdown(f"""<div class="kpi-card"><div class="kpi-title">Average Original Score</div><div class="kpi-value">{metrics.get('average_original_score', 0):.1f}</div><div class="kpi-delta" style="color:#6366f1;">Baseline</div></div>""", unsafe_allow_html=True)
    with k4:
        st.markdown(f"""<div class="kpi-card"><div class="kpi-title">Average Updated Score</div><div class="kpi-value">{metrics.get('average_updated_score', 0):.1f}</div><div class="kpi-delta" style="color:#10b981;">Simulated</div></div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Sensitivity Visualizations
    sc_col1, sc_col2 = st.columns([1.2, 1])

    with sc_col1:
        st.markdown("##### 📉 Original vs. Updated Score Scatter (Parity Line)")
        if not comp_df.empty:
            fig_scatter = px.scatter(
                comp_df,
                x="original_score",
                y="updated_score",
                color="category_change",
                hover_data=["session_id", "score_difference", "percentage_change"],
                labels={"original_score": "Original Baseline Score", "updated_score": "Updated Score with New Weights"},
                opacity=0.8
            )
            # Add identity diagonal line y = x
            fig_scatter.add_shape(
                type="line", line=dict(dash="dash", color="#64748b", width=2),
                x0=0, y0=0, x1=100, y1=100
            )
            apply_dark_theme(fig_scatter, height=340)
            st.plotly_chart(fig_scatter, width="stretch")

    with sc_col2:
        st.markdown("##### 🌊 Score Difference Distribution (Δ = Updated - Original)")
        if not comp_df.empty:
            fig_diff = px.histogram(
                comp_df,
                x="score_difference",
                nbins=15,
                color_discrete_sequence=["#38bdf8"],
                labels={"score_difference": "Score Delta (pts)"}
            )
            apply_dark_theme(fig_diff, height=340)
            st.plotly_chart(fig_diff, width="stretch")

    st.markdown("<hr style='border:0; border-top:1px solid #1e265c; margin:20px 0;'>", unsafe_allow_html=True)

    ti_col1, ti_col2 = st.columns([1, 1.2])

    with ti_col1:
        st.markdown("##### 🔄 Risk Category Transition Distribution")
        st.dataframe(weight_res["category_transitions"], width="stretch", hide_index=True)

    with ti_col2:
        st.markdown("##### 🎯 Indicator Sensitivity & Volume Impact")
        st.dataframe(weight_res["indicator_importance"], width="stretch", hide_index=True)

    st.markdown("<hr style='border:0; border-top:1px solid #1e265c; margin:20px 0;'>", unsafe_allow_html=True)
    st.markdown("##### 📋 Session-Level Weight Sensitivity Comparison Table")
    st.dataframe(
        comp_df[[
            "session_id", "candidate_id", "tab_switch_count", "focus_lost_count",
            "face_not_visible_count", "multiple_faces_count", "repeated_suspicious_count",
            "original_score", "updated_score", "score_difference", "percentage_change",
            "original_risk", "updated_risk", "category_change"
        ]],
        width="stretch",
        hide_index=True,
        height=300
    )

    st.markdown("</div>", unsafe_allow_html=True)


# =============================================================================
# MODULE 3: THRESHOLD SENSITIVITY ANALYSIS
# =============================================================================
with tab3:
    st.markdown("""
    <div class="content-card">
        <div class="content-card-title">Module 3: Risk Threshold Sensitivity Analysis</div>
        <div class="content-card-subtitle">
            Simulate how custom risk classification boundaries affect candidate queuing and proctor alert volumes.
        </div>
    """, unsafe_allow_html=True)

    th_c1, th_c2 = st.columns(2)
    with th_c1:
        user_high_th = st.slider("High-Risk Cutoff (Score < Threshold)", 30.0, 70.0, 50.0, 2.5, key="th_high")
    with th_c2:
        user_low_th = st.slider("Low-Risk Cutoff (Score >= Threshold)", 65.0, 95.0, 80.0, 2.5, key="th_low")

    if user_high_th >= user_low_th:
        st.error("High-risk cutoff must be strictly lower than the low-risk cutoff.")
    else:
        th_res = cached_threshold_sensitivity(
            scores,
            sessions,
            low_th=user_low_th,
            high_th=user_high_th,
            cache_key=s5_cache_key,
        )

        tc1, tc2, tc3 = st.columns(3)
        with tc1:
            st.markdown(f"""<div class="kpi-card"><div class="kpi-title">Low-Risk Sessions</div><div class="kpi-value" style="color:#10b981;">{th_res['session_counts']['Low']}</div><div class="kpi-delta">{th_res['session_percentages']['Low']}% of total</div></div>""", unsafe_allow_html=True)
        with tc2:
            st.markdown(f"""<div class="kpi-card"><div class="kpi-title">Medium-Risk Sessions</div><div class="kpi-value" style="color:#f59e0b;">{th_res['session_counts']['Medium']}</div><div class="kpi-delta">{th_res['session_percentages']['Medium']}% of total</div></div>""", unsafe_allow_html=True)
        with tc3:
            st.markdown(f"""<div class="kpi-card"><div class="kpi-title">High-Risk Sessions</div><div class="kpi-value" style="color:#ef4444;">{th_res['session_counts']['High']}</div><div class="kpi-delta">{th_res['session_percentages']['High']}% of total</div></div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        sw_col1, sw_col2 = st.columns([1.2, 1])

        with sw_col1:
            st.markdown("##### 📈 Threshold Sweep Curve (Risk Volume Sensitivity)")
            sweep_df = th_res["sweep_curve"]
            if not sweep_df.empty:
                # Plot High-Risk Cutoff vs Risk Counts
                fig_sweep = px.line(
                    sweep_df,
                    x="High_Risk_Cutoff",
                    y=["High_Pct", "Med_Pct", "Low_Pct"],
                    color="Low_Risk_Cutoff",
                    labels={"High_Risk_Cutoff": "High Risk Score Cutoff", "value": "Percentage of Sessions (%)"},
                    title="Risk Category Allocation across Threshold Sweeps"
                )
                apply_dark_theme(fig_sweep, height=340)
                st.plotly_chart(fig_sweep, width="stretch")

        with sw_col2:
            st.markdown("##### 🥧 Active Risk Allocation (Current Thresholds)")
            alloc_df = pd.DataFrame([
                {"Tier": "Low Risk", "Count": th_res['session_counts']['Low']},
                {"Tier": "Medium Risk", "Count": th_res['session_counts']['Medium']},
                {"Tier": "High Risk", "Count": th_res['session_counts']['High']}
            ])
            fig_pie = px.pie(
                alloc_df,
                names="Tier",
                values="Count",
                color="Tier",
                color_discrete_map=RISK_PALETTE,
                hole=0.55
            )
            apply_dark_theme(fig_pie, height=340)
            st.plotly_chart(fig_pie, width="stretch")

        st.markdown("<hr style='border:0; border-top:1px solid #1e265c; margin:20px 0;'>", unsafe_allow_html=True)

        tr_col1, tr_col2 = st.columns(2)
        with tr_col1:
            st.markdown("##### 📋 Session-Level Risk Threshold Allocation")
            st.dataframe(th_res["risk_summary_table"], width="stretch", hide_index=True)
        with tr_col2:
            st.markdown("##### 👤 Candidate-Level Risk Classification")
            if not th_res["candidate_summary_table"].empty:
                st.dataframe(th_res["candidate_summary_table"], width="stretch", hide_index=True)
            else:
                st.info("Candidate mapping unpopulated.")

    st.markdown("</div>", unsafe_allow_html=True)


# =============================================================================
# MODULE 4: SCENARIO COMPARISON (6 SYNTHETIC SCENARIOS A–F)
# =============================================================================
with tab4:
    st.markdown("""
    <div class="content-card">
        <div class="content-card-title">Module 4: Standardized Scenario Comparison (A–F)</div>
        <div class="content-card-subtitle">
            Cross-scenario evaluation of integrity scores, dispersion, event rates, and risk tiers across 6 synthetic test cohorts.
        </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="benchmark-banner">
        ⚠️ BENCHMARK NOTICE: All data below is generated from standardized synthetic examination scenarios for algorithm calibration and sensitivity verification.
        Simulated records are explicitly isolated with data_source = 'SIMULATED_SCENARIO' to prevent confusion with operational candidate telemetry.
    </div>
    """, unsafe_allow_html=True)

    sc_res = cached_scenarios()
    sc_summary = sc_res["summary_table"]
    sc_combined = sc_res["combined_df"]

    sc_bar_col, sc_box_col = st.columns([1.2, 1])

    with sc_bar_col:
        st.markdown("##### 📊 Mean vs. Median Integrity Score across Scenarios")
        fig_sc_bar = px.bar(
            sc_summary,
            x="Scenario",
            y=["Mean Score", "Median Score"],
            barmode="group",
            color_discrete_sequence=["#6366f1", "#10b981"],
            labels={"value": "Score (pts)", "variable": "Metric"}
        )
        apply_dark_theme(fig_sc_bar, height=340)
        st.plotly_chart(fig_sc_bar, width="stretch")

    with sc_box_col:
        st.markdown("##### 📦 Score Dispersion by Examination Scenario")
        fig_sc_box = px.box(
            sc_combined,
            x="scenario",
            y="integrity_score",
            color="scenario",
            labels={"scenario": "Scenario Archetype", "integrity_score": "Integrity Score"}
        )
        fig_sc_box.update_layout(showlegend=False)
        apply_dark_theme(fig_sc_box, height=340)
        st.plotly_chart(fig_sc_box, width="stretch")

    st.markdown("<hr style='border:0; border-top:1px solid #1e265c; margin:20px 0;'>", unsafe_allow_html=True)

    # Risk Distribution stacked bar across scenarios
    st.markdown("##### 🛡️ Risk Category Proportions Across Scenarios (A–F)")
    fig_risk_stack = px.bar(
        sc_summary,
        x="Scenario",
        y=["Low Risk (%)", "Medium Risk (%)", "High Risk (%)"],
        barmode="stack",
        color_discrete_sequence=["#10b981", "#f59e0b", "#ef4444"],
        labels={"value": "Cohort Proportion (%)", "variable": "Risk Category"}
    )
    apply_dark_theme(fig_risk_stack, height=300)
    st.plotly_chart(fig_risk_stack, width="stretch")

    st.markdown("<hr style='border:0; border-top:1px solid #1e265c; margin:20px 0;'>", unsafe_allow_html=True)
    st.markdown("##### 📋 Scenario Comparative Metrics Matrix")
    st.dataframe(sc_summary, width="stretch", hide_index=True)

    st.markdown("</div>", unsafe_allow_html=True)


# =============================================================================
# MODULE 5: BIAS AND MISLEADING PROXY ANALYSIS
# =============================================================================
with tab5:
    st.markdown("""
    <div class="content-card">
        <div class="content-card-title">Module 5: Bias & Misleading Proxy Analysis</div>
        <div class="content-card-subtitle">
            Systematic evaluation of 6 misleading proxies that could unfairly bias integrity evaluations or penalize candidates unjustly.
        </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="notice-box">
        <strong>⚖️ Ethical Proctoring Standard:</strong>
        Absence of evidence (such as network dropouts or camera disconnection) must NEVER be interpreted as evidence of misconduct.
        Automated algorithms must decouple technical telemetry anomalies from intentional exam evasion.
    </div>
    """, unsafe_allow_html=True)

    bias_res = cached_bias_analysis(sessions, events, scores, cache_key=s5_cache_key)

    b1, b2, b3 = st.columns(3)
    with b1:
        st.markdown(f"""<div class="kpi-card"><div class="kpi-title">Duration Exposure r</div><div class="kpi-value">{bias_res['duration_correlation']:.3f}</div><div class="kpi-delta" style="color:#f59e0b;">Pearson r (p={bias_res['duration_p_value']:.4f})</div></div>""", unsafe_allow_html=True)
    with b2:
        st.markdown(f"""<div class="kpi-card"><div class="kpi-title">Duplicate Events</div><div class="kpi-value">{bias_res['duplicate_events_count']}</div><div class="kpi-delta" style="color:#ef4444;">Retry loops / debouncing required</div></div>""", unsafe_allow_html=True)
    with b3:
        st.markdown(f"""<div class="kpi-card"><div class="kpi-title">Debiasing Rules</div><div class="kpi-value">6</div><div class="kpi-delta" style="color:#10b981;">Active Mitigation Policies</div></div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("##### 🔍 6 Misleading Proxy Risk Assessment Matrix")
    st.dataframe(bias_res["bias_assessment_matrix"], width="stretch", hide_index=True)

    st.markdown("<hr style='border:0; border-top:1px solid #1e265c; margin:20px 0;'>", unsafe_allow_html=True)
    st.markdown("##### 🛡️ Algorithmic Debiasing & Fairness Recommendations")
    st.dataframe(bias_res["recommendations_table"], width="stretch", hide_index=True)

    st.markdown("</div>", unsafe_allow_html=True)


# =============================================================================
# MODULE 6: CALIBRATION RECOMMENDATIONS
# =============================================================================
with tab6:
    st.markdown("""
    <div class="content-card">
        <div class="content-card-title">Module 6: Calibration Methodology & Architecture</div>
        <div class="content-card-subtitle">
            Comprehensive calibration roadmap ensuring mathematical rigor, empirical grounding, and educational fairness.
        </div>
    """, unsafe_allow_html=True)

    calib_res = cached_calibration()

    for _, row in calib_res["calibration_table"].iterrows():
        st.markdown(f"""
        <div style="background:#131842; border:1px solid #2e3880; border-radius:12px; padding:18px 20px; margin-bottom:14px;">
            <div style="font-weight:700; font-size:1.05rem; color:#ffffff; margin-bottom:6px;">{row['Calibration Approach']}</div>
            <div style="font-size:0.86rem; color:#cbd5e1; margin-bottom:8px;"><strong>Methodology:</strong> {row['Core Methodology']}</div>
            <div style="font-size:0.83rem; color:#a5b4fc; font-family:monospace; background:rgba(99,102,241,0.1); padding:6px 10px; border-radius:6px; margin-bottom:8px;">
                {row['Mathematical Basis']}
            </div>
            <div style="font-size:0.84rem; color:#94a3b8;"><strong>Educational & Operational Rationale:</strong> {row['Why Useful in Exam Monitoring']}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)


# =============================================================================
# MODULE 7: VALIDATION METRICS
# =============================================================================
with tab7:
    st.markdown("""
    <div class="content-card">
        <div class="content-card-title">Module 7: Empirical Validation Metrics & Protocols</div>
        <div class="content-card-subtitle">
            Rigorous validation metrics calculated where verifiable ground truth exists, with formal institutional audit protocols.
        </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="notice-box">
        <strong>🔬 Scientific Rigor &amp; Anti-Hallucination Disclaimer:</strong>
        Ground-truth labels for exam misconduct cannot be fabricated from unverified telemetry.
        The metrics below evaluate empirical ground truth where available (Computer Vision face verification in <code>face_monitoring_ground_truth.csv</code>)
        and establish formal protocols for human-in-the-loop proctor consensus.
    </div>
    """, unsafe_allow_html=True)

    val_res = cached_validation(gt_face, scores, events, cache_key=s5_cache_key)

    if val_res["cv_metrics"]:
        cv = val_res["cv_metrics"]
        st.markdown("##### 👁️ Computer Vision Ground-Truth Performance (`face_monitoring_ground_truth.csv`)")
        v1, v2, v3, v4, v5 = st.columns(5)
        with v1:
            st.markdown(f"""<div class="kpi-card"><div class="kpi-title">Accuracy</div><div class="kpi-value" style="color:#10b981;">{cv['accuracy']*100:.1f}%</div><div class="kpi-delta">{cv['total_checks']} checks</div></div>""", unsafe_allow_html=True)
        with v2:
            st.markdown(f"""<div class="kpi-card"><div class="kpi-title">Precision</div><div class="kpi-value" style="color:#6366f1;">{cv['precision']*100:.1f}%</div><div class="kpi-delta">PPV</div></div>""", unsafe_allow_html=True)
        with v3:
            st.markdown(f"""<div class="kpi-card"><div class="kpi-title">Recall</div><div class="kpi-value" style="color:#8b5cf6;">{cv['recall']*100:.1f}%</div><div class="kpi-delta">Sensitivity</div></div>""", unsafe_allow_html=True)
        with v4:
            st.markdown(f"""<div class="kpi-card"><div class="kpi-title">F1-Score</div><div class="kpi-value" style="color:#38bdf8;">{cv['f1_score']*100:.1f}%</div><div class="kpi-delta">Harmonic mean</div></div>""", unsafe_allow_html=True)
        with v5:
            st.markdown(f"""<div class="kpi-card"><div class="kpi-title">False Positive Rate</div><div class="kpi-value" style="color:#ef4444;">{cv['false_positive_rate']*100:.1f}%</div><div class="kpi-delta">FPR = FP/(FP+TN)</div></div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.dataframe(val_res["cv_summary_table"], width="stretch", hide_index=True)

    st.markdown("<hr style='border:0; border-top:1px solid #1e265c; margin:20px 0;'>", unsafe_allow_html=True)

    if val_res["stability_metrics"]:
        stab = val_res["stability_metrics"]
        st.markdown("##### 🔄 Bootstrap Score Stability Analysis (B = 500 Resamples)")
        s1, s2, s3, s4 = st.columns(4)
        with s1:
            st.markdown(f"""<div class="kpi-card"><div class="kpi-title">Bootstrap Mean</div><div class="kpi-value">{stab['bootstrap_mean_score']:.1f}</div><div class="kpi-delta">Resample Estimate</div></div>""", unsafe_allow_html=True)
        with s2:
            st.markdown(f"""<div class="kpi-card"><div class="kpi-title">95% CI Lower</div><div class="kpi-value">{stab['ci_95_lower']:.1f}</div><div class="kpi-delta">2.5th percentile</div></div>""", unsafe_allow_html=True)
        with s3:
            st.markdown(f"""<div class="kpi-card"><div class="kpi-title">95% CI Upper</div><div class="kpi-value">{stab['ci_95_upper']:.1f}</div><div class="kpi-delta">97.5th percentile</div></div>""", unsafe_allow_html=True)
        with s4:
            st.markdown(f"""<div class="kpi-card"><div class="kpi-title">Stability Index</div><div class="kpi-value" style="color:#10b981;">{stab['stability_coefficient']:.3f}</div><div class="kpi-delta">{stab['status']}</div></div>""", unsafe_allow_html=True)

    st.markdown("<hr style='border:0; border-top:1px solid #1e265c; margin:20px 0;'>", unsafe_allow_html=True)
    st.markdown("##### 📋 Recommended Institutional Validation Protocols")
    st.dataframe(val_res["validation_protocols_table"], width="stretch", hide_index=True)

    st.markdown("</div>", unsafe_allow_html=True)


# =============================================================================
# MODULE 8: EXPORT SPRINT 5 REPORTS
# =============================================================================
with tab8:
    st.markdown("""
    <div class="content-card">
        <div class="content-card-title">Sprint 5 Analytical Reports &amp; Exports</div>
        <div class="content-card-subtitle">
            Export structured CSV reports covering Score Distribution, Weight Sensitivity, Scenario Benchmarks, and Bias Assessments.
        </div>
    """, unsafe_allow_html=True)

    dist_rows = []
    for _, r in dist_stats["summary_table"].iterrows():
        dist_rows.append({
            "Section": "Summary Statistics",
            "Metric_Or_Range": str(r.get("Metric", "")),
            "Value": str(r.get("Value", "")),
            "Details": str(r.get("Description", "")),
        })
    for _, r in dist_stats["frequency_table"].iterrows():
        dist_rows.append({
            "Section": "Score Frequency Bands",
            "Metric_Or_Range": str(r.get("Score Range", "")),
            "Value": f"{r.get('Session Count', 0)} sessions ({r.get('Percentage (%)', 0)}%)",
            "Details": f"Cumulative: {r.get('Cumulative (%)', 0)}%",
        })
    dist_rep = pd.DataFrame(dist_rows)

    sens_cols = [c for c in ["session_id", "original_score", "updated_score", "score_difference", "percentage_change", "category_change"] if c in comp_df.columns]
    sens_rep = comp_df[sens_cols].copy() if sens_cols else pd.DataFrame()
    if not sens_rep.empty:
        sens_rep.columns = [c.replace("_", " ").title() for c in sens_cols]

    sprint5_reports = {
        "Sprint5_Score_Distribution_Report": dist_rep,
        "Sprint5_Weight_Sensitivity_Report": sens_rep,
        "Sprint5_Scenario_Comparison_Report": sc_summary.copy(),
        "Sprint5_Bias_Analysis_Report": bias_res["bias_assessment_matrix"].copy(),
    }

    sel_s5_rep = st.selectbox("Inspect Sprint 5 Report:", list(sprint5_reports.keys()))
    if sel_s5_rep:
        preview_df = sprint5_reports[sel_s5_rep]
        st.dataframe(preview_df, width="stretch", hide_index=True)
        st.download_button(
            label=f"📥 Download {sel_s5_rep}.csv",
            data=preview_df.to_csv(index=False).encode("utf-8"),
            file_name=f"{sel_s5_rep}.csv",
            mime="text/csv"
        )

    st.markdown("</div>", unsafe_allow_html=True)
