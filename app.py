"""
Smart Exam Monitoring & Integrity Analytics Platform
Team 4 – Data Science Command Center (app.py)

Dark Navy + Cyan & Emerald Analytics Dashboard running on http://localhost:8501/
Strict Team 4 Data Science Scope:
- Real CSV dataset ingestion (data/external/ and data/), preserving all original CSVs
- 10 dedicated Team 4 sidebar navigation modules
- Candidate, Session, Event Type, and Risk Category filtering
- Explicit separation of Active vs. "No Session" candidates (no risk assigned without sessions)
- Non-destructive event collision tracking (raw vs. unique heartbeats) & ethical AI safeguards
"""

import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from src.chart_builders import (
    CLUSTER_PALETTE,
    RISK_PALETTE,
    build_department_score_boxplot,
    build_elbow_line,
    build_event_category_donut,
    build_event_frequency_bar,
    build_event_intensity_heatmap,
    build_hourly_activity_line,
    build_integrity_histogram,
    build_kmeans_pca_scatter,
    build_risk_distribution_donut,
    build_session_activity_scatter,
    build_severity_tier_donut,
    build_silhouette_bar,
    order_departments,
)
from src.data_integration import (
    DEFAULT_EXTERNAL_DIR,
    DEFAULT_FALLBACK_DIR,
    ingest_uploaded_csvs,
)
from src.data_loader import (
    get_column_profiles,
    get_dataset_summary,
    get_session_platform_data,
)
from src.data_validation import (
    build_candidate_session_left_join,
    load_raw_source_bundles,
    validate_and_flag_events,
    validate_and_preprocess_sessions,
    validate_risk_and_investigate_s010,
)
from src.event_analysis import (
    analyze_event_distributions,
    analyze_event_severities,
    analyze_hourly_patterns,
)
from src.face_analysis import (
    analyze_absence_durations,
    analyze_face_frequencies,
    compare_lighting_conditions,
    evaluate_face_detection_accuracy,
    generate_model_limitations_report,
)
from src.outlier_detection import build_outlier_feature_matrix
from src.preprocessing import run_pipeline
from src.risk_analysis import (
    _DEFAULT_WEIGHTS,
    compute_risk_scores,
    get_indicator_contributions,
    get_risk_distribution,
    get_risk_summary_by_candidate,
)
from src.session_analysis import calculate_missing_data_breakdown
from src.sprint5_analytics import (
    DEFAULT_EVENT_WEIGHTS,
    analyze_bias_and_misleading_proxies,
    analyze_threshold_sensitivity,
    analyze_weight_sensitivity,
    calculate_score_distribution_statistics,
    compare_scenarios,
    evaluate_validation_metrics,
    get_calibration_recommendations,
)
from src.sprint7_analytics import (
    CLUSTER_FEATURE_CANDIDATES,
    analyze_monitoring_coverage,
    build_candidate_analytics_summary,
    build_data_quality_monitor,
    build_master_session_frame,
    build_observations_vs_assumptions,
    build_risk_intelligence,
    build_sprint7_pdf_report,
    compare_sessions_detail,
    compute_cohort_analytics,
    compute_executive_kpis,
    export_dataframe_csv_bytes,
    generate_smart_insights,
    get_session_event_timeline,
    run_isolation_forest_anomaly_detection,
    run_kmeans_clustering,
)
from src.statistical_validation import (
    compute_correlation_analysis,
    compute_descriptive_statistics,
    generate_data_quality_score,
)
from src.stitch_ui import (
    inject_stitch_theme_css,
    render_stitch_14pt_audit_matrix,
    render_stitch_charter_banner,
    render_stitch_command_bar,
    render_stitch_confusion_quadrants,
    render_stitch_dropout_quarantine_card,
    render_stitch_gof_charts,
    render_stitch_hero,
    render_stitch_outlier_workbench,
    render_stitch_pattern_cards,
    render_stitch_schema_harmonization_grid,
    render_stitch_session_forensics_drawer,
    stitch_kpi_card_html,
    style_stitch_plotly,
)
from src.suspicious_detection import detect_suspicious_patterns

# ─────────────────────────────────────────────────────────────────────────────
# Page Configuration & Stitch Dark Navy + Cyan/Emerald Theme
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ExamGuard AI | Team 4 – Data Science",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_stitch_theme_css()

NAV_ITEMS = [
    "Dashboard Overview",
    "Dataset Analysis",
    "Data Preprocessing",
    "Event Analysis",
    "Statistical Analysis",
    "Risk Score Analysis",
    "Sensitivity Analysis",
    "Bias Analysis",
    "Clustering Analysis",
    "Analytics Interpretation",
]


# ─────────────────────────────────────────────────────────────────────────────
# Cached Data Science Computation Wrappers
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_data(ttl=600, show_spinner=False)
def cached_event_and_left_join(
    _raw_cand: pd.DataFrame,
    _raw_sess: pd.DataFrame,
    _raw_events: pd.DataFrame,
    _raw_scores: pd.DataFrame,
    _raw_risk: pd.DataFrame,
    source_label: str,
    cache_key: Any = "",
) -> Tuple[pd.DataFrame, Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    val_sess, sess_sum = validate_and_preprocess_sessions(_raw_sess)
    ev_res = validate_and_flag_events(_raw_events, val_sess, source_label)
    rel_res = build_candidate_session_left_join(
        _raw_cand, val_sess, ev_res["session_event_features"], _raw_scores, _raw_risk
    )
    return val_sess, sess_sum, ev_res, rel_res


@st.cache_data(ttl=600, show_spinner=False)
def cached_primary_vs_ref_risk(cache_key: str = "default") -> Dict[str, Any]:
    bundles = load_raw_source_bundles()
    p_raw, r_raw = bundles["primary"], bundles["reference_external"]
    p_sess_v, _ = validate_and_preprocess_sessions(p_raw["sessions"])
    r_sess_v, _ = validate_and_preprocess_sessions(r_raw["sessions"])
    p_ev_v = validate_and_flag_events(p_raw["events"], p_sess_v, "data/events.csv (Primary)")
    r_ev_v = validate_and_flag_events(r_raw["events"], r_sess_v, "data/external/events.csv (Reference)")
    return validate_risk_and_investigate_s010(
        primary_sessions=p_sess_v,
        primary_events=p_ev_v["events_validated"],
        primary_scores=p_raw["scores"],
        primary_risk=p_raw["risk"],
        ref_sessions=r_sess_v,
        ref_events=r_ev_v["events_validated"],
        ref_scores=r_raw["scores"],
        ref_risk=r_raw["risk"],
        primary_face_gt=p_raw["face_ground_truth"],
        primary_raw_sessions=p_raw["sessions"],
        ref_raw_sessions=r_raw["sessions"],
    )


@st.cache_data(ttl=600, show_spinner=False)
def cached_master_frame(
    _candidates: pd.DataFrame,
    _sessions: pd.DataFrame,
    _events: pd.DataFrame,
    _scores: pd.DataFrame,
    _risk: pd.DataFrame,
    _gt: pd.DataFrame,
    _ai: pd.DataFrame,
    _raw_ev: pd.DataFrame,
    _raw_sess: pd.DataFrame,
    cache_key: Any = "",
) -> pd.DataFrame:
    return build_master_session_frame(
        candidates=_candidates,
        sessions=_sessions,
        events=_events,
        scores=_scores,
        risk=_risk,
        face_ground_truth=_gt,
        ai_reports=_ai,
        raw_events=_raw_ev,
        raw_sessions=_raw_sess,
    )


@st.cache_data(ttl=600, show_spinner=False)
def cached_kmeans(_master_df: pd.DataFrame, n_clusters: int, features: Tuple[str, ...], cache_key: Any = "") -> Dict[str, Any]:
    return run_kmeans_clustering(_master_df, n_clusters=n_clusters, features=list(features), random_state=42)


@st.cache_data(ttl=600, show_spinner=False)
def cached_iforest(_master_df: pd.DataFrame, contamination: float, cache_key: Any = "") -> Dict[str, Any]:
    return run_isolation_forest_anomaly_detection(_master_df, contamination=contamination, random_state=42)


@st.cache_data(ttl=600, show_spinner=False)
def cached_dist_stats(_scores: pd.DataFrame, cache_key: Any = ""):
    return calculate_score_distribution_statistics(_scores)


@st.cache_data(ttl=600, show_spinner=False)
def cached_weight_sensitivity(_sessions: pd.DataFrame, _events: pd.DataFrame, _scores: pd.DataFrame, weights_tuple: Tuple[Tuple[str, float], ...], cache_key: Any = ""):
    return analyze_weight_sensitivity(_sessions, _events, _scores, weights=dict(weights_tuple))


@st.cache_data(ttl=600, show_spinner=False)
def cached_threshold_sensitivity(_scores: pd.DataFrame, _sessions: pd.DataFrame, low_th: float, high_th: float, cache_key: Any = ""):
    return analyze_threshold_sensitivity(_scores, low_risk_threshold=low_th, high_risk_threshold=high_th, candidates_sessions=_sessions)


@st.cache_data(ttl=600, show_spinner=False)
def cached_scenarios():
    return compare_scenarios()


@st.cache_data(ttl=600, show_spinner=False)
def cached_bias_analysis(_sessions: pd.DataFrame, _events: pd.DataFrame, _scores: pd.DataFrame, cache_key: Any = ""):
    return analyze_bias_and_misleading_proxies(_sessions, _events, _scores)


@st.cache_data(ttl=600, show_spinner=False)
def cached_calibration():
    return get_calibration_recommendations()


@st.cache_data(ttl=600, show_spinner=False)
def cached_validation(_gt: pd.DataFrame, _scores: pd.DataFrame, _events: pd.DataFrame, cache_key: Any = ""):
    return evaluate_validation_metrics(gt_face=_gt, scores_df=_scores, events_df=_events)


def _split_active_and_no_session_candidates(
    cand_validated: pd.DataFrame,
    filtered_cand_ids: Optional[set] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Return active and No-Session candidate subsets separately while respecting candidate filter."""
    if cand_validated is None or cand_validated.empty:
        return pd.DataFrame(), pd.DataFrame()
    df = cand_validated.copy()
    if filtered_cand_ids is not None:
        df = df[df["candidate_id"].astype(str).isin(filtered_cand_ids)].copy()
    no_sess = df[df["candidate_status"] == "No Session"].copy()
    active = df[df["candidate_status"] == "Active"].copy()
    return active, no_sess


def _build_pdf_bytes_cached(
    master_df: pd.DataFrame,
    events_df: pd.DataFrame,
    gt_df: pd.DataFrame,
    raw_ev: pd.DataFrame,
    provenance: str,
) -> bytes:
    kpis = compute_executive_kpis(master_df, events_df)
    risk_res = build_risk_intelligence(master_df)
    clus_res = run_kmeans_clustering(master_df, n_clusters=3)
    coh_res = compute_cohort_analytics(master_df, events_df)
    cov_res = analyze_monitoring_coverage(master_df, events_df, face_ground_truth=gt_df, raw_events=raw_ev)
    anom_res = run_isolation_forest_anomaly_detection(master_df)
    ins_res = generate_smart_insights(master_df, events_df, cohort_res=coh_res, coverage_res=cov_res, anomaly_res=anom_res)
    return build_sprint7_pdf_report(
        kpis=kpis,
        master_df=master_df,
        risk_res=risk_res,
        cluster_res=clus_res,
        cohort_res=coh_res,
        coverage_res=cov_res,
        insights_res=ins_res,
        source_provenance=provenance,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Session Initialization & Sidebar Navigation
# ─────────────────────────────────────────────────────────────────────────────
if "source_dir_mode" not in st.session_state:
    st.session_state["source_dir_mode"] = "External (Exam-monitoring-main)"
if "custom_source_path" not in st.session_state:
    st.session_state["custom_source_path"] = str(DEFAULT_EXTERNAL_DIR)

with st.sidebar:
    st.markdown(
        """
        <div style="display:flex; align-items:center; gap:10px; padding:6px 0 14px 0; border-bottom:1px solid #16253b; margin-bottom:12px;">
            <div style="background:rgba(0,210,255,0.14); border:1px solid rgba(0,210,255,0.45); width:38px; height:38px; border-radius:10px; display:flex; align-items:center; justify-content:center; font-size:1.25rem;">
                🛡️
            </div>
            <div>
                <div style="font-weight:700; font-size:1.0rem; color:#f8fafc !important;">SmartExam AI</div>
                <div class="st-mono" style="font-size:0.68rem; color:#00d2ff !important; letter-spacing:0.06em;">TEAM 4 • DATA SCIENCE</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="st-mono" style="font-size:0.66rem; color:#64748b !important; letter-spacing:0.08em; margin-bottom:4px;">DATA SCIENCE MODULES</div>',
        unsafe_allow_html=True,
    )
    page_selection = st.radio(
        "Navigation",
        options=NAV_ITEMS,
        index=0,
        key="nav_page_radio",
        label_visibility="collapsed",
    )

    st.markdown("<hr style='border:0; border-top:1px solid #16253b; margin:12px 0;'>", unsafe_allow_html=True)
    st.markdown(
        '<div class="st-mono" style="font-size:0.66rem; color:#64748b !important; letter-spacing:0.08em; margin-bottom:6px;">DATA INGESTION PIPELINE</div>',
        unsafe_allow_html=True,
    )
    data_mode = st.selectbox(
        "Active Data Source:",
        options=[
            "External (Exam-monitoring-main)",
            "Fallback (Team 4 Demo Data)",
            "Custom Directory Path",
            "Upload CSV Files",
        ],
        index=0
        if st.session_state["source_dir_mode"] == "External (Exam-monitoring-main)"
        else (1 if st.session_state["source_dir_mode"] == "Fallback (Team 4 Demo Data)" else 2),
        key="active_source_select",
    )

    active_target_dir = None
    if data_mode == "External (Exam-monitoring-main)":
        active_target_dir = str(DEFAULT_EXTERNAL_DIR)
        st.session_state["source_dir_mode"] = data_mode
        st.session_state["using_uploaded_csvs"] = False
    elif data_mode == "Fallback (Team 4 Demo Data)":
        active_target_dir = str(DEFAULT_FALLBACK_DIR)
        st.session_state["source_dir_mode"] = data_mode
        st.session_state["using_uploaded_csvs"] = False
    elif data_mode == "Custom Directory Path":
        cust_path = st.text_input(
            "Directory path:",
            value=st.session_state.get("custom_source_path", str(DEFAULT_EXTERNAL_DIR)),
            key="custom_dir_input",
        )
        st.session_state["custom_source_path"] = cust_path
        st.session_state["source_dir_mode"] = data_mode
        st.session_state["using_uploaded_csvs"] = False
        active_target_dir = cust_path
    elif data_mode == "Upload CSV Files":
        uploaded_files = st.file_uploader(
            "Upload CSV datasets:",
            type=["csv"],
            accept_multiple_files=True,
            key="csv_uploader_sidebar",
        )
        if uploaded_files:
            up_dict = {f.name: f for f in uploaded_files}
            if st.button("📥 Ingest Uploaded CSVs", type="primary", width="stretch", key="btn_ingest_up"):
                with st.spinner("Normalizing uploaded CSVs..."):
                    raw_up, audit_up = ingest_uploaded_csvs(up_dict)
                    pipe_up = run_pipeline(raw_up)
                    st.session_state["raw_data"] = raw_up
                    st.session_state["pipeline_data"] = pipe_up
                    st.session_state["audit_data"] = audit_up
                    st.session_state["using_uploaded_csvs"] = True
                    st.session_state["loaded_source_key"] = "__uploaded__"
                    st.success("Uploaded CSVs ingested!")
                    st.rerun()

    if st.button("🔄 Reload & Clear Cache", width="stretch", key="btn_reload_cache"):
        st.cache_data.clear()
        for k in ("raw_data", "pipeline_data", "audit_data", "loaded_source_key", "using_uploaded_csvs"):
            st.session_state.pop(k, None)
        st.rerun()

# ─────────────────────────────────────────────────────────────────────────────
# Load & Validate Active CSV Datasets (Without Mutating Originals)
# ─────────────────────────────────────────────────────────────────────────────
try:
    raw_dict, pipeline_dict, audit_dict = get_session_platform_data(st.session_state, source_dir=active_target_dir)
except Exception as err:
    st.error(f"Error loading datasets: {err}")
    st.stop()

all_candidates = pipeline_dict["candidates"]
all_sessions = pipeline_dict["sessions"]
all_events = pipeline_dict["events"]
all_scores = pipeline_dict["scores"]
all_risk = pipeline_dict["risk"]
all_gt = pipeline_dict.get("face_ground_truth", pd.DataFrame())
all_ai = pipeline_dict.get("ai_reports", pipeline_dict.get("ai_report_metadata", pd.DataFrame()))

source_cache_key = (
    st.session_state.get("loaded_source_key", ""),
    len(raw_dict.get("candidates", pd.DataFrame())),
    len(raw_dict.get("sessions", pd.DataFrame())),
    len(raw_dict.get("events", pd.DataFrame())),
)

val_sessions_all, sess_val_summary, ev_val_res, rel_res = cached_event_and_left_join(
    raw_dict.get("candidates", all_candidates),
    raw_dict.get("sessions", all_sessions),
    raw_dict.get("events", all_events),
    raw_dict.get("scores", all_scores),
    raw_dict.get("risk", all_risk),
    data_mode,
    cache_key=source_cache_key,
)
cand_validated_all = rel_res["candidates_validated"]
rel_summary_all = rel_res["relationship_summary"]
ev_val_summary = ev_val_res["summary"]

# ─────────────────────────────────────────────────────────────────────────────
# Sidebar Filters (Candidate, Session, Event Type, Risk Category) + Provenance
# ─────────────────────────────────────────────────────────────────────────────
cand_options = sorted(all_candidates["candidate_id"].astype(str).unique().tolist()) if not all_candidates.empty else []
sess_options = sorted(all_sessions["session_id"].astype(str).unique().tolist()) if not all_sessions.empty else []
ev_options = sorted(all_events["event_type"].astype(str).unique().tolist()) if not all_events.empty else []
risk_options = ["High", "Medium", "Low"]

with st.sidebar:
    st.markdown("<hr style='border:0; border-top:1px solid #16253b; margin:12px 0;'>", unsafe_allow_html=True)
    st.markdown(
        '<div class="st-mono" style="font-size:0.66rem; color:#64748b !important; letter-spacing:0.08em; margin-bottom:6px;">GLOBAL FILTERS</div>',
        unsafe_allow_html=True,
    )
    cand_search = st.text_input("Candidate Search (ID / Name)", placeholder="e.g. 1, 76, C001", key="flt_cand_search")
    sel_candidates = st.multiselect("Candidate ID(s)", cand_options, default=[], key="flt_cand_list")
    sel_sessions = st.multiselect("Session ID(s)", sess_options, default=[], key="flt_sess_list")
    sel_event_types = st.multiselect("Event Type(s)", ev_options, default=[], key="flt_event_list")
    sel_risk_cats = st.multiselect("Risk Category", risk_options, default=[], key="flt_risk_list")

# Apply synchronous filters across active dataframes
candidates = all_candidates.copy()
sessions = all_sessions.copy()
events = all_events.copy()
scores = all_scores.copy()
risk = all_risk.copy()

matched_cand_ids: Optional[set] = None
if cand_search.strip():
    q = cand_search.strip().lower()
    cand_mask = candidates["candidate_id"].astype(str).str.lower().str.contains(q, regex=False)
    if "name" in candidates.columns:
        cand_mask |= candidates["name"].astype(str).str.lower().str.contains(q, regex=False)
    matched_cand_ids = set(candidates.loc[cand_mask, "candidate_id"].astype(str).unique())

if sel_candidates:
    picked_c = set(str(c) for c in sel_candidates)
    matched_cand_ids = picked_c if matched_cand_ids is None else (matched_cand_ids & picked_c)

if matched_cand_ids is not None:
    candidates = candidates[candidates["candidate_id"].astype(str).isin(matched_cand_ids)].copy()
    sessions = sessions[sessions["candidate_id"].astype(str).isin(matched_cand_ids)].copy()

if sel_sessions:
    picked_s = set(str(s) for s in sel_sessions)
    sessions = sessions[sessions["session_id"].astype(str).isin(picked_s)].copy()

if sel_risk_cats and not risk.empty and "risk_level" in risk.columns:
    picked_r = set(str(r) for r in sel_risk_cats)
    risk_sids = set(risk[risk["risk_level"].astype(str).isin(picked_r)]["session_id"].astype(str).unique())
    sessions = sessions[sessions["session_id"].astype(str).isin(risk_sids)].copy()

active_sess_ids = set(sessions["session_id"].astype(str).unique()) if not sessions.empty else set()
events = events[events["session_id"].astype(str).isin(active_sess_ids)].copy()

if sel_event_types and not events.empty and "event_type" in events.columns:
    picked_e = set(str(et) for et in sel_event_types)
    events = events[events["event_type"].astype(str).isin(picked_e)].copy()
    ev_sess_ids = set(events["session_id"].astype(str).unique())
    sessions = sessions[sessions["session_id"].astype(str).isin(ev_sess_ids)].copy()
    active_sess_ids = ev_sess_ids

scores = scores[scores["session_id"].astype(str).isin(active_sess_ids)].copy() if not scores.empty else scores
risk = risk[risk["session_id"].astype(str).isin(active_sess_ids)].copy() if not risk.empty else risk

active_cands_df, no_session_cands_df = _split_active_and_no_session_candidates(cand_validated_all, matched_cand_ids)

# Provenance & Synthetic Labeling Flags (Requirement 12)
is_fallback = "Fallback" in data_mode
is_uploaded = bool(st.session_state.get("using_uploaded_csvs", False))
source_provenance_desc = str(audit_dict.get("source_provenance", data_mode))

filter_labels: List[str] = []
if matched_cand_ids is not None:
    filter_labels.append(f"Candidates={len(candidates)}")
if sel_sessions:
    filter_labels.append(f"Sessions={len(sel_sessions)}")
if sel_event_types:
    filter_labels.append(f"Events={len(sel_event_types)} types")
if sel_risk_cats:
    filter_labels.append(f"Risk={','.join(sel_risk_cats)}")
filter_summary = " | ".join(filter_labels) if filter_labels else "Full Cohort"

filter_cache_key = (
    source_cache_key,
    cand_search.strip(),
    tuple(sel_candidates),
    tuple(sel_sessions),
    tuple(sel_event_types),
    tuple(sel_risk_cats),
)

with st.sidebar:
    _badge_cls = "badge-quarantine" if is_fallback else ("badge-simulated" if is_uploaded else "badge-live")
    _badge_txt = (
        "● FALLBACK DEMO (SYNTHETIC)"
        if is_fallback
        else ("● UPLOADED CSV BUNDLE" if is_uploaded else "● PRODUCTION CSV ACTIVE")
    )
    st.markdown(
        f"""
        <div class="sidebar-status-card">
            <span class="{_badge_cls}">{_badge_txt}</span>
            <div style="font-size:0.78rem; font-weight:600; color:#f8fafc !important; margin-top:8px;">
                {data_mode}
            </div>
            <div class="st-mono" style="font-size:0.70rem; color:#94a3b8 !important; margin-top:4px; line-height:1.45;">
                Registered: {len(candidates):,} ({len(active_cands_df)} Active / {len(no_session_cands_df)} No Session)<br>
                Filtered Sessions: {len(sessions):,} • Events: {len(events):,}
            </div>
        </div>
        <div class="sidebar-status-card" style="margin-top:8px; border-left:3px solid #00d2ff;">
            <div class="st-mono" style="font-size:0.66rem; color:#00d2ff !important; font-weight:700;">⚖️ ETHICAL &amp; DATA POLICY</div>
            <div style="font-size:0.71rem; color:#94a3b8 !important; margin-top:4px; line-height:1.4;">
                Team 4 Data Science indicators only. Missing data or synthetic benchmarks are never proof of misconduct.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# Top Command Bar
render_stitch_command_bar(
    source_label=data_mode,
    is_fallback=is_fallback,
    n_candidates=len(candidates),
    n_sessions=len(sessions),
    n_events=len(events),
    filter_summary=filter_summary,
)

# Master Session Feature Frame for Risk / Clustering / Insights Views
master_df = cached_master_frame(
    candidates,
    sessions,
    events,
    scores,
    risk,
    all_gt,
    all_ai,
    raw_dict.get("events", events),
    raw_dict.get("sessions", sessions),
    cache_key=filter_cache_key,
)


def _render_synthetic_notice_if_applicable(extra_benchmark_note: bool = False) -> None:
    """Explicitly label synthetic/demo or benchmark components (Requirement 12)."""
    if is_fallback:
        st.markdown(
            '<div class="warning-box"><strong>🧪 SYNTHETIC DEMO DATASET ACTIVE:</strong> You are viewing the baseline demo CSV bundle (<code>data/</code>, labeled <code>synthetic_test</code> / <code>demo-1.0</code>). Original production telemetry CSVs remain preserved in <code>data/external/</code>.</div>',
            unsafe_allow_html=True,
        )
    elif extra_benchmark_note:
        st.markdown(
            '<div class="benchmark-banner">🧪 SYNTHETIC BENCHMARK DATA NOTE: The CV ground-truth benchmark (<code>data/face_monitoring_ground_truth.csv</code>, N=298) and Sprint 5 stress scenarios (<code>SIMULATED_SCENARIO</code>) are explicitly separated from operational CSV telemetry.</div>',
            unsafe_allow_html=True,
        )


# =============================================================================
# 1. DASHBOARD OVERVIEW
# =============================================================================
if page_selection == "Dashboard Overview":
    render_stitch_hero(
        kicker="TEAM 4 // DATA SCIENCE COMMAND CENTER",
        title="Smart Exam Monitoring & Integrity Analytics",
        subtitle="Executive KPI telemetry, interactive Plotly diagnostics, active vs. No-Session candidate tracking, and data quality summary.",
        right_badges=[
            ("Real CSV Datasets", "st-pill-live" if not is_fallback else "st-pill-warn"),
            (f"Originals Preserved", "st-pill-cyan"),
        ],
    )
    _render_synthetic_notice_if_applicable()
    render_stitch_charter_banner()

    exec_kpis = compute_executive_kpis(master_df, events)
    dq_overall = generate_data_quality_score(events, sessions, scores, candidates)
    cov_summary = analyze_monitoring_coverage(master_df, events, all_gt, raw_dict.get("events", events))["summary"]

    r1_c1, r1_c2, r1_c3, r1_c4 = st.columns(4)
    with r1_c1:
        st.markdown(
            stitch_kpi_card_html(
                "Registered Candidates",
                f"{len(candidates):,}",
                f"{len(active_cands_df)} Active • {len(no_session_cands_df)} No Session",
                "👥",
                "#00d2ff",
            ),
            unsafe_allow_html=True,
        )
    with r1_c2:
        st.markdown(
            stitch_kpi_card_html(
                "Exam Sessions",
                f"{exec_kpis['total_sessions']:,}",
                f"High: {exec_kpis['high_risk_sessions']} | Med: {exec_kpis['medium_risk_sessions']} | Low: {exec_kpis['low_risk_sessions']}",
                "🖥️",
                "#10b981",
            ),
            unsafe_allow_html=True,
        )
    with r1_c3:
        st.markdown(
            stitch_kpi_card_html(
                "Monitoring Events",
                f"{exec_kpis['total_events']:,}",
                f"Source Total: {ev_val_summary['raw_event_count']:,} Raw / {ev_val_summary['unique_payload_event_count']:,} Unique",
                "⚡",
                "#38bdf8",
            ),
            unsafe_allow_html=True,
        )
    with r1_c4:
        st.markdown(
            stitch_kpi_card_html(
                "Avg Integrity Score",
                f"{exec_kpis['avg_integrity_score']:.2f}",
                f"DQ: {dq_overall['overall_score']}% • Cov: {cov_summary['avg_coverage_pct']:.1f}%",
                "🎯",
                "#f59e0b",
            ),
            unsafe_allow_html=True,
        )

    if master_df.empty:
        st.warning("No examination sessions match the current global filters.")
    else:
        c1, c2, c3 = st.columns([1, 1.15, 1.15])
        with c1:
            fig_donut = build_risk_distribution_donut(master_df, height=315)
            if fig_donut is not None:
                st.plotly_chart(fig_donut, width="stretch")
            else:
                st.info("No risk category data available under the active filters.")

        with c2:
            fig_hist, hist_meta = build_integrity_histogram(master_df, height=315)
            if fig_hist is not None:
                st.plotly_chart(fig_hist, width="stretch")
                if hist_meta.get("n_missing", 0) > 0:
                    st.caption(f"Excluded {hist_meta['n_missing']} session(s) with missing integrity scores.")
            else:
                st.info("No valid integrity scores available under the active filters.")

        with c3:
            hourly = analyze_hourly_patterns(events)
            fig_hr = build_hourly_activity_line(hourly, height=315)
            if fig_hr is not None:
                st.plotly_chart(fig_hr, width="stretch")
            else:
                st.info("No valid hourly timestamp events available in current filter.")

        d1, d2 = st.columns([1.05, 1.15])
        with d1:
            fig_dept_box, dept_meta = build_department_score_boxplot(master_df, height=345)
            if fig_dept_box is not None:
                st.plotly_chart(fig_dept_box, width="stretch")
                if not dept_meta.get("has_canonical_departments", False) and is_fallback:
                    st.caption("Fallback demo CSV groups sessions by `candidate_group` (`Group A/B/C`); switch to `External (Exam-monitoring-main)` to view ECE, CSE, MECH, and CIVIL.")
                elif dept_meta.get("n_excluded_missing", 0) > 0:
                    st.caption(f"Excluded {dept_meta['n_excluded_missing']} session(s) with missing integrity scores.")
            else:
                st.info("Department-wise score distribution unavailable for the active selection.")

        with d2:
            fig_sess_act, act_meta = build_session_activity_scatter(master_df, height=345)
            if fig_sess_act is not None:
                st.plotly_chart(fig_sess_act, width="stretch")
                if act_meta.get("n_dropped_missing", 0) > 0:
                    st.caption(f"Skipped {act_meta['n_dropped_missing']} session(s) missing duration or event totals.")
            else:
                st.info("Session duration vs. event scatter unavailable under the active filters.")

        cohort_ov = compute_cohort_analytics(master_df, events)["cohort_summary_df"]
        if not cohort_ov.empty:
            dept_order_ov = order_departments(cohort_ov["department"].tolist())
            fig_dept = px.bar(
                cohort_ov,
                x="department",
                y="mean_score",
                color="high_risk_pct",
                text="sessions",
                category_orders={"department": dept_order_ov},
                custom_data=[c for c in ["median_score", "total_events", "high_risk_sessions"] if c in cohort_ov.columns],
                color_continuous_scale=["#10b981", "#f59e0b", "#ef4444"],
                labels={"department": "Department / Cohort", "mean_score": "Mean Integrity Score", "high_risk_pct": "High Risk %"},
            )
            fig_dept.update_traces(
                texttemplate="%{text} sess.",
                textposition="outside",
                cliponaxis=False,
                hovertemplate=(
                    "<b>%{x}</b><br>Mean Score: %{y:.2f}<br>High Risk Share: %{marker.color:.1f}%"
                    "<br>Sessions: %{text}<extra></extra>"
                ),
            )
            style_stitch_plotly(
                fig_dept,
                height=295,
                title="Department / Cohort Mean Score & High-Risk Rate Overview",
                xaxis_title="Department / Cohort",
                yaxis_title="Mean Integrity Score",
            )
            fig_dept.update_yaxes(range=[0, max(float(cohort_ov["mean_score"].max()) * 1.18, 100)])
            st.plotly_chart(fig_dept, width="stretch")

    # Requirement 10: Dedicated separation of Candidates Without Sessions
    st.markdown("<hr style='border:0; border-top:1px solid #16253b; margin:16px 0;'>", unsafe_allow_html=True)
    col_act, col_nosess = st.columns([1.2, 1])
    with col_act:
        st.markdown(f"**Active Examined Candidates ({len(active_cands_df)} Candidates)**")
        if not active_cands_df.empty:
            act_cols = [c for c in ["candidate_id", "name", "candidate_group", "session_count", "avg_integrity_score", "raw_event_count", "highest_observed_session_risk"] if c in active_cands_df.columns]
            st.dataframe(active_cands_df[act_cols].head(200), width="stretch", hide_index=True, height=250)
        else:
            st.info("No active candidates in selection.")
    with col_nosess:
        st.markdown(f"**Candidates Without Examination Sessions (`No Session`: {len(no_session_cands_df)})**")
        if not no_session_cands_df.empty:
            ns_cols = [c for c in ["candidate_id", "name", "candidate_group", "roll_number", "candidate_status", "risk_assignment_note"] if c in no_session_cands_df.columns]
            st.dataframe(no_session_cands_df[ns_cols], width="stretch", hide_index=True, height=250)
        else:
            st.success("All registered candidates in this view have at least 1 recorded exam session (`0` No Session).")


# =============================================================================
# 2. DATASET ANALYSIS
# =============================================================================
elif page_selection == "Dataset Analysis":
    render_stitch_hero(
        kicker="MODULE 02 // DATASET ANALYSIS & SCHEMA PROFILER",
        title="Dataset Analysis & Referential Integrity Explorer",
        subtitle="Complete CSV schema inventory, 6-table harmonization matrix, Active vs. No-Session LEFT JOIN validation, and live column profiler.",
        right_badges=[(source_provenance_desc, "st-pill-cyan"), ("Original CSVs Preserved", "st-pill-live")],
    )
    _render_synthetic_notice_if_applicable()

    total_rows_all = sum(len(df) for df in raw_dict.values() if isinstance(df, pd.DataFrame))
    total_missing_raw = sum(int(df.isna().sum().sum()) for df in raw_dict.values() if isinstance(df, pd.DataFrame) and not df.empty)
    total_dups_raw = sum(int(df.duplicated().sum()) for df in raw_dict.values() if isinstance(df, pd.DataFrame) and not df.empty)

    dk1, dk2, dk3, dk4 = st.columns(4)
    with dk1:
        st.markdown(stitch_kpi_card_html("Loaded CSV Records", f"{total_rows_all:,}", f"Missing Cells (Raw): {total_missing_raw:,}", "🗄️", "#00d2ff"), unsafe_allow_html=True)
    with dk2:
        st.markdown(stitch_kpi_card_html("Exact Row Duplicates", str(total_dups_raw), "Across All Loaded CSVs", "🧬", "#10b981"), unsafe_allow_html=True)
    with dk3:
        st.markdown(stitch_kpi_card_html("Candidate LEFT JOIN", f"{rel_summary_all['active_candidates']} / {rel_summary_all['total_registered_candidates']}", f"{rel_summary_all['no_session_candidates']} No Session Candidates", "🔗", "#38bdf8"), unsafe_allow_html=True)
    with dk4:
        st.markdown(stitch_kpi_card_html("Orphan Foreign Keys", str(rel_summary_all["orphan_sessions_missing_candidate"]), f"Event Orphans: {ev_val_summary['orphan_session_events']}", "✅", "#10b981"), unsafe_allow_html=True)

    render_stitch_schema_harmonization_grid(raw_dict, audit_dict)

    st.markdown("<hr style='border:0; border-top:1px solid #16253b; margin:14px 0;'>", unsafe_allow_html=True)
    da_t1, da_t2 = st.tabs(["📂 Interactive Dataset Browser & Profiler", "👥 Candidate LEFT JOIN: Active vs. No Session"])
    with da_t1:
        dataset_map = {
            "events": "Events (events.csv)",
            "candidates": "Candidates (candidates.csv)",
            "sessions": "Sessions (sessions.csv)",
            "scores": "Scores (scores.csv)",
            "risk": "Risk (risk.csv / risk_data.csv)",
            "ai_reports": "AI Reports (ai_reports.csv / metadata)",
            "face_ground_truth": "Face Ground Truth (Synthetic CV Benchmark)",
        }
        sel_key = st.selectbox("Select CSV Table:", list(dataset_map.keys()), format_func=lambda k: dataset_map[k], key="da_sel_tbl")
        active_df = raw_dict.get(sel_key, pd.DataFrame())
        sum_dict = get_dataset_summary(active_df, dataset_map[sel_key])

        c_t, c_p = st.columns([1.8, 1])
        with c_t:
            st.markdown(f"**Raw CSV Records (`{sum_dict['rows']:,}` rows x `{sum_dict['columns']}` cols)**")
            if not active_df.empty:
                show_all = st.checkbox(f"Show all {len(active_df):,} rows (default: first 200)", value=False, key="da_show_all")
                st.dataframe(active_df if show_all else active_df.head(200), width="stretch", hide_index=True, height=340)
            else:
                st.info("Selected dataset table is empty.")
        with c_p:
            st.markdown(f"**Column Data Types, Nulls & Profiling (`Missing: {sum_dict['missing_pct']}%`)**")
            if not active_df.empty:
                st.dataframe(get_column_profiles(active_df), width="stretch", hide_index=True, height=340)

    with da_t2:
        st.markdown("**Candidate Registration vs. Examination Participation (`LEFT JOIN`)**")
        st.caption("All registered candidates are preserved. Candidates without examination sessions are explicitly labeled `No Session` with NULL/unassigned risk.")
        c_left_a, c_left_b = st.columns(2)
        with c_left_a:
            st.markdown(f"##### Active Candidates ({len(active_cands_df)})")
            st.dataframe(active_cands_df.head(200), width="stretch", hide_index=True, height=300)
        with c_left_b:
            st.markdown(f"##### Candidates Without Sessions (`No Session`: {len(no_session_cands_df)})")
            if not no_session_cands_df.empty:
                st.dataframe(no_session_cands_df, width="stretch", hide_index=True, height=300)
            else:
                st.success("No `No Session` candidates in the current dataset.")


# =============================================================================
# 3. DATA PREPROCESSING
# =============================================================================
elif page_selection == "Data Preprocessing":
    render_stitch_hero(
        kicker="MODULE 03 // VALIDATION, CLEANING & QUALITY AUDIT",
        title="Data Preprocessing, Event Collisions & Quality Matrix",
        subtitle="Non-destructive event collision flagging (preserving distinct event_ids), missing data analysis, timestamp validation, and 14-point audit.",
        right_badges=[("Originals Preserved", "st-pill-live"), ("Non-Destructive Pipeline", "st-pill-cyan")],
    )
    _render_synthetic_notice_if_applicable()

    dq_mon = build_data_quality_monitor(raw_dict, pipeline_dict, audit_dict)
    dq_score = dq_mon["dq_score"]
    miss_break = calculate_missing_data_breakdown(raw_dict)

    pk1, pk2, pk3, pk4 = st.columns(4)
    with pk1:
        st.markdown(stitch_kpi_card_html("Overall Data Quality", f"{dq_score['overall_score']}%", f"Completeness: {dq_score['completeness_score']}%", "🛡️", "#10b981"), unsafe_allow_html=True)
    with pk2:
        st.markdown(stitch_kpi_card_html("Raw vs Unique Events", f"{ev_val_summary['raw_event_count']:,} / {ev_val_summary['unique_payload_event_count']:,}", f"All {ev_val_summary['unique_event_id_count']:,} event_ids kept", "🧬", "#00d2ff"), unsafe_allow_html=True)
    with pk3:
        st.markdown(stitch_kpi_card_html("Repeated Heartbeats", str(ev_val_summary["repeated_heartbeat_count"]), f"Unique Heartbeats: {ev_val_summary['unique_heartbeat_count']:,}", "💓", "#f59e0b"), unsafe_allow_html=True)
    with pk4:
        st.markdown(stitch_kpi_card_html("Missing End Timestamps", str(sess_val_summary.get("missing_end_time_raw", 0)), f"Out-of-Window Events: {ev_val_summary['out_of_session_window_events']}", "⏱️", "#38bdf8"), unsafe_allow_html=True)

    dp_t1, dp_t2, dp_t3 = st.tabs(["🧹 Pre vs. Post Cleaning & Missing/Duplicates", "💓 Event Collisions (Raw vs. Unique)", "✅ 14-Point Systematic Audit"])
    with dp_t1:
        col_th, col_ms = st.columns([1.2, 1])
        with col_th:
            st.markdown("**Pre-Cleaning vs. Post-Cleaning Health Across Datasets**")
            st.dataframe(dq_mon["table_health_df"], width="stretch", hide_index=True, height=260)
        with col_ms:
            st.markdown("**Raw Missing Value Breakdown**")
            if not miss_break.empty:
                st.dataframe(miss_break, width="stretch", hide_index=True, height=260)
            else:
                st.success("Zero missing cells in the active dataset tables.")
        st.markdown("**Inconsistency & Structural Anomaly Resolution Ledger**")
        st.dataframe(dq_mon["inconsistency_df"], width="stretch", hide_index=True)

    with dp_t2:
        st.markdown("**Non-Destructive Event Collision Analysis (No `event_id` Deleted)**")
        coll_df = ev_val_res["collision_by_event_type"]
        c_tbl, c_cht = st.columns([1.15, 1])
        with c_tbl:
            st.dataframe(coll_df, width="stretch", hide_index=True, height=280)
        with c_cht:
            if not coll_df.empty:
                m_coll = coll_df.melt(
                    id_vars=["event_type_raw"],
                    value_vars=["raw_event_count", "unique_payload_count", "repeated_heartbeat_count"],
                    var_name="Metric",
                    value_name="Count",
                )
                m_coll["Metric"] = m_coll["Metric"].map(
                    {
                        "raw_event_count": "Raw Events",
                        "unique_payload_count": "Unique Payload Events",
                        "repeated_heartbeat_count": "Repeated Heartbeats",
                    }
                )
                fig_coll = px.bar(
                    m_coll,
                    x="event_type_raw",
                    y="Count",
                    color="Metric",
                    barmode="group",
                    color_discrete_map={
                        "Raw Events": "#00d2ff",
                        "Unique Payload Events": "#10b981",
                        "Repeated Heartbeats": "#f59e0b",
                    },
                )
                fig_coll.update_traces(hovertemplate="<b>%{x}</b><br>%{fullData.name}: %{y:,}<extra></extra>")
                style_stitch_plotly(
                    fig_coll,
                    height=310,
                    title="Event Collisions: Raw vs. Unique Payloads",
                    xaxis_title="Raw Event Type",
                    yaxis_title="Event Count",
                    legend_horizontal=True,
                )
                st.plotly_chart(fig_coll, width="stretch")
            else:
                st.info("No event collision summary available for this dataset.")

    with dp_t3:
        st.markdown("**14-Point Systematic Quality Audit Matrix**")
        render_stitch_14pt_audit_matrix(dq_mon["checklist_df"])
        st.dataframe(dq_score["dimensions_table"], width="stretch", hide_index=True)


# =============================================================================
# 4. EVENT ANALYSIS
# =============================================================================
elif page_selection == "Event Analysis":
    render_stitch_hero(
        kicker="MODULE 04 // TELEMETRY EVENT & PATTERN ANALYTICS",
        title="Event Distribution, Suspicious Patterns & Face Benchmark",
        subtitle="Interactive event frequency & severity diagnostics, vectorized multi-indicator pattern flags, and seeded CV benchmark metrics.",
        right_badges=[("Vectorized Detection", "st-pill-live"), ("Non-Punitive Indicators", "st-pill-cyan")],
    )
    _render_synthetic_notice_if_applicable(extra_benchmark_note=True)

    dist_res = analyze_event_distributions(events)
    sev_df = analyze_event_severities(events)
    if not isinstance(sev_df, pd.DataFrame):
        sev_df = pd.DataFrame()
    freq_tbl = dist_res.get("frequency_table", pd.DataFrame())
    norm_cnt = int(dist_res.get("specific_counts", {}).get("normal_activity", 0))
    flag_cnt = max(len(events) - norm_cnt, 0)
    crit_tier2_cnt = (
        int(sev_df.loc[sev_df["severity_code"] == 2, "count"].sum())
        if (not sev_df.empty and "severity_code" in sev_df.columns and "count" in sev_df.columns)
        else 0
    )

    ek1, ek2, ek3, ek4 = st.columns(4)
    with ek1:
        st.markdown(stitch_kpi_card_html("Filtered Events", f"{len(events):,}", f"{len(freq_tbl)} Distinct Categories", "📡", "#00d2ff"), unsafe_allow_html=True)
    with ek2:
        st.markdown(stitch_kpi_card_html("Normal Heartbeats", f"{norm_cnt:,}", "Severity Tier 0 Baseline", "💚", "#10b981"), unsafe_allow_html=True)
    with ek3:
        st.markdown(stitch_kpi_card_html("Non-Normal Flags", f"{flag_cnt:,}", f"Critical Tier 2: {crit_tier2_cnt:,}", "🚩", "#ef4444"), unsafe_allow_html=True)
    with ek4:
        st.markdown(stitch_kpi_card_html("Sessions Covered", f"{events['session_id'].nunique() if not events.empty else 0}", f"Filter: {filter_summary}", "🖥️", "#38bdf8"), unsafe_allow_html=True)

    ev_t1, ev_t2, ev_t3 = st.tabs(["📡 Event Frequency, Severity & Intensity Heatmap", "🚨 Suspicious Patterns & Forensics Drawer", "👤 Face Monitoring Benchmark (Synthetic Seed 42)"])
    with ev_t1:
        ec1, ec2 = st.columns([1, 1.25])
        with ec1:
            fig_ev_donut = build_event_category_donut(freq_tbl, height=340)
            if fig_ev_donut is not None:
                st.plotly_chart(fig_ev_donut, width="stretch")
            else:
                st.info("No event records match current filter for Event Category Distribution.")
        with ec2:
            fig_ev_bar = build_event_frequency_bar(freq_tbl, height=340)
            if fig_ev_bar is not None:
                st.plotly_chart(fig_ev_bar, width="stretch")
            else:
                st.info("No event records match current filter for Event Frequency Comparison.")

        ec3, ec4 = st.columns([1, 1.35])
        with ec3:
            fig_sv = build_severity_tier_donut(sev_df, height=340)
            if fig_sv is not None:
                st.plotly_chart(fig_sv, width="stretch")
            else:
                st.info("No severity tier records match current filter.")
        with ec4:
            fig_ev_hm = build_event_intensity_heatmap(events, sessions, candidates, height=340)
            if fig_ev_hm is not None:
                st.plotly_chart(fig_ev_hm, width="stretch")
            else:
                st.info("No Department x Event Category intensity data available under active filters.")

        st.markdown("**Event Category Frequency Table**")
        if not freq_tbl.empty:
            st.dataframe(freq_tbl, width="stretch", hide_index=True)
        else:
            st.info("No event records available under current filters.")

    with ev_t2:
        render_stitch_charter_banner()
        with st.expander("⚙️ Configure Pattern Sensitivity Thresholds", expanded=False):
            tc1, tc2, tc3 = st.columns(3)
            tab_th = tc1.slider("Tab Switches >=", 1, 10, 3, key="ev_tab_th")
            face_th = tc2.slider("Face Absences >=", 1, 10, 2, key="ev_face_th")
            foc_th = tc3.slider("Focus Losses >=", 1, 10, 2, key="ev_foc_th")

        t_pat = time.perf_counter()
        susp_df = detect_suspicious_patterns(events, sessions, tab_th, face_th, foc_th)
        pat_ms = (time.perf_counter() - t_pat) * 1000.0
        render_stitch_pattern_cards(
            [
                {"code": "PATTERN #1", "title": "Tab Switching", "description": "Repeated app/tab focus switches.", "count": int(susp_df["repeated_tab_switches"].sum()) if not susp_df.empty else 0, "rule": f">= {tab_th}", "accent": "#00d2ff"},
                {"code": "PATTERN #2", "title": "Camera Absence", "description": "Repeated face-not-visible periods.", "count": int(susp_df["repeated_face_absences"].sum()) if not susp_df.empty else 0, "rule": f">= {face_th}", "accent": "#ef4444"},
                {"code": "PATTERN #3", "title": "Focus Disruption", "description": "Repeated gaze/blur interruptions.", "count": int(susp_df["repeated_focus_losses"].sum()) if not susp_df.empty else 0, "rule": f">= {foc_th}", "accent": "#f59e0b"},
                {"code": "PATTERN #4", "title": "Multi-Vector Combo", "description": f"Concurrent triggers ({pat_ms:.1f} ms).", "count": int(susp_df["unusual_event_combination"].sum()) if not susp_df.empty else 0, "rule": "Composite", "accent": "#10b981"},
            ]
        )
        st.dataframe(susp_df.head(200), width="stretch", hide_index=True, height=260)
        render_stitch_session_forensics_drawer(
            sessions, events, scores, risk, candidates,
            candidate_session_ids=susp_df["session_id"].astype(str).tolist() if not susp_df.empty else None,
            key_prefix="ev_forensics",
        )

    with ev_t3:
        st.markdown('<span class="st-pill-cyan">SYNTHETIC SEED 42 CV BENCHMARK</span>', unsafe_allow_html=True)
        face_freq = analyze_face_frequencies(events, all_gt)
        abs_dur = analyze_absence_durations(events, all_gt)
        f_eval = evaluate_face_detection_accuracy(all_gt)
        f_light = compare_lighting_conditions(all_gt)
        c_cm, c_q = st.columns([1.35, 1])
        with c_cm:
            if f_eval["reliable"]:
                render_stitch_confusion_quadrants(f_eval)
            else:
                st.warning(f_eval["message"])
        with c_q:
            render_stitch_dropout_quarantine_card(all_gt, abs_dur)
        if f_light is not None and not f_light.empty:
            st.markdown("**Lighting Impact & Limitations**")
            st.dataframe(f_light, width="stretch", hide_index=True)
        st.dataframe(generate_model_limitations_report()["limitations_table"], width="stretch", hide_index=True)


# =============================================================================
# 5. STATISTICAL ANALYSIS
# =============================================================================
elif page_selection == "Statistical Analysis":
    render_stitch_hero(
        kicker="MODULE 05 // PARAMETRIC, CORRELATION & OUTLIER RIGOR",
        title="Statistical Distribution, Goodness-of-Fit & Outlier Analysis",
        subtitle="Chi-Square event uniformity testing, Tukey IQR vs. Z-Score consensus outliers, Pearson correlations, and quartile score modeling.",
        right_badges=[("SciPy Stats", "st-pill-cyan"), ("Dual-Method Outliers", "st-pill-live")],
    )

    chi_res = render_stitch_gof_charts(events)
    st.info(chi_res["interpretation"])

    st_t1, st_t2, st_t3 = st.tabs(["📊 Score Stats & Correlations", "🔎 Dual-Method Outlier Detection (IQR + Z-Score)", "📋 Descriptive Summary"])
    with st_t1:
        d_stats = cached_dist_stats(scores, cache_key=filter_cache_key)
        sk1, sk2, sk3, sk4, sk5 = st.columns(5)
        with sk1:
            st.markdown(stitch_kpi_card_html("Sample Size (N)", str(d_stats["total_records"]), "Scored Sessions", "📏", "#00d2ff"), unsafe_allow_html=True)
        with sk2:
            st.markdown(stitch_kpi_card_html("Mean / Median", f"{d_stats['mean']:.1f} / {d_stats['median']:.1f}", f"SD: {d_stats['std']:.2f}", "📈", "#10b981"), unsafe_allow_html=True)
        with sk3:
            st.markdown(stitch_kpi_card_html("IQR Spread", f"{d_stats['iqr']:.2f}", f"Q1: {d_stats['q1']:.1f} | Q3: {d_stats['q3']:.1f}", "📦", "#38bdf8"), unsafe_allow_html=True)
        with sk4:
            st.markdown(stitch_kpi_card_html("Skewness", f"{d_stats['skewness']:.3f}", "Tail Asymmetry", "〰️", "#f59e0b"), unsafe_allow_html=True)
        with sk5:
            st.markdown(stitch_kpi_card_html("Excess Kurtosis", f"{d_stats['kurtosis']:.3f}", "Distribution Peakedness", "📐", "#94a3b8"), unsafe_allow_html=True)

        sc_l, sc_r = st.columns(2)
        with sc_l:
            if not scores.empty and "integrity_score" in scores.columns:
                sc_valid = scores.copy()
                sc_valid["integrity_score"] = pd.to_numeric(sc_valid["integrity_score"], errors="coerce")
                sc_valid = sc_valid.dropna(subset=["integrity_score"])
                if not sc_valid.empty:
                    fig_box = px.box(
                        sc_valid,
                        y="integrity_score",
                        points="outliers",
                        hover_data=[c for c in ["session_id", "behavior_score", "attention_score"] if c in sc_valid.columns],
                        color_discrete_sequence=["#00d2ff"],
                        labels={"integrity_score": "Integrity Score (0–100)"},
                    )
                    fig_box.update_traces(line=dict(width=2), marker=dict(color="#ef4444", size=7))
                    style_stitch_plotly(
                        fig_box,
                        height=315,
                        title="Integrity Score Box Plot (Median, Quartiles & Outliers)",
                        yaxis_title="Integrity Score (0–100)",
                    )
                    st.plotly_chart(fig_box, width="stretch")
                else:
                    st.info("No numeric integrity scores available for box plot.")
            else:
                st.info("No integrity score records available under current filters.")
        with sc_r:
            f_mat = build_outlier_feature_matrix(sessions, events, scores)
            corr_m = compute_correlation_analysis(f_mat)
            if not corr_m.empty:
                fig_hm = px.imshow(
                    corr_m.round(2),
                    text_auto=".2f",
                    zmin=-1,
                    zmax=1,
                    aspect="auto",
                    color_continuous_scale=[[0.0, "#ef4444"], [0.5, "#0d1c33"], [1.0, "#00d2ff"]],
                )
                fig_hm.update_traces(hovertemplate="<b>%{y} × %{x}</b><br>Pearson r: %{z:.3f}<extra></extra>")
                style_stitch_plotly(fig_hm, height=315, title="Numerical Feature Correlation Matrix (Pearson r)")
                fig_hm.update_xaxes(tickangle=-25)
                st.plotly_chart(fig_hm, width="stretch")
            else:
                st.info("Insufficient variance for correlation matrix under current filters.")

    with st_t2:
        render_stitch_outlier_workbench(sessions, events, scores, candidates, risk, key_prefix="stat_outlier")

    with st_t3:
        desc = compute_descriptive_statistics(sessions, events, scores)
        st.dataframe(desc["summary_table"], width="stretch", hide_index=True)
        st.dataframe(d_stats["frequency_table"], width="stretch", hide_index=True)


# =============================================================================
# 6. RISK SCORE ANALYSIS
# =============================================================================
elif page_selection == "Risk Score Analysis":
    render_stitch_hero(
        kicker="MODULE 06 // CONFIGURABLE RISK ENGINE & VALIDATION",
        title="Multi-Factor Risk Score Analysis & Primary/Reference Audit",
        subtitle="Weighted behavioral indicator scoring (0–100), indicator waterfall decomposition, Primary data/risk.csv S010 validation, and No-Session separation.",
        right_badges=[("Human Review Mandate: 100%", "st-pill-live"), ("No Invented Thresholds", "st-pill-cyan")],
    )
    render_stitch_charter_banner()

    def _apply_risk_preset() -> None:
        preset = st.session_state.get("rk_preset_choice", "Standard Institutional")
        presets = {
            "Standard Institutional": _DEFAULT_WEIGHTS,
            "Tab & Focus Strict": {"tab_switch_freq": 0.35, "focus_loss_freq": 0.25, "face_absence_duration": 0.15, "unusual_event_count": 0.15, "session_data_quality": 0.10},
            "Camera-Tolerant": {"tab_switch_freq": 0.30, "focus_loss_freq": 0.25, "face_absence_duration": 0.10, "unusual_event_count": 0.25, "session_data_quality": 0.10},
        }
        chosen = presets.get(preset, _DEFAULT_WEIGHTS)
        st.session_state["rk_w_tab"] = float(chosen["tab_switch_freq"])
        st.session_state["rk_w_focus"] = float(chosen["focus_loss_freq"])
        st.session_state["rk_w_face"] = float(chosen["face_absence_duration"])
        st.session_state["rk_w_unusual"] = float(chosen["unusual_event_count"])
        st.session_state["rk_w_dq"] = float(chosen["session_data_quality"])

    for state_k, w_key in [
        ("rk_w_tab", "tab_switch_freq"),
        ("rk_w_focus", "focus_loss_freq"),
        ("rk_w_face", "face_absence_duration"),
        ("rk_w_unusual", "unusual_event_count"),
        ("rk_w_dq", "session_data_quality"),
    ]:
        if state_k not in st.session_state:
            st.session_state[state_k] = float(_DEFAULT_WEIGHTS[w_key])

    c_cal, c_wf = st.columns([1.15, 1])
    with c_cal:
        st.markdown("**🎛️ Multi-Factor Risk Weight Calibration Console**")
        st.selectbox("Preset Configuration:", ["Standard Institutional", "Tab & Focus Strict", "Camera-Tolerant"], key="rk_preset_choice", on_change=_apply_risk_preset)
        w1 = st.slider("1. Tab Switching Frequency (w1)", 0.0, 0.6, key="rk_w_tab", step=0.05)
        w2 = st.slider("2. Window Focus Loss (w2)", 0.0, 0.6, key="rk_w_focus", step=0.05)
        w3 = st.slider("3. Face Absence Duration (w3)", 0.0, 0.6, key="rk_w_face", step=0.05)
        w4 = st.slider("4. Unusual Event Count (w4)", 0.0, 0.6, key="rk_w_unusual", step=0.05)
        w5 = st.slider("5. Session Data Quality Gaps (w5)", 0.0, 0.6, key="rk_w_dq", step=0.05)
        total_w = round(w1 + w2 + w3 + w4 + w5, 4)
        st.markdown(
            f'<span class="{"st-pill-live" if abs(total_w - 1.0) < 1e-6 else "st-pill-warn"}">Weights Sum = {total_w:.2f}</span>',
            unsafe_allow_html=True,
        )
        cfg = {"tab_switch_freq": w1, "focus_loss_freq": w2, "face_absence_duration": w3, "unusual_event_count": w4, "session_data_quality": w5}
        rk_scored = compute_risk_scores(sessions, events, scores, config=cfg)
        rk_dist = get_risk_distribution(rk_scored)
        counts_map = rk_dist.get("counts", {})
        pcts_map = rk_dist.get("percentages", {})

    with c_wf:
        k1, k2, k3 = st.columns(3)
        with k1:
            st.markdown(stitch_kpi_card_html("Low (0–33)", str(counts_map.get("Low", 0)), f"{pcts_map.get('Low', 0.0)}%", "✅", "#10b981"), unsafe_allow_html=True)
        with k2:
            st.markdown(stitch_kpi_card_html("Medium (34–66)", str(counts_map.get("Medium", 0)), f"{pcts_map.get('Medium', 0.0)}%", "⚠️", "#f59e0b"), unsafe_allow_html=True)
        with k3:
            st.markdown(stitch_kpi_card_html("High (67–100)", str(counts_map.get("High", 0)), f"{pcts_map.get('High', 0.0)}%", "🚨", "#ef4444"), unsafe_allow_html=True)

        if not rk_scored.empty:
            sorted_r = rk_scored.sort_values("weighted_risk_score", ascending=False)
            sel_sid = st.selectbox("Session Indicator Waterfall:", sorted_r["session_id"].astype(str).tolist()[:150], key="rk_sel_sid")
            contrib_df = get_indicator_contributions(sorted_r[sorted_r["session_id"].astype(str) == str(sel_sid)], config=cfg)
            if not contrib_df.empty:
                contrib_df["pts"] = (contrib_df["normalized_value"] * contrib_df["weight"]).round(2)
                total_pt = float(sorted_r.loc[sorted_r["session_id"].astype(str) == str(sel_sid), "weighted_risk_score"].iloc[0])
                fig_wf = go.Figure(
                    go.Waterfall(
                        orientation="v",
                        measure=["relative"] * len(contrib_df) + ["total"],
                        x=[n.replace("_", " ").title() for n in contrib_df["indicator_name"]] + ["Total Weighted Risk"],
                        y=contrib_df["pts"].tolist() + [0.0],
                        text=[f"+{v:.1f}" for v in contrib_df["pts"]] + [f"{total_pt:.1f}"],
                        textposition="outside",
                        increasing={"marker": {"color": "#00d2ff"}},
                        totals={"marker": {"color": "#10b981" if total_pt <= 33 else ("#f59e0b" if total_pt <= 66 else "#ef4444")}},
                        hovertemplate="<b>%{x}</b><br>Contribution: %{y:.2f} pts<extra></extra>",
                    )
                )
                style_stitch_plotly(
                    fig_wf,
                    height=305,
                    title=f"Session {sel_sid} Risk Factor Decomposition",
                    xaxis_title="Behavioral Risk Indicator",
                    yaxis_title="Weighted Points",
                )
                fig_wf.update_yaxes(range=[0, max(total_pt * 1.22, 15)])
                st.plotly_chart(fig_wf, width="stretch")

    rk_intel = build_risk_intelligence(master_df)
    r_p1, r_p2 = st.columns(2)
    with r_p1:
        ir_df = master_df.dropna(subset=["integrity_score", "weighted_risk_score"]).copy() if not master_df.empty else pd.DataFrame()
        if not ir_df.empty:
            fig_ir = px.scatter(
                ir_df,
                x="integrity_score",
                y="weighted_risk_score",
                color="risk_level",
                color_discrete_map=RISK_PALETTE,
                category_orders={"risk_level": ["Low", "Medium", "High", "Unknown"]},
                hover_data=["session_id", "candidate_id", "department", "total_events"],
                labels={"integrity_score": "Integrity Score (0–100)", "weighted_risk_score": "Weighted Risk Score (0–100)", "risk_level": "Risk Category"},
            )
            fig_ir.update_traces(marker=dict(size=9, opacity=0.86, line=dict(width=1, color="#060e1a")))
            style_stitch_plotly(
                fig_ir,
                height=305,
                title="Integrity Score vs. Weighted Behavioral Risk",
                xaxis_title="Integrity Score (0–100)",
                yaxis_title="Weighted Risk Score (0–100)",
                legend_horizontal=True,
            )
            st.plotly_chart(fig_ir, width="stretch")
        else:
            st.info("No session score pairs available under current filters.")
    with r_p2:
        st.markdown("**Primary (`data/risk.csv`) vs. Reference (`data/external/risk_data.csv`) & `S010` Audit**")
        pvref = cached_primary_vs_ref_risk()
        st.dataframe(pvref["comparison_table"], width="stretch", hide_index=True, height=280)

    s010 = pvref["summary"]["s010_record"]
    with st.expander("🔍 Investigated Exception: Session S010 Interrupted Escalation (`data/risk.csv`)", expanded=False):
        st.write(
            f"**Session `S010`** (`candidate_id = {s010['candidate_id']}`, `status = {s010['status']}`, "
            f"`integrity_score = {s010['integrity_score']}`) is labeled **`{s010['risk_level']}`** in primary `data/risk.csv` "
            f"whereas the `<65 / [65, 80) / >=80` cutoff predicts **`{s010['baseline_spec_65_80']}`** (the other 19/20 interrupted sessions follow `<65 / >=80`). "
            f"Weighted behavioral score = `{s010['weighted_risk_score']}` (`{s010['weighted_model_risk_category']}`)."
        )
        st.dataframe(pvref["interrupted_audit"].head(20), width="stretch", hide_index=True)

    # Cohort-level Behavioral Risk Factor Contribution & Timestamp Risk Trends
    st.markdown("<hr style='border:0; border-top:1px solid #16253b; margin:14px 0;'>", unsafe_allow_html=True)
    rk_fcol, rk_tcol = st.columns(2)
    with rk_fcol:
        fc_df = rk_intel.get("factor_contribution", pd.DataFrame())
        if not fc_df.empty:
            fig_fc = px.bar(
                fc_df,
                x="Relative Share (%)",
                y="Risk Factor",
                orientation="h",
                color="Risk Factor",
                text="Relative Share (%)",
                custom_data=["Weight", "Total Raw Incidents", "Mean Weighted Contribution"],
                color_discrete_sequence=CLUSTER_PALETTE,
                labels={"Relative Share (%)": "Cohort Contribution Share (%)", "Risk Factor": "Behavioral Risk Indicator"},
            )
            fig_fc.update_traces(
                texttemplate="%{text:.1f}%",
                textposition="outside",
                cliponaxis=False,
                hovertemplate=(
                    "<b>%{y}</b><br>Relative Share: %{x:.2f}%<br>"
                    "Weight: %{customdata[0]:.2f}<br>Raw Incidents: %{customdata[1]:,.0f}<br>"
                    "Mean Weighted Pts: %{customdata[2]:.2f}<extra></extra>"
                ),
            )
            style_stitch_plotly(
                fig_fc,
                height=315,
                title="Cohort Risk Factor Contribution Share (%)",
                xaxis_title="Relative Weighted Share (%)",
                yaxis_title="",
            )
            fig_fc.update_layout(showlegend=False)
            max_share = float(fc_df["Relative Share (%)"].max()) if not fc_df.empty else 50.0
            fig_fc.update_xaxes(range=[0, max(max_share * 1.22, 20.0)])
            st.plotly_chart(fig_fc, width="stretch")
        else:
            st.info("No cohort risk factor contributions available under current filters.")

    with rk_tcol:
        rt_df = rk_intel.get("risk_trend", pd.DataFrame())
        if not rt_df.empty and len(rt_df) >= 2:
            fig_rt = go.Figure()
            fig_rt.add_trace(
                go.Scatter(
                    x=rt_df["time_bucket"].astype(str),
                    y=rt_df["avg_integrity_score"],
                    name="Avg Integrity Score",
                    mode="lines+markers",
                    line=dict(color="#10b981", width=3),
                    marker=dict(size=7, color="#10b981"),
                    hovertemplate="<b>%{x}</b><br>Avg Integrity Score: %{y:.2f}<extra></extra>",
                )
            )
            fig_rt.add_trace(
                go.Scatter(
                    x=rt_df["time_bucket"].astype(str),
                    y=rt_df["avg_weighted_risk"],
                    name="Avg Weighted Risk",
                    mode="lines+markers",
                    line=dict(color="#00d2ff", width=2.5),
                    marker=dict(size=7, color="#00d2ff"),
                    hovertemplate="<b>%{x}</b><br>Avg Weighted Risk: %{y:.2f}<extra></extra>",
                )
            )
            fig_rt.add_trace(
                go.Bar(
                    x=rt_df["time_bucket"].astype(str),
                    y=rt_df["high_risk_count"],
                    name="High Risk Sessions",
                    marker_color="rgba(239, 68, 68, 0.45)",
                    yaxis="y2",
                    hovertemplate="<b>%{x}</b><br>High Risk Sessions: %{y}<extra></extra>",
                )
            )
            style_stitch_plotly(
                fig_rt,
                height=315,
                title="Risk & Integrity Score Trend Across Exam Timestamps",
                xaxis_title="Timestamp Window",
                yaxis_title="Score (0–100)",
                legend_horizontal=True,
            )
            fig_rt.update_layout(
                yaxis2=dict(
                    title=dict(text="High Risk Count", font=dict(color="#fca5a5", size=11)),
                    overlaying="y",
                    side="right",
                    showgrid=False,
                    tickfont=dict(color="#fca5a5", size=10),
                )
            )
            st.plotly_chart(fig_rt, width="stretch")
        else:
            st.info("Timestamp-supported risk trend requires at least 2 distinct exam date/hour buckets in the active filter.")

    with st.expander("🔥 Department × Risk Indicator Heatmap & Prioritized Review Queue", expanded=False):
        hm_c, rq_c = st.columns([1, 1.35])
        with hm_c:
            hm_rk = rk_intel.get("risk_heatmap_df", pd.DataFrame())
            if not hm_rk.empty:
                fig_rhm = px.imshow(
                    hm_rk,
                    text_auto=".1f",
                    aspect="auto",
                    color_continuous_scale="YlOrRd",
                    labels=dict(x="Risk Indicator", y="Department", color="Mean Norm. Intensity"),
                )
                style_stitch_plotly(fig_rhm, height=290, title="Department × Risk Factor Mean Intensity")
                st.plotly_chart(fig_rhm, width="stretch")
            else:
                st.info("Department risk factor matrix unavailable for active filters.")
        with rq_c:
            rq_df = rk_intel.get("review_queue", pd.DataFrame())
            st.markdown(f"**Prioritized Human Proctor Review Queue ({len(rq_df)} sessions)**")
            if not rq_df.empty:
                st.dataframe(rq_df.head(150), width="stretch", hide_index=True, height=245)
                st.download_button(
                    "⬇️ Download Risk Review Queue (CSV)",
                    data=export_dataframe_csv_bytes(rq_df),
                    file_name="team4_risk_review_queue.csv",
                    mime="text/csv",
                    key="rk_dl_queue",
                )
            else:
                st.info("No sessions match the current filter criteria.")

    cand_rk_sum = get_risk_summary_by_candidate(rk_scored)
    c_r1, c_r2 = st.columns([1.3, 1])
    with c_r1:
        st.markdown("**Active Candidate Risk Summary**")
        st.dataframe(cand_rk_sum.head(200), width="stretch", hide_index=True, height=240)
    with c_r2:
        st.markdown(f"**Excluded From Risk Assignment (`No Session`: {len(no_session_cands_df)})**")
        if not no_session_cands_df.empty:
            st.dataframe(no_session_cands_df[["candidate_id", "candidate_status", "risk_assignment_note"]], width="stretch", hide_index=True, height=240)
        else:
            st.success("All active candidates in current view have session risk evaluations.")


# =============================================================================
# 7. SENSITIVITY ANALYSIS
# =============================================================================
elif page_selection == "Sensitivity Analysis":
    render_stitch_hero(
        kicker="MODULE 07 // SPRINT 5 SENSITIVITY & CALIBRATION",
        title="Weight Sensitivity, Threshold Sweeps & Scenario Calibration",
        subtitle="Test weight elasticity, inspect High/Low threshold sweeps across cohorts, and evaluate synthetic stress scenarios.",
        right_badges=[("Weight Elasticity", "st-pill-cyan"), ("Threshold Sweeps", "st-pill-live")],
    )

    st_w, st_th, st_sc = st.tabs(["⚖️ Behavioral Weight Sensitivity", "🎯 Threshold Boundary Sweeps", "🧪 Synthetic Scenarios (SIMULATED_SCENARIO) & Calibration"])
    with st_w:
        render_stitch_charter_banner(
            title="Ethical Sensitivity Constraint",
            badge="TECHNICAL GAPS UNPENALIZED",
            body="Missing camera frames are isolated and never enter weight sensitivity penalty calculations.",
        )
        wc1, wc2, wc3, wc4, wc5 = st.columns(5)
        sw_tab = wc1.slider("Tab Switch", 0.0, 1.0, float(DEFAULT_EVENT_WEIGHTS["tab_switch"]), 0.05, key="sens_w_tab")
        sw_foc = wc2.slider("Focus Lost", 0.0, 1.0, float(DEFAULT_EVENT_WEIGHTS["focus_lost"]), 0.05, key="sens_w_foc")
        sw_face = wc3.slider("Face Absent", 0.0, 1.0, float(DEFAULT_EVENT_WEIGHTS["face_not_visible"]), 0.05, key="sens_w_face")
        sw_multi = wc4.slider("Multi-Face", 0.0, 1.0, float(DEFAULT_EVENT_WEIGHTS["multiple_faces"]), 0.05, key="sens_w_multi")
        sw_rep = wc5.slider("Repeated Flags", 0.0, 1.0, float(DEFAULT_EVENT_WEIGHTS["repeated_suspicious"]), 0.05, key="sens_w_rep")

        w_sens = cached_weight_sensitivity(
            sessions, events, scores,
            weights_tuple=(("tab_switch", sw_tab), ("focus_lost", sw_foc), ("face_not_visible", sw_face), ("multiple_faces", sw_multi), ("repeated_suspicious", sw_rep)),
            cache_key=filter_cache_key,
        )
        sm = w_sens["summary_metrics"]
        k1, k2, k3, k4 = st.columns(4)
        with k1:
            st.markdown(stitch_kpi_card_html("Category Shifts", str(sm.get("sessions_with_category_shift", 0)), f"{sm.get('shift_percentage', 0):.1f}% shifted", "🔀", "#ef4444"), unsafe_allow_html=True)
        with k2:
            st.markdown(stitch_kpi_card_html("Mean Abs Score Δ", f"{sm.get('mean_absolute_score_diff', 0):.2f}", "Points delta", "📏", "#f59e0b"), unsafe_allow_html=True)
        with k3:
            st.markdown(stitch_kpi_card_html("Original Mean", f"{sm.get('average_original_score', 0):.1f}", "Default Weights", "📌", "#00d2ff"), unsafe_allow_html=True)
        with k4:
            st.markdown(stitch_kpi_card_html("Updated Mean", f"{sm.get('average_updated_score', 0):.1f}", "Simulated Weights", "🧪", "#10b981"), unsafe_allow_html=True)

        p1, p2 = st.columns([1.2, 1])
        with p1:
            if not w_sens["comparison_df"].empty:
                fig_par = px.scatter(
                    w_sens["comparison_df"],
                    x="original_score",
                    y="updated_score",
                    color="category_change",
                    opacity=0.85,
                    color_discrete_sequence=CLUSTER_PALETTE,
                    labels={"original_score": "Baseline Score", "updated_score": "Recalculated Score", "category_change": "Tier Shift"},
                )
                fig_par.update_traces(marker=dict(size=9, line=dict(width=1, color="#060e1a")))
                fig_par.add_shape(type="line", x0=0, y0=0, x1=100, y1=100, line=dict(dash="dash", color="#64748b"))
                style_stitch_plotly(
                    fig_par,
                    height=315,
                    title="Baseline vs. Simulated Weight Integrity Scores",
                    xaxis_title="Original Integrity Score",
                    yaxis_title="Updated Integrity Score",
                    legend_horizontal=True,
                )
                st.plotly_chart(fig_par, width="stretch")
            else:
                st.info("No score comparisons available under active filter.")
        with p2:
            if not w_sens["comparison_df"].empty:
                fig_df = px.histogram(
                    w_sens["comparison_df"],
                    x="score_difference",
                    nbins=15,
                    color_discrete_sequence=["#00d2ff"],
                    labels={"score_difference": "Score Change (Updated - Original)"},
                )
                style_stitch_plotly(
                    fig_df,
                    height=315,
                    title="Distribution of Score Deltas Under New Weights",
                    xaxis_title="Score Change (Points)",
                    yaxis_title="Session Count",
                )
                st.plotly_chart(fig_df, width="stretch")

    with st_th:
        th1, th2 = st.columns(2)
        h_cut = th1.slider("High Risk Cutoff (< Threshold)", 30.0, 70.0, 50.0, 2.5, key="sens_h_cut")
        l_cut = th2.slider("Low Risk Cutoff (>= Threshold)", 65.0, 95.0, 80.0, 2.5, key="sens_l_cut")
        if h_cut >= l_cut:
            st.error("High-risk cutoff must be strictly below the low-risk cutoff.")
        else:
            th_out = cached_threshold_sensitivity(scores, sessions, low_th=l_cut, high_th=h_cut, cache_key=filter_cache_key)
            tk1, tk2, tk3 = st.columns(3)
            with tk1:
                st.markdown(stitch_kpi_card_html("Low Risk", str(th_out["session_counts"]["Low"]), f"{th_out['session_percentages']['Low']}%", "✅", "#10b981"), unsafe_allow_html=True)
            with tk2:
                st.markdown(stitch_kpi_card_html("Medium Risk", str(th_out["session_counts"]["Medium"]), f"{th_out['session_percentages']['Medium']}%", "⚠️", "#f59e0b"), unsafe_allow_html=True)
            with tk3:
                st.markdown(stitch_kpi_card_html("High Risk", str(th_out["session_counts"]["High"]), f"{th_out['session_percentages']['High']}%", "🚨", "#ef4444"), unsafe_allow_html=True)

            sweep_df = th_out.get("sweep_curve", pd.DataFrame())
            if sweep_df is not None and not sweep_df.empty:
                y_col = "High Risk (%)" if "High Risk (%)" in sweep_df.columns else ("High_Pct" if "High_Pct" in sweep_df.columns else sweep_df.columns[-1])
                x_col = "High Threshold" if "High Threshold" in sweep_df.columns else ("High_Risk_Cutoff" if "High_Risk_Cutoff" in sweep_df.columns else sweep_df.columns[0])
                c_col = "Low Threshold" if "Low Threshold" in sweep_df.columns else ("Low_Risk_Cutoff" if "Low_Risk_Cutoff" in sweep_df.columns else None)
                fig_sw = px.line(
                    sweep_df,
                    x=x_col,
                    y=y_col,
                    color=c_col,
                    markers=True,
                    color_discrete_sequence=CLUSTER_PALETTE,
                    labels={x_col: "High-Risk Cutoff (< Threshold)", y_col: "High-Risk Sessions (%)", c_col: "Low-Risk Cutoff"} if c_col else {x_col: "High-Risk Cutoff (< Threshold)", y_col: "High-Risk Sessions (%)"},
                )
                style_stitch_plotly(
                    fig_sw,
                    height=305,
                    title="Threshold Sensitivity Sweep Across Boundary Cutoffs",
                    xaxis_title="High-Risk Cutoff (Score < Threshold)",
                    yaxis_title="High-Risk Sessions (%)",
                    legend_horizontal=True,
                )
                st.plotly_chart(fig_sw, width="stretch")
            st.dataframe(th_out["risk_summary_table"], width="stretch", hide_index=True)

    with st_sc:
        st.markdown(
            '<div class="benchmark-banner">🧪 SIMULATED BENCHMARK DATA (`SIMULATED_SCENARIO`): Standardized synthetic examination cohorts A–F generated deterministically for stress testing. Isolated from real operational CSV datasets.</div>',
            unsafe_allow_html=True,
        )
        scen_out = cached_scenarios()
        fig_scn = px.bar(
            scen_out["summary_table"],
            x="Scenario",
            y=["Mean Score", "Median Score"],
            barmode="group",
            color_discrete_sequence=["#00d2ff", "#10b981"],
        )
        style_stitch_plotly(
            fig_scn,
            height=305,
            title="Synthetic Stress Scenarios (SIMULATED_SCENARIO): Mean vs. Median",
            xaxis_title="Synthetic Scenario Cohort",
            yaxis_title="Score (0–100)",
            legend_horizontal=True,
        )
        st.plotly_chart(fig_scn, width="stretch")
        st.dataframe(scen_out["summary_table"], width="stretch", hide_index=True)
        st.markdown("**Calibration Methodology Recommendations**")
        st.dataframe(cached_calibration()["calibration_table"], width="stretch", hide_index=True)


# =============================================================================
# 8. BIAS ANALYSIS
# =============================================================================
elif page_selection == "Bias Analysis":
    render_stitch_hero(
        kicker="MODULE 08 // ALGORITHMIC FAIRNESS & PROXY AUDIT",
        title="Bias Analysis, Cohort Parity & Coverage Isolation",
        subtitle="Misleading proxy risk assessment, cohort fairness comparisons, technical gap decoupling, and empirical vs. protocol validation boundaries.",
        right_badges=[("Ethical AI Fairness Audit", "st-pill-live"), ("Zero Misconduct Presumption", "st-pill-cyan")],
    )
    _render_synthetic_notice_if_applicable(extra_benchmark_note=True)

    cov_res = analyze_monitoring_coverage(master_df, events, face_ground_truth=all_gt, raw_events=raw_dict.get("events", events))
    cov_s = cov_res["summary"]
    b_res = cached_bias_analysis(sessions, events, scores, cache_key=filter_cache_key)
    v_out = cached_validation(all_gt, scores, events, cache_key=filter_cache_key)

    bk1, bk2, bk3, bk4 = st.columns(4)
    with bk1:
        st.markdown(stitch_kpi_card_html("Mean Coverage", f"{cov_s['avg_coverage_pct']:.1f}%", f"{cov_s['full_coverage_sessions']} Full Coverage Sessions", "📡", "#10b981"), unsafe_allow_html=True)
    with bk2:
        st.markdown(stitch_kpi_card_html("Camera Gaps", str(cov_s["camera_gap_events"]), "Technical Uncertainty (0 Penalty)", "📷", "#00d2ff"), unsafe_allow_html=True)
    with bk3:
        st.markdown(stitch_kpi_card_html("Network Reconnects", str(cov_s["network_reconnect_events"]), f"{cov_s['sessions_with_network_gaps']} Interrupted/Reconnect Sessions", "🌐", "#f59e0b"), unsafe_allow_html=True)
    with bk4:
        st.markdown(stitch_kpi_card_html("Behavioral Face Events", str(cov_s["face_not_visible_events"]), "Separated from Technical Gaps", "👤", "#38bdf8"), unsafe_allow_html=True)

    ba_t1, ba_t2, ba_t3 = st.tabs(["⚖️ Proxy Bias & Debiasing", "🏢 Cohort Score Parity", "📷 Technical Coverage & Validation Protocols"])
    with ba_t1:
        st.markdown("**Quantified Proxy Risk & Confounding Factor Matrix**")
        st.dataframe(b_res["bias_assessment_matrix"], width="stretch", hide_index=True)
        st.markdown("**Algorithmic Debiasing Policies**")
        st.dataframe(b_res["recommendations_table"], width="stretch", hide_index=True)

    with ba_t2:
        coh_res = compute_cohort_analytics(master_df, events)
        coh_df = coh_res["cohort_summary_df"]
        st.info(coh_res["statistical_test"]["summary"])
        if not coh_df.empty:
            coh_order = order_departments(coh_df["department"].tolist())
            fig_cp = px.bar(
                coh_df,
                x="department",
                y=["mean_score", "median_score"],
                barmode="group",
                category_orders={"department": coh_order},
                color_discrete_map={"mean_score": "#00d2ff", "median_score": "#10b981"},
                labels={"department": "Department / Cohort", "value": "Integrity Score", "variable": "Statistic"},
            )
            style_stitch_plotly(
                fig_cp,
                height=315,
                title="Cohort Score Parity: Mean vs. Median Integrity Score",
                xaxis_title="Department / Cohort",
                yaxis_title="Integrity Score (0–100)",
                legend_horizontal=True,
            )
            st.plotly_chart(fig_cp, width="stretch")
            st.dataframe(coh_df, width="stretch", hide_index=True)
        else:
            st.info("No cohort score parity records available under active filters.")

    with ba_t3:
        st.markdown("**Monitoring Coverage Separation Rules (`analyze_monitoring_coverage`)**")
        st.dataframe(cov_res["breakdown_df"], width="stretch", hide_index=True)
        for lim in cov_res["limitations"]:
            st.caption(f"• {lim}")
        if v_out["cv_metrics"]:
            st.markdown("**Empirical Verification Metrics (Seed 42 CV Benchmark)**")
            st.dataframe(v_out["cv_summary_table"], width="stretch", hide_index=True)
        st.markdown("**Formal Institutional Validation Roadmap (No Fabricated Ground Truth)**")
        st.dataframe(v_out["validation_protocols_table"], width="stretch", hide_index=True)


# =============================================================================
# 9. CLUSTERING ANALYSIS (K-MEANS, ELBOW METHOD, SILHOUETTE SCORE & PCA)
# =============================================================================
elif page_selection == "Clustering Analysis":
    render_stitch_hero(
        kicker="MODULE 09 // UNSUPERVISED BEHAVIORAL GROUPING & ANOMALY ML",
        title="K-Means Clustering, Elbow Method, Silhouette Score & 2D PCA",
        subtitle="Unsupervised standardization & clustering of examination behavior patterns with PCA projection and Isolation Forest anomaly cross-check.",
        right_badges=[("Scikit-Learn ML", "st-pill-cyan"), ("Descriptive Patterns Only", "st-pill-live")],
    )
    render_stitch_charter_banner(
        title="Unsupervised ML Guardrail",
        badge="NON-PUNITIVE CLUSTERS",
        body="K-Means cluster labels and Isolation Forest scores describe statistical feature similarity only. They never establish misconduct or cheating intent.",
    )

    cl_c1, cl_c2, cl_c3 = st.columns([1, 1.5, 1])
    with cl_c1:
        k_clusters = st.slider("Number of K-Means Clusters (K)", 2, 6, 3, key="km_k_slider")
    with cl_c2:
        selected_feats = st.multiselect(
            "Clustering Features",
            CLUSTER_FEATURE_CANDIDATES,
            default=CLUSTER_FEATURE_CANDIDATES,
            key="km_feat_sel",
        )
    with cl_c3:
        iso_contam = st.slider("Isolation Forest Contamination", 0.02, 0.20, 0.08, 0.02, key="iso_contam_slider")

    feat_tuple = tuple(selected_feats) if selected_feats else tuple(CLUSTER_FEATURE_CANDIDATES)
    km_res = cached_kmeans(master_df, k_clusters, feat_tuple, cache_key=filter_cache_key)
    iso_res = cached_iforest(master_df, iso_contam, cache_key=filter_cache_key)

    if not km_res["feasible"]:
        st.warning(km_res["message"])
    else:
        elbow_df = km_res["elbow_df"]
        best_k = "-"
        if not elbow_df.empty and elbow_df["silhouette_score"].notna().any():
            best_row = elbow_df.loc[elbow_df["silhouette_score"].idxmax()]
            best_k = f"K={int(best_row['k'])} ({best_row['silhouette_score']:.3f})"

        pca_var = sum(km_res["explained_variance_ratio"])
        mk1, mk2, mk3, mk4 = st.columns(4)
        with mk1:
            st.markdown(stitch_kpi_card_html("Selected Clusters (K)", str(km_res["k_used"]), f"Features: {len(km_res['features_used'])}", "🧬", "#00d2ff"), unsafe_allow_html=True)
        with mk2:
            sil_txt = f"{km_res['silhouette_score']:.4f}" if km_res["silhouette_score"] is not None else "N/A"
            st.markdown(stitch_kpi_card_html("Silhouette Score", sil_txt, f"Optimal Sweep: {best_k}", "📐", "#10b981"), unsafe_allow_html=True)
        with mk3:
            st.markdown(stitch_kpi_card_html("2D PCA Variance", f"{pca_var:.1f}%", f"PC1: {km_res['explained_variance_ratio'][0]:.1f}% | PC2: {km_res['explained_variance_ratio'][1]:.1f}%", "🎯", "#38bdf8"), unsafe_allow_html=True)
        with mk4:
            n_iso = iso_res["summary"].get("anomalies_detected", 0)
            st.markdown(stitch_kpi_card_html("Isolation Forest Outliers", str(n_iso), f"{iso_res['summary'].get('anomaly_rate_pct', 0.0)}% multivariate tails", "🔍", "#f59e0b"), unsafe_allow_html=True)

        el_col, sil_col = st.columns(2)
        with el_col:
            fig_el = build_elbow_line(elbow_df, km_res["k_used"], height=305)
            if fig_el is not None:
                st.plotly_chart(fig_el, width="stretch")
            else:
                st.info("Elbow inertia sweep unavailable for current sample size.")

        with sil_col:
            fig_sil = build_silhouette_bar(elbow_df, km_res["k_used"], height=305)
            if fig_sil is not None:
                st.plotly_chart(fig_sil, width="stretch")
            else:
                st.info("Silhouette score sweep unavailable for selected K.")

        fig_pca = build_kmeans_pca_scatter(km_res, height=365)
        if fig_pca is not None:
            st.plotly_chart(fig_pca, width="stretch")
        else:
            st.info("2D PCA Cluster visualization unavailable for active filter.")

        st.info(
            f"**Clustering Method & Scaling Note:** Features (`{', '.join(km_res['features_used'])}`) were median-imputed and standardized via "
            f"`StandardScaler` (mean 0, SD 1) before `KMeans(n_clusters={km_res['k_used']}, random_state=42)` and 2D PCA (`{pca_var:.1f}%` total variance captured). "
            f"Silhouette={sil_txt} — moderate scores (`<0.50`) reflect continuous, overlapping examination activity rather than discrete separated classes."
        )

        st.markdown("**Cluster Behavioral Profiles & Feature Averages**")
        st.dataframe(km_res["cluster_descriptions_df"], width="stretch", hide_index=True)
        st.dataframe(km_res["cluster_stats_df"], width="stretch", hide_index=True)
        cdf_export = km_res.get("clustered_df", pd.DataFrame())
        cdl1, cdl2 = st.columns(2)
        with cdl1:
            if not cdf_export.empty:
                exp_cols = [c for c in ["session_id", "candidate_id", "department", "cluster_id", "cluster_label", "pca_1", "pca_2", *km_res["features_used"]] if c in cdf_export.columns]
                st.download_button(
                    "⬇️ Download Cluster Assignments (CSV)",
                    data=export_dataframe_csv_bytes(cdf_export[exp_cols]),
                    file_name="team4_kmeans_cluster_assignments.csv",
                    mime="text/csv",
                    key="km_dl_assignments",
                )
        with cdl2:
            st.download_button(
                "⬇️ Download Cluster Profiles (CSV)",
                data=export_dataframe_csv_bytes(km_res["cluster_descriptions_df"]),
                file_name="team4_kmeans_cluster_profiles.csv",
                mime="text/csv",
                key="km_dl_profiles",
            )

    if iso_res["feasible"]:
        adf = iso_res["anomaly_df"].copy()
        adf["Flag Status"] = np.where(adf["isolation_anomaly"], "Multivariate Outlier", "Normal Cohort")
        fig_iso = px.scatter(
            adf,
            x="integrity_score",
            y="anomaly_score",
            color="Flag Status",
            size=(adf["anomaly_score"] - float(adf["anomaly_score"].min()) + 0.05),
            color_discrete_map={"Normal Cohort": "#00d2ff", "Multivariate Outlier": "#ef4444"},
            hover_data=["session_id", "candidate_id", "department", "total_events", "contributing_features"],
            labels={"integrity_score": "Integrity Score (0–100)", "anomaly_score": "Isolation Anomaly Score"},
        )
        style_stitch_plotly(
            fig_iso,
            height=315,
            title="Isolation Forest Multivariate Anomaly Score vs. Integrity Score",
            xaxis_title="Integrity Score (0–100)",
            yaxis_title="Anomaly Score (Higher = More Unusual)",
            legend_horizontal=True,
        )
        st.plotly_chart(fig_iso, width="stretch")
        if not iso_res["flagged_df"].empty:
            st.dataframe(iso_res["flagged_df"].head(100), width="stretch", hide_index=True, height=220)
            st.download_button(
                "⬇️ Download Isolation Forest Flags (CSV)",
                data=export_dataframe_csv_bytes(iso_res["flagged_df"]),
                file_name="team4_isolation_forest_flags.csv",
                mime="text/csv",
                key="km_dl_iso_flags",
            )


# =============================================================================
# 10. ANALYTICS INTERPRETATION
# =============================================================================
elif page_selection == "Analytics Interpretation":
    render_stitch_hero(
        kicker="MODULE 10 // STRUCTURED INTERPRETATIONS, COMPARISON & EXPORTS",
        title="Smart Analytics Interpretation, Session Comparison & Report Export",
        subtitle="Observed data facts, statistical interpretations, possible explanations, multi-session comparison, and PDF/CSV downloads.",
        right_badges=[("Data-Driven Narratives", "st-pill-live"), ("PDF + CSV Export Ready", "st-pill-cyan")],
    )
    _render_synthetic_notice_if_applicable()

    coh_res = compute_cohort_analytics(master_df, events)
    cov_res = analyze_monitoring_coverage(master_df, events, all_gt, raw_dict.get("events", events))
    iso_res = cached_iforest(master_df, 0.08, cache_key=filter_cache_key)
    km_interp_res = cached_kmeans(master_df, 3, tuple(CLUSTER_FEATURE_CANDIDATES), cache_key=filter_cache_key)
    rk_interp_res = build_risk_intelligence(master_df)
    cand_scope_df = (
        cand_validated_all[cand_validated_all["candidate_id"].astype(str).isin(matched_cand_ids)].copy()
        if matched_cand_ids is not None and not cand_validated_all.empty
        else cand_validated_all
    )
    cand_analytics = build_candidate_analytics_summary(cand_scope_df, master_df)
    obs_assump_df = build_observations_vs_assumptions(
        master_df,
        events,
        cluster_res=km_interp_res,
        risk_res=rk_interp_res,
        cand_validated_df=cand_scope_df,
    )
    ins_res = generate_smart_insights(master_df, events, cohort_res=coh_res, coverage_res=cov_res, anomaly_res=iso_res)
    ins_df = ins_res["insights_df"]

    st.markdown("**Automated Analytical Insights (Strict Human Review Guidance)**")
    if ins_df.empty:
        st.info("No records available in current filter scope.")
    else:
        for _, row in ins_df.iterrows():
            st.markdown(
                f'<div class="insight-item">'
                f'<div class="st-mono" style="font-size:0.74rem; color:#00d2ff; font-weight:700; margin-bottom:4px;">💡 {row["Category"]}</div>'
                f'<div><strong>Observed Fact:</strong> {row["Observed Fact"]}</div>'
                f'<div style="color:#94a3b8; margin-top:2px;"><strong>Statistical Interpretation:</strong> {row["Statistical Interpretation"]}</div>'
                f'<div style="color:#94a3b8; margin-top:2px;"><strong>Possible Explanations:</strong> {row["Possible Explanations"]}</div>'
                f'<div style="color:#10b981; margin-top:4px;"><strong>Human Review Guidance:</strong> {row["Recommendation for Human Review"]}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

    ai_t0, ai_t1, ai_t2 = st.tabs([
        "👤 Candidate-Level Analytics",
        "⚖️ Multi-Session Comparison & Timeline",
        "🧪 Observations vs. Assumptions & Export Center",
    ])
    with ai_t0:
        cand_sum = cand_analytics["summary"]
        ca1, ca2, ca3 = st.columns(3)
        with ca1:
            st.markdown(stitch_kpi_card_html("Candidates in Scope", f"{cand_sum['total_candidates']:,}", "Preserved via LEFT JOIN", "👥", "#00d2ff"), unsafe_allow_html=True)
        with ca2:
            st.markdown(stitch_kpi_card_html("Active Candidates", f"{cand_sum['active_candidates']:,}", "Evaluated with exam sessions", "✅", "#10b981"), unsafe_allow_html=True)
        with ca3:
            st.markdown(stitch_kpi_card_html("No Session Candidates", f"{cand_sum['no_session_candidates']:,}", "Zero risk assigned (strict)", "⏸️", "#94a3b8"), unsafe_allow_html=True)

        p_df = cand_analytics["participation_summary_df"]
        act_sum_df = cand_analytics["active_summary_df"]
        c_pcol1, c_pcol2 = st.columns(2)
        with c_pcol1:
            if not p_df.empty:
                p_melt = p_df.melt(
                    id_vars=["department"],
                    value_vars=["active_candidates", "no_session_candidates"],
                    var_name="Participation Status",
                    value_name="Candidates",
                )
                p_melt["Participation Status"] = p_melt["Participation Status"].map({
                    "active_candidates": "Active Candidates",
                    "no_session_candidates": "No Session (Unassigned Risk)",
                })
                fig_part = px.bar(
                    p_melt,
                    x="department",
                    y="Candidates",
                    color="Participation Status",
                    barmode="stack",
                    text="Candidates",
                    color_discrete_map={"Active Candidates": "#10b981", "No Session (Unassigned Risk)": "#64748b"},
                    labels={"department": "Department / Cohort", "Candidates": "Candidate Count"},
                )
                style_stitch_plotly(
                    fig_part,
                    height=310,
                    title="Department Candidate Participation (Active vs. No Session)",
                    xaxis_title="Department / Cohort",
                    yaxis_title="Registered Candidates",
                    legend_horizontal=True,
                )
                st.plotly_chart(fig_part, width="stretch")
        with c_pcol2:
            if not act_sum_df.empty:
                fig_cand_sc = px.scatter(
                    act_sum_df,
                    x="mean_integrity_score",
                    y="max_weighted_risk_score",
                    size=np.maximum(act_sum_df["total_events"], 1),
                    color="highest_observed_session_risk",
                    color_discrete_map=RISK_PALETTE,
                    hover_data=["candidate_id", "department", "sessions_observed", "total_events"],
                    labels={
                        "mean_integrity_score": "Candidate Mean Integrity Score",
                        "max_weighted_risk_score": "Peak Session Weighted Risk",
                        "highest_observed_session_risk": "Highest Session Risk",
                    },
                )
                style_stitch_plotly(
                    fig_cand_sc,
                    height=310,
                    title="Active Candidate Mean Integrity vs. Peak Weighted Risk",
                    xaxis_title="Mean Integrity Score (0–100)",
                    yaxis_title="Max Weighted Risk Score (0–100)",
                    legend_horizontal=True,
                )
                st.plotly_chart(fig_cand_sc, width="stretch")
            else:
                st.info("No active candidate telemetry available under current filters.")

        # Candidate Drill-Down
        all_cand_pick_list = (
            cand_scope_df["candidate_id"].astype(str).tolist()
            if cand_scope_df is not None and not cand_scope_df.empty
            else (act_sum_df["candidate_id"].astype(str).tolist() if not act_sum_df.empty else [])
        )
        if all_cand_pick_list:
            sel_c_drill = st.selectbox(
                "Drill Down by Candidate ID (Active & No Session):",
                sorted(pd.Series(all_cand_pick_list).unique().tolist()),
                key="interp_cand_drill",
            )
            c_sess_rows = master_df[master_df["candidate_id"].astype(str) == str(sel_c_drill)] if not master_df.empty else pd.DataFrame()
            if c_sess_rows.empty:
                st.warning(f"Candidate `{sel_c_drill}` has **No Session** in the active dataset — zero risk label assigned.")
            else:
                st.markdown(f"**Recorded Sessions for Candidate `{sel_c_drill}` ({len(c_sess_rows)} session(s))**")
                st.dataframe(
                    c_sess_rows[["session_id", "department", "status", "duration_minutes", "integrity_score", "weighted_risk_score", "risk_level", "total_events", "monitoring_coverage_pct"]],
                    width="stretch",
                    hide_index=True,
                )

        if not act_sum_df.empty:
            st.markdown("**Active Candidate Analytics Table**")
            st.dataframe(act_sum_df.head(200), width="stretch", hide_index=True, height=230)
            st.download_button(
                "⬇️ Download Active Candidate Summary (CSV)",
                data=export_dataframe_csv_bytes(act_sum_df),
                file_name="team4_candidate_analytics_summary.csv",
                mime="text/csv",
                key="dl_cand_analytics_csv",
            )

    with ai_t1:
        avail_sids = master_df["session_id"].astype(str).tolist() if not master_df.empty else []
        if len(avail_sids) >= 2:
            pick_sids = st.multiselect("Select 2–5 Sessions to Compare:", avail_sids, default=avail_sids[:3], max_selections=5, key="interp_cmp_sids")
            if pick_sids:
                cmp_res = compare_sessions_detail(master_df, events, pick_sids)
                st.dataframe(cmp_res["comparison_df"], width="stretch", hide_index=True)
                ev_m = cmp_res["event_matrix_df"]
                if not ev_m.empty:
                    fig_cm = px.bar(
                        ev_m,
                        x="event_type",
                        y="count",
                        color="session_id",
                        barmode="group",
                        text="count",
                        color_discrete_sequence=CLUSTER_PALETTE,
                        labels={"event_type": "Event Category", "count": "Event Count", "session_id": "Session ID"},
                    )
                    fig_cm.update_traces(textposition="outside", cliponaxis=False)
                    style_stitch_plotly(
                        fig_cm,
                        height=300,
                        title="Multi-Session Event Comparison by Category",
                        xaxis_title="Event Category",
                        yaxis_title="Event Count",
                        legend_horizontal=True,
                    )
                    st.plotly_chart(fig_cm, width="stretch")
                tl_df = get_session_event_timeline(events, sessions, pick_sids)
                if not tl_df.empty:
                    fig_tl = px.scatter(
                        tl_df,
                        x="event_time",
                        y="session_id",
                        color="event_type",
                        color_discrete_sequence=CLUSTER_PALETTE,
                        hover_data=["severity_label", "confidence"],
                        labels={"event_time": "Event Timestamp", "session_id": "Session ID", "event_type": "Event Category"},
                    )
                    fig_tl.update_traces(marker=dict(size=9, opacity=0.88))
                    style_stitch_plotly(
                        fig_tl,
                        height=280,
                        title="Chronological Event Timeline Across Selected Sessions",
                        xaxis_title="Timestamp",
                        yaxis_title="Session ID",
                        legend_horizontal=True,
                    )
                    st.plotly_chart(fig_tl, width="stretch")
                    st.markdown(f"**Chronological Event Timeline Log ({len(tl_df)} events)**")
                    st.dataframe(tl_df.head(300), width="stretch", hide_index=True, height=230)
                    tl_c1, tl_c2 = st.columns(2)
                    with tl_c1:
                        st.download_button(
                            "⬇️ Download Event Timeline (CSV)",
                            data=export_dataframe_csv_bytes(tl_df),
                            file_name="team4_session_event_timeline.csv",
                            mime="text/csv",
                            key="dl_timeline_csv",
                        )
                    with tl_c2:
                        st.download_button(
                            "⬇️ Download Session Comparison (CSV)",
                            data=export_dataframe_csv_bytes(cmp_res["comparison_df"]),
                            file_name="team4_session_comparison.csv",
                            mime="text/csv",
                            key="dl_cmp_csv",
                        )
        else:
            st.info("At least 2 sessions needed for side-by-side comparison.")

    with ai_t2:
        st.markdown("**Observed Telemetry vs. Statistical & Modeling Assumptions**")
        st.caption("Explicitly separates empirical facts observed directly from the active CSVs from statistical assumptions and methodological boundaries.")
        st.dataframe(obs_assump_df, width="stretch", hide_index=True)

        st.markdown("<hr style='border:0; border-top:1px solid #16253b; margin:14px 0;'>", unsafe_allow_html=True)
        st.markdown("**Downloadable Team 4 Data Science Reports (CSV & PDF)**")
        ex1, ex2, ex3 = st.columns(3)
        with ex1:
            st.download_button(
                "⬇️ Download Session Metrics CSV",
                data=export_dataframe_csv_bytes(master_df),
                file_name="team4_session_metrics.csv",
                mime="text/csv",
                width="stretch",
                key="dl_master_csv",
            )
        with ex2:
            st.download_button(
                "⬇️ Download Candidates LEFT JOIN CSV",
                data=export_dataframe_csv_bytes(cand_validated_all),
                file_name="team4_candidates_left_join.csv",
                mime="text/csv",
                width="stretch",
                key="dl_cand_csv",
            )
        with ex3:
            st.download_button(
                "⬇️ Download Smart Insights CSV",
                data=export_dataframe_csv_bytes(ins_df),
                file_name="team4_analytics_insights.csv",
                mime="text/csv",
                width="stretch",
                key="dl_insights_csv",
            )

        ex4, ex5, ex6 = st.columns(3)
        with ex4:
            st.download_button(
                "⬇️ Download Observations vs. Assumptions CSV",
                data=export_dataframe_csv_bytes(obs_assump_df),
                file_name="team4_observations_vs_assumptions.csv",
                mime="text/csv",
                width="stretch",
                key="dl_obs_assump_csv",
            )
        with ex5:
            st.download_button(
                "⬇️ Download Risk Review Queue CSV",
                data=export_dataframe_csv_bytes(rk_interp_res.get("review_queue", pd.DataFrame())),
                file_name="team4_risk_review_queue.csv",
                mime="text/csv",
                width="stretch",
                key="dl_risk_queue_export_csv",
            )
        with ex6:
            km_cdf_exp = km_interp_res.get("clustered_df", pd.DataFrame()) if km_interp_res.get("feasible") else pd.DataFrame()
            st.download_button(
                "⬇️ Download K-Means Clusters CSV",
                data=export_dataframe_csv_bytes(km_cdf_exp),
                file_name="team4_kmeans_clusters.csv",
                mime="text/csv",
                width="stretch",
                key="dl_km_export_csv",
            )

        if st.button("📄 Build PDF Report", type="primary", key="btn_build_pdf_interp"):
            with st.spinner("Rendering executive analytics PDF report..."):
                pdf_bytes = _build_pdf_bytes_cached(
                    master_df=master_df,
                    events_df=events,
                    gt_df=all_gt,
                    raw_ev=raw_dict.get("events", events),
                    provenance=source_provenance_desc,
                )
                st.session_state["interp_pdf_bytes"] = pdf_bytes
        if "interp_pdf_bytes" in st.session_state:
            st.download_button(
                "⬇️ Download Executive Analytics PDF",
                data=st.session_state["interp_pdf_bytes"],
                file_name="team4_smartexam_executive_report.pdf",
                mime="application/pdf",
                key="dl_pdf_interp",
            )


# ─────────────────────────────────────────────────────────────────────────────
# Platform Footer
# ─────────────────────────────────────────────────────────────────────────────
st.markdown(
    """
    <div style="text-align: center; color: #64748b; font-size: 0.78rem; padding: 20px 0 10px 0;">
        ExamGuard AI • Smart Exam Monitoring &amp; Integrity Analytics Platform • Team 4 Data Science Dashboard
    </div>
    """,
    unsafe_allow_html=True,
)
