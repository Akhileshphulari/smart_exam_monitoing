"""
Sprint 7 – Team 4: Advanced Data Science, Machine Learning & PDF Export Engine
Smart Exam Monitoring & Integrity Analytics Platform

Implements modular, vectorized, schema-safe Data Science analytics for:
1. Executive KPIs & Unified Session Feature Matrix
2. Multi-Dimensional Interactive Filtering & Session Drill-Down
3. Advanced Risk Intelligence & Factor Contributions
4. K-Means Clustering (Elbow Method, Silhouette Score, 2D PCA, Descriptive Labels)
5. Smart Analytics Interpretations (Observed Facts, Statistics, Explanations, Review Notes)
6. Session Comparison, Event Timeline, Isolation Forest Anomaly Detection,
   Cohort Analytics, Monitoring Coverage Separation, Data Quality Monitor,
   and CSV / PDF Export Center.

Ethical & Scientific Principles:
- All risk scores, anomalies, and clusters are analytical indicators requiring human review.
- Technical camera failures, network dropouts, and missing observations are explicitly
  separated from behavioral face-not-visible observations and never treated as misconduct.
- Never fabricates KPI values, ground-truth labels, or unsupported accuracy metrics.
"""

from __future__ import annotations

import io
import os
from datetime import date, datetime
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

from src.event_analysis import analyze_event_distributions
from src.outlier_detection import detect_iqr_outliers, detect_zscore_outliers
from src.risk_analysis import _DEFAULT_WEIGHTS, compute_risk_scores
from src.session_analysis import compute_session_metrics
from src.statistical_validation import (
    check_missing_duplicate_events,
    detect_out_of_order_timestamps,
    generate_data_quality_score,
    validate_event_distributions,
    validate_numerical_metrics,
)

ETHICAL_REVIEW_NOTICE = (
    "Analytical Notice: Integrity scores, risk tiers, clusters, and statistical anomalies are "
    "decision-support indicators for human proctor review. They are NOT proof of misconduct, "
    "and technical camera or network gaps must never be interpreted as cheating."
)

CAMERA_GAP_EVENT_TYPES = {
    "camera_missing",
    "webcam_offline",
    "camera_unavailable",
    "detection_unavailable",
}
NETWORK_GAP_EVENT_TYPES = {
    "reconnect",
    "reconnection",
    "network_disconnect",
    "disconnect",
}
FACE_BEHAVIOR_EVENT_TYPES = {"face_absent", "face_not_visible", "left_seat"}
TAB_EVENT_TYPES = {"tab_switch", "tab_switching"}
FOCUS_EVENT_TYPES = {"focus_lost", "looking_away", "window_blur"}
MULTI_FACE_EVENT_TYPES = {"multiple_faces", "multiple_persons", "multi_face"}
AUDIO_EVENT_TYPES = {"audio_detected", "talking", "audio_anomaly"}
DEVICE_EVENT_TYPES = {"unauthorized_device", "phone_detected"}
NORMAL_EVENT_TYPES = {"normal", "normal_activity"}

CLUSTER_FEATURE_CANDIDATES = [
    "integrity_score",
    "total_events",
    "tab_switch_count",
    "focus_lost_count",
    "face_absence_count",
    "duration_minutes",
    "monitoring_coverage_pct",
]


def _pick_existing_series(df: pd.DataFrame, candidates: Sequence[str], default: Any = np.nan) -> pd.Series:
    for col in candidates:
        if col in df.columns:
            return df[col]
    return pd.Series(default, index=df.index)


def _format_flag_explanation(row: pd.Series) -> str:
    """Build a transparent, non-accusatory explanation of why a session has elevated risk."""
    reasons: List[str] = []
    tab_c = int(row.get("tab_switch_count", 0))
    focus_c = int(row.get("focus_lost_count", 0))
    face_c = int(row.get("face_absence_count", 0))
    unusual_c = int(row.get("unusual_event_count", 0))
    cam_gap_c = int(row.get("camera_unavailable_count", 0))
    net_gap_c = int(row.get("reconnection_count", 0))
    dq_gap = float(row.get("raw_data_quality_gaps", 0.0))
    score = row.get("integrity_score", np.nan)

    if tab_c > 0:
        reasons.append(f"{tab_c} tab-switch event(s)")
    if focus_c > 0:
        reasons.append(f"{focus_c} focus-loss event(s)")
    if face_c > 0:
        reasons.append(f"{face_c} face-not-visible event(s)")
    if unusual_c > 0 and (tab_c + focus_c + face_c) < unusual_c:
        extra = unusual_c - (tab_c + focus_c + face_c)
        reasons.append(f"{extra} other non-baseline event(s) (audio/multi-face/device)")
    if pd.notna(score) and float(score) < 65.0:
        reasons.append(f"integrity score {float(score):.1f} (<65 threshold)")
    if dq_gap > 0:
        reasons.append(f"{dq_gap:.1f}% session record field gap")

    tech_notes: List[str] = []
    if cam_gap_c > 0:
        tech_notes.append(f"{cam_gap_c} technical camera gap(s) — requires verification, not misconduct")
    if net_gap_c > 0:
        tech_notes.append(f"{net_gap_c} network reconnection event(s) — technical stability note")

    text_parts: List[str] = []
    if reasons:
        text_parts.append("Indicators: " + ", ".join(reasons))
    else:
        text_parts.append("Baseline telemetry with minimal indicator activity")
    if tech_notes:
        text_parts.append("Technical Context: " + "; ".join(tech_notes))
    return " | ".join(text_parts)


def build_master_session_frame(
    candidates: pd.DataFrame,
    sessions: pd.DataFrame,
    events: pd.DataFrame,
    scores: pd.DataFrame,
    risk: pd.DataFrame,
    face_ground_truth: Optional[pd.DataFrame] = None,
    ai_reports: Optional[pd.DataFrame] = None,
    raw_events: Optional[pd.DataFrame] = None,
    raw_sessions: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """
    Build the unified session-level analytics table combining sessions, candidate cohort
    metadata, vectorized event counts, integrity scores, weighted risk metrics, Team 5
    AI report summaries (when present), and monitoring coverage percentages.
    """
    expected_cols = [
        "session_id", "candidate_id", "candidate_name", "department", "exam_id",
        "start_time", "end_time", "session_date", "duration_minutes", "status",
        "total_events", "normal_events", "tab_switch_count", "focus_lost_count",
        "face_absence_count", "multiple_faces_count", "audio_detected_count",
        "unauthorized_device_count", "reconnection_count", "camera_unavailable_count",
        "low_confidence_events", "unusual_event_count", "critical_events", "warning_events",
        "integrity_score", "behavior_score", "attention_score",
        "raw_tab_switches", "raw_focus_losses", "raw_face_absences",
        "raw_unusual_events", "raw_data_quality_gaps",
        "norm_tab_switches", "norm_focus_losses", "norm_face_absences",
        "norm_unusual_events", "norm_data_quality_gaps",
        "weighted_risk_score", "risk_category", "risk_level", "risk_reason",
        "monitoring_coverage_pct", "has_missing_data", "has_camera_gap", "has_network_gap",
        "ai_report_summary", "flag_explanation",
    ]
    if sessions is None or sessions.empty:
        return pd.DataFrame(columns=expected_cols)

    base = compute_session_metrics(sessions, events, scores).copy()
    base["session_id"] = base["session_id"].astype(str).str.strip()
    if "candidate_id" in base.columns:
        base["candidate_id"] = base["candidate_id"].astype(str).str.strip()
    else:
        base["candidate_id"] = "Unknown"

    if "start_time" in base.columns:
        base["start_time"] = pd.to_datetime(base["start_time"], errors="coerce")
        base["session_date"] = base["start_time"].dt.date
    else:
        base["start_time"] = pd.NaT
        base["session_date"] = pd.NaT

    if "end_time" in base.columns:
        base["end_time"] = pd.to_datetime(base["end_time"], errors="coerce")
    else:
        base["end_time"] = pd.NaT

    if "status" not in base.columns:
        base["status"] = "completed"
    base["status"] = base["status"].fillna("unknown").astype(str).str.lower().str.strip()

    if "exam_id" not in base.columns:
        base["exam_id"] = "N/A"

    if candidates is not None and not candidates.empty and "candidate_id" in candidates.columns:
        cand = candidates.drop_duplicates(subset=["candidate_id"]).copy()
        cand["candidate_id"] = cand["candidate_id"].astype(str).str.strip()
        if "department" in cand.columns:
            dept_series = cand["department"].fillna("").astype(str).str.strip()
            fallback_group = _pick_existing_series(cand, ["candidate_group"], "Unassigned").fillna("Unassigned").astype(str).str.strip()
            cand["department"] = np.where(dept_series != "", dept_series, fallback_group)
        elif "candidate_group" in cand.columns:
            cand["department"] = cand["candidate_group"].fillna("Unassigned").astype(str).str.strip()
        else:
            cand["department"] = "Unassigned"
        cand["candidate_name"] = (
            cand["name"].fillna(cand["candidate_id"]).astype(str).str.strip()
            if "name" in cand.columns
            else cand["candidate_id"]
        )
        base = base.merge(
            cand[["candidate_id", "department", "candidate_name"]],
            on="candidate_id",
            how="left",
        )
    else:
        base["department"] = "Unassigned"
        base["candidate_name"] = base["candidate_id"]

    base["department"] = base["department"].fillna("Unassigned").astype(str)
    base["candidate_name"] = base["candidate_name"].fillna(base["candidate_id"]).astype(str)

    if scores is not None and not scores.empty and "session_id" in scores.columns:
        sc = scores.drop_duplicates(subset=["session_id"]).copy()
        sc["session_id"] = sc["session_id"].astype(str).str.strip()
        extra_score_cols = [c for c in ["behavior_score", "attention_score"] if c in sc.columns]
        if extra_score_cols:
            for c in extra_score_cols:
                sc[c] = pd.to_numeric(sc[c], errors="coerce")
            base = base.merge(sc[["session_id", *extra_score_cols]], on="session_id", how="left")
    for c in ("behavior_score", "attention_score"):
        if c not in base.columns:
            base[c] = np.nan

    event_count_cols = [
        "normal_events", "tab_switch_count", "focus_lost_count", "face_absence_count",
        "multiple_faces_count", "audio_detected_count", "unauthorized_device_count",
        "reconnection_count", "camera_unavailable_count", "low_confidence_events",
        "unusual_event_count",
    ]
    if events is not None and not events.empty and {"session_id", "event_type"}.issubset(events.columns):
        ev_sids = events["session_id"].astype(str).str.strip()
        ev_types = events["event_type"].astype(str).str.lower().str.strip()
        is_normal = ev_types.isin(NORMAL_EVENT_TYPES)
        is_recon = ev_types.isin(NETWORK_GAP_EVENT_TYPES)
        is_cam_gap = ev_types.isin(CAMERA_GAP_EVENT_TYPES)
        if "confidence" in events.columns:
            conf_num = pd.to_numeric(events["confidence"], errors="coerce")
            is_low_conf = (conf_num < 0.70).fillna(False)
        else:
            is_low_conf = pd.Series(False, index=events.index)

        ev_flags = pd.DataFrame({
            "session_id": ev_sids,
            "normal_events": is_normal.astype(int),
            "tab_switch_count": ev_types.isin(TAB_EVENT_TYPES).astype(int),
            "focus_lost_count": ev_types.isin(FOCUS_EVENT_TYPES).astype(int),
            "face_absence_count": ev_types.isin(FACE_BEHAVIOR_EVENT_TYPES).astype(int),
            "multiple_faces_count": ev_types.isin(MULTI_FACE_EVENT_TYPES).astype(int),
            "audio_detected_count": ev_types.isin(AUDIO_EVENT_TYPES).astype(int),
            "unauthorized_device_count": ev_types.isin(DEVICE_EVENT_TYPES).astype(int),
            "reconnection_count": is_recon.astype(int),
            "camera_unavailable_count": is_cam_gap.astype(int),
            "low_confidence_events": is_low_conf.astype(int),
            "unusual_event_count": (~(is_normal | is_recon | is_cam_gap)).astype(int),
        })
        ev_agg = ev_flags.groupby("session_id", as_index=False).sum()
        base = base.merge(ev_agg, on="session_id", how="left")
    for c in event_count_cols:
        if c not in base.columns:
            base[c] = 0
        base[c] = base[c].fillna(0).astype(int)

    risk_computed = compute_risk_scores(sessions, events if events is not None else pd.DataFrame(), scores if scores is not None else pd.DataFrame())
    if not risk_computed.empty:
        risk_computed["session_id"] = risk_computed["session_id"].astype(str).str.strip()
        risk_cols = [
            "session_id",
            "raw_tab_switches", "raw_focus_losses", "raw_face_absences",
            "raw_unusual_events", "raw_data_quality_gaps",
            "norm_tab_switches", "norm_focus_losses", "norm_face_absences",
            "norm_unusual_events", "norm_data_quality_gaps",
            "weighted_risk_score", "risk_category",
        ]
        avail_risk_cols = [c for c in risk_cols if c in risk_computed.columns]
        base = base.merge(risk_computed[avail_risk_cols].drop_duplicates(subset=["session_id"]), on="session_id", how="left")

    if risk is not None and not risk.empty and "session_id" in risk.columns and "risk_level" in risk.columns:
        rk = risk.drop_duplicates(subset=["session_id"]).copy()
        rk["session_id"] = rk["session_id"].astype(str).str.strip()
        rk_cols = ["session_id", "risk_level"] + (["risk_reason"] if "risk_reason" in rk.columns else [])
        base = base.merge(rk[rk_cols], on="session_id", how="left")
    if "risk_level" not in base.columns:
        base["risk_level"] = base.get("risk_category", "Medium")
    base["risk_level"] = base["risk_level"].fillna(base.get("risk_category", "Medium")).fillna("Medium").astype(str)
    if "risk_reason" not in base.columns:
        base["risk_reason"] = "Calculated from weighted behavioral & telemetry indicators"
    else:
        base["risk_reason"] = base["risk_reason"].fillna("Calculated from weighted indicators").astype(str)

    if raw_sessions is not None and not raw_sessions.empty and "session_id" in raw_sessions.columns:
        rs = raw_sessions.drop_duplicates(subset=["session_id"]).copy()
        rs["session_id"] = rs["session_id"].astype(str).str.strip()
        raw_null_pct = (rs.set_index("session_id").isna().sum(axis=1) / max(rs.shape[1], 1) * 100.0).rename("_raw_sess_null_pct")
        base = base.merge(raw_null_pct, on="session_id", how="left")
        base["_raw_sess_null_pct"] = base["_raw_sess_null_pct"].fillna(0.0)
    else:
        base["_raw_sess_null_pct"] = base.get("raw_data_quality_gaps", pd.Series(0.0, index=base.index)).fillna(0.0)

    if raw_events is not None and not raw_events.empty and "session_id" in raw_events.columns and "confidence" in raw_events.columns:
        re_df = raw_events[["session_id", "confidence"]].copy()
        re_df["session_id"] = re_df["session_id"].astype(str).str.strip()
        re_df["_missing_conf"] = re_df["confidence"].isna().astype(int)
        raw_conf_agg = re_df.groupby("session_id", as_index=False).agg(
            _raw_ev_rows=("confidence", "size"),
            _raw_missing_conf=("_missing_conf", "sum"),
        )
        base = base.merge(raw_conf_agg, on="session_id", how="left")
    else:
        base["_raw_ev_rows"] = base["total_events"]
        base["_raw_missing_conf"] = 0

    if face_ground_truth is not None and not face_ground_truth.empty and {"session_id", "detected_state"}.issubset(face_ground_truth.columns):
        gt = face_ground_truth.copy()
        gt["session_id"] = gt["session_id"].astype(str).str.strip()
        gt["_unavail"] = (gt["detected_state"] == "detection_unavailable").astype(int)
        gt_agg = gt.groupby("session_id", as_index=False).agg(
            _gt_checks=("detected_state", "size"),
            _gt_unavail=("_unavail", "sum"),
        )
        base = base.merge(gt_agg, on="session_id", how="left")
    else:
        base["_gt_checks"] = 0
        base["_gt_unavail"] = 0

    base["_gt_checks"] = base["_gt_checks"].fillna(0).astype(float)
    base["_gt_unavail"] = base["_gt_unavail"].fillna(0).astype(float)

    if ai_reports is not None and not ai_reports.empty and "session_id" in ai_reports.columns:
        ai = ai_reports.drop_duplicates(subset=["session_id"]).copy()
        ai["session_id"] = ai["session_id"].astype(str).str.strip()
        ai_text_col = "summary" if "summary" in ai.columns else ("notes" if "notes" in ai.columns else None)
        if ai_text_col:
            ai["ai_report_summary"] = ai[ai_text_col].fillna("No summary text").astype(str)
            base = base.merge(ai[["session_id", "ai_report_summary"]], on="session_id", how="left")
    if "ai_report_summary" not in base.columns:
        base["ai_report_summary"] = "Not available"
    else:
        base["ai_report_summary"] = base["ai_report_summary"].fillna("Not available")

    has_events = (base["total_events"] > 0).astype(float)
    has_score = base.get("integrity_score", pd.Series(np.nan, index=base.index)).notna().astype(float)
    has_valid_dur = (pd.to_numeric(base.get("duration_minutes", 0.0), errors="coerce").fillna(0.0) > 0).astype(float)
    has_valid_times = (base["start_time"].notna() & base["end_time"].notna()).astype(float)
    base_completeness = (has_events + has_score + has_valid_dur + has_valid_times) / 4.0 * 100.0

    ev_denom = np.maximum(base["total_events"].astype(float), 1.0)
    tech_gap_events = base["camera_unavailable_count"].astype(float) + base["reconnection_count"].astype(float)
    tech_gap_pct = np.where(base["total_events"] > 0, (tech_gap_events / ev_denom) * 100.0, 0.0)
    gt_unavail_pct = np.where(base["_gt_checks"] > 0, (base["_gt_unavail"] / np.maximum(base["_gt_checks"], 1.0)) * 100.0, 0.0)
    interrupted_penalty = np.where(base["status"].isin(["interrupted", "disconnected", "aborted"]), 12.0, 0.0)

    coverage = (
        base_completeness
        - 0.6 * tech_gap_pct
        - 0.5 * gt_unavail_pct
        - 0.5 * base["_raw_sess_null_pct"]
        - interrupted_penalty
    )
    base["monitoring_coverage_pct"] = np.clip(coverage, 0.0, 100.0).round(2)
    base["has_camera_gap"] = (base["camera_unavailable_count"] > 0) | (base["_gt_unavail"] > 0)
    base["has_network_gap"] = (base["reconnection_count"] > 0) | base["status"].isin(["interrupted", "disconnected", "aborted"])
    base["has_missing_data"] = (
        (base["_raw_sess_null_pct"] > 0)
        | (base["total_events"] == 0)
        | base.get("integrity_score", pd.Series(np.nan, index=base.index)).isna()
        | base["has_camera_gap"]
        | base["has_network_gap"]
    )
    base["flag_explanation"] = base.apply(_format_flag_explanation, axis=1)

    base = base.drop(columns=["_raw_sess_null_pct", "_raw_ev_rows", "_raw_missing_conf", "_gt_checks", "_gt_unavail"], errors="ignore")
    return base


def apply_dashboard_filters(
    master_df: pd.DataFrame,
    events_df: pd.DataFrame,
    date_range: Optional[Tuple[date, date]] = None,
    session_ids: Optional[Sequence[str]] = None,
    candidate_ids: Optional[Sequence[str]] = None,
    departments: Optional[Sequence[str]] = None,
    risk_categories: Optional[Sequence[str]] = None,
    event_categories: Optional[Sequence[str]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Apply interactive filters across session metrics and events synchronously.
    """
    m = master_df.copy() if master_df is not None else pd.DataFrame()
    e = events_df.copy() if events_df is not None else pd.DataFrame()

    if m.empty:
        return m, e.iloc[0:0].copy() if not e.empty else e

    mask = pd.Series(True, index=m.index)

    if date_range and len(date_range) == 2 and "session_date" in m.columns:
        start_d, end_d = date_range
        valid_dates = pd.to_datetime(m["session_date"], errors="coerce").dt.date
        mask &= valid_dates.isna() | ((valid_dates >= start_d) & (valid_dates <= end_d))

    if session_ids:
        sid_set = {str(s) for s in session_ids}
        mask &= m["session_id"].astype(str).isin(sid_set)

    if candidate_ids:
        cid_set = {str(c) for c in candidate_ids}
        mask &= m["candidate_id"].astype(str).isin(cid_set)

    if departments and "department" in m.columns:
        dept_set = {str(d) for d in departments}
        mask &= m["department"].astype(str).isin(dept_set)

    if risk_categories and "risk_level" in m.columns:
        risk_set = {str(r) for r in risk_categories}
        mask &= m["risk_level"].astype(str).isin(risk_set)

    m_filt = m[mask].copy()

    if not e.empty and "session_id" in e.columns:
        active_sids = set(m_filt["session_id"].astype(str).unique())
        e_filt = e[e["session_id"].astype(str).isin(active_sids)].copy()
        if event_categories and "event_type" in e_filt.columns:
            ev_set = {str(ec) for ec in event_categories}
            e_filt = e_filt[e_filt["event_type"].astype(str).isin(ev_set)].copy()
            matching_ev_sids = set(e_filt["session_id"].astype(str).unique())
            m_filt = m_filt[m_filt["session_id"].astype(str).isin(matching_ev_sids)].copy()
    else:
        e_filt = e.copy()

    return m_filt, e_filt


def compute_executive_kpis(
    master_df: pd.DataFrame,
    events_df: pd.DataFrame,
) -> Dict[str, Any]:
    """Compute the 8 dynamic executive KPI metrics strictly from filtered datasets."""
    if master_df is None or master_df.empty:
        return {
            "total_candidates": 0,
            "total_sessions": 0,
            "total_events": 0,
            "avg_integrity_score": 0.0,
            "high_risk_sessions": 0,
            "medium_risk_sessions": 0,
            "low_risk_sessions": 0,
            "monitoring_coverage_pct": 0.0,
        }

    total_candidates = int(master_df["candidate_id"].nunique()) if "candidate_id" in master_df.columns else 0
    total_sessions = int(master_df["session_id"].nunique()) if "session_id" in master_df.columns else len(master_df)
    total_events = int(len(events_df)) if events_df is not None and not events_df.empty else 0

    scores_num = pd.to_numeric(master_df.get("integrity_score", pd.Series(dtype=float)), errors="coerce").dropna()
    avg_score = round(float(scores_num.mean()), 2) if not scores_num.empty else 0.0

    risk_col = master_df.get("risk_level", pd.Series(dtype=str)).astype(str)
    high_cnt = int((risk_col == "High").sum())
    med_cnt = int((risk_col == "Medium").sum())
    low_cnt = int((risk_col == "Low").sum())

    cov_num = pd.to_numeric(master_df.get("monitoring_coverage_pct", pd.Series(dtype=float)), errors="coerce").dropna()
    avg_cov = round(float(cov_num.mean()), 2) if not cov_num.empty else 0.0

    return {
        "total_candidates": total_candidates,
        "total_sessions": total_sessions,
        "total_events": total_events,
        "avg_integrity_score": avg_score,
        "high_risk_sessions": high_cnt,
        "medium_risk_sessions": med_cnt,
        "low_risk_sessions": low_cnt,
        "monitoring_coverage_pct": avg_cov,
    }


def build_risk_intelligence(master_df: pd.DataFrame) -> Dict[str, Any]:
    """Build Risk Intelligence distributions, trend, 5-factor contribution, heatmap, and queue."""
    if master_df is None or master_df.empty:
        return {
            "risk_distribution": pd.DataFrame(columns=["risk_level", "count", "percentage"]),
            "risk_trend": pd.DataFrame(),
            "factor_contribution": pd.DataFrame(),
            "department_risk": pd.DataFrame(),
            "risk_heatmap_df": pd.DataFrame(),
            "review_queue": pd.DataFrame(),
            "ethical_notice": ETHICAL_REVIEW_NOTICE,
        }

    df = master_df.copy()
    total = len(df)

    rc = df["risk_level"].astype(str).value_counts()
    dist_rows = []
    for tier in ["High", "Medium", "Low"]:
        cnt = int(rc.get(tier, 0))
        dist_rows.append({
            "risk_level": tier,
            "count": cnt,
            "percentage": round(cnt / max(total, 1) * 100.0, 2),
        })
    risk_distribution = pd.DataFrame(dist_rows)

    risk_trend = pd.DataFrame()
    if "start_time" in df.columns and df["start_time"].notna().any():
        valid_t = df.dropna(subset=["start_time"]).copy()
        n_days = valid_t["start_time"].dt.date.nunique()
        valid_t["time_bucket"] = (
            valid_t["start_time"].dt.date.astype(str)
            if n_days > 1
            else valid_t["start_time"].dt.strftime("%Y-%m-%d %H:00")
        )
        valid_t["_is_high"] = (valid_t["risk_level"] == "High").astype(int)
        valid_t["_is_med"] = (valid_t["risk_level"] == "Medium").astype(int)
        valid_t["_is_low"] = (valid_t["risk_level"] == "Low").astype(int)
        risk_trend = (
            valid_t.groupby("time_bucket", as_index=False)
            .agg(
                sessions=("session_id", "count"),
                avg_weighted_risk=("weighted_risk_score", "mean"),
                avg_integrity_score=("integrity_score", "mean"),
                high_risk_count=("_is_high", "sum"),
                medium_risk_count=("_is_med", "sum"),
                low_risk_count=("_is_low", "sum"),
            )
            .sort_values("time_bucket")
            .round(2)
        )

    factor_defs = [
        ("Tab Switching", "raw_tab_switches", "norm_tab_switches", _DEFAULT_WEIGHTS["tab_switch_freq"]),
        ("Focus Loss", "raw_focus_losses", "norm_focus_losses", _DEFAULT_WEIGHTS["focus_loss_freq"]),
        ("Face Absence", "raw_face_absences", "norm_face_absences", _DEFAULT_WEIGHTS["face_absence_duration"]),
        ("Unusual Event Count", "raw_unusual_events", "norm_unusual_events", _DEFAULT_WEIGHTS["unusual_event_count"]),
        ("Data Quality Gaps", "raw_data_quality_gaps", "norm_data_quality_gaps", _DEFAULT_WEIGHTS["session_data_quality"]),
    ]
    factor_rows = []
    for label, raw_col, norm_col, wt in factor_defs:
        raw_vals = pd.to_numeric(df.get(raw_col, pd.Series(0.0, index=df.index)), errors="coerce").fillna(0.0)
        norm_vals = pd.to_numeric(df.get(norm_col, pd.Series(0.0, index=df.index)), errors="coerce").fillna(0.0)
        weighted_pts = norm_vals * wt
        factor_rows.append({
            "Risk Factor": label,
            "Weight": wt,
            "Total Raw Incidents": round(float(raw_vals.sum()), 2),
            "Mean Normalized Intensity": round(float(norm_vals.mean()), 2),
            "Mean Weighted Contribution": round(float(weighted_pts.mean()), 2),
        })
    factor_df = pd.DataFrame(factor_rows)
    total_weighted = max(float(factor_df["Mean Weighted Contribution"].sum()), 1e-9)
    factor_df["Relative Share (%)"] = (
        factor_df["Mean Weighted Contribution"] / total_weighted * 100.0
    ).round(2)
    factor_df = factor_df.sort_values("Mean Weighted Contribution", ascending=False).reset_index(drop=True)

    dept_risk = (
        df.groupby(["department", "risk_level"], as_index=False)
        .agg(sessions=("session_id", "count"), avg_weighted_risk=("weighted_risk_score", "mean"))
        .round(2)
    )
    heatmap_cols = [c for _, _, c, _ in factor_defs if c in df.columns]
    if heatmap_cols:
        risk_heatmap_df = df.groupby("department")[heatmap_cols].mean().round(2)
        risk_heatmap_df.columns = [
            "Tab Switching", "Focus Loss", "Face Absence", "Unusual Events", "Data Quality Gaps"
        ][: len(heatmap_cols)]
    else:
        risk_heatmap_df = pd.DataFrame()

    df["_risk_rank"] = df["risk_level"].map({"High": 0, "Medium": 1, "Low": 2}).fillna(3)
    queue_cols = [
        "session_id", "candidate_id", "department", "risk_level",
        "weighted_risk_score", "integrity_score", "total_events",
        "tab_switch_count", "focus_lost_count", "face_absence_count",
        "monitoring_coverage_pct", "flag_explanation",
    ]
    avail_q = [c for c in queue_cols if c in df.columns]
    review_queue = (
        df.sort_values(["_risk_rank", "weighted_risk_score", "integrity_score"], ascending=[True, False, True])
        [avail_q]
        .reset_index(drop=True)
    )

    return {
        "risk_distribution": risk_distribution,
        "risk_trend": risk_trend,
        "factor_contribution": factor_df,
        "department_risk": dept_risk,
        "risk_heatmap_df": risk_heatmap_df,
        "review_queue": review_queue,
        "ethical_notice": ETHICAL_REVIEW_NOTICE,
    }


def _describe_cluster_pattern(row: pd.Series, cohort_means: pd.Series) -> Tuple[str, str]:
    """Generate an understandable, strictly behavioral cluster label and description."""
    ev_mean = float(cohort_means.get("total_events", 0.0))
    sc_mean = float(cohort_means.get("integrity_score", 70.0))
    cov_mean = float(cohort_means.get("monitoring_coverage_pct", 90.0))
    tab_mean = float(cohort_means.get("tab_switch_count", 0.0))
    focus_mean = float(cohort_means.get("focus_lost_count", 0.0))
    face_mean = float(cohort_means.get("face_absence_count", 0.0))

    c_ev = float(row.get("total_events", ev_mean))
    c_sc = float(row.get("integrity_score", sc_mean))
    c_cov = float(row.get("monitoring_coverage_pct", cov_mean))
    c_tab = float(row.get("tab_switch_count", 0.0))
    c_foc = float(row.get("focus_lost_count", 0.0))
    c_face = float(row.get("face_absence_count", 0.0))

    if c_cov < max(75.0, cov_mean - 10.0):
        label = "Lower Coverage / Technical Gap Pattern"
    elif c_ev >= ev_mean * 1.25 or (c_tab + c_foc + c_face) > (tab_mean + focus_mean + face_mean) * 1.35:
        label = "High Event Activity Pattern"
    elif c_sc >= sc_mean and c_ev <= ev_mean * 0.95:
        label = "Low Activity Pattern"
    else:
        label = "Moderate Activity Pattern"

    traits: List[str] = [
        f"Avg integrity score {c_sc:.1f} vs cohort {sc_mean:.1f}",
        f"Avg total events {c_ev:.1f} vs cohort {ev_mean:.1f}",
    ]
    if c_tab > tab_mean * 1.2 and c_tab > 0:
        traits.append("elevated tab-switching frequency")
    if c_foc > focus_mean * 1.2 and c_foc > 0:
        traits.append("elevated focus-loss frequency")
    if c_face > face_mean * 1.2 and c_face > 0:
        traits.append("elevated face-not-visible observations")
    if c_cov < cov_mean - 5.0:
        traits.append(f"reduced monitoring coverage ({c_cov:.1f}%)")
    traits.append("behavioral grouping only (not a misconduct label)")

    return label, "; ".join(traits)


def run_kmeans_clustering(
    master_df: pd.DataFrame,
    n_clusters: int = 3,
    features: Optional[Sequence[str]] = None,
    random_state: int = 42,
) -> Dict[str, Any]:
    """
    Perform reproducible K-Means clustering on standardized session features with
    missing-value imputation, Elbow Method inertia sweep, Silhouette Score, and 2D PCA.
    """
    if master_df is None or master_df.empty or len(master_df) < 3:
        return {
            "feasible": False,
            "message": "At least 3 exam sessions are required to run K-Means clustering.",
            "clustered_df": pd.DataFrame(),
            "cluster_stats_df": pd.DataFrame(),
            "cluster_descriptions_df": pd.DataFrame(),
            "elbow_df": pd.DataFrame(),
            "silhouette_score": None,
            "explained_variance_ratio": [0.0, 0.0],
            "features_used": [],
        }

    os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 4))
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA
    from sklearn.impute import SimpleImputer
    from sklearn.metrics import silhouette_score
    from sklearn.preprocessing import StandardScaler

    candidate_features = list(features) if features else list(CLUSTER_FEATURE_CANDIDATES)
    available_features = [
        f for f in candidate_features
        if f in master_df.columns and pd.to_numeric(master_df[f], errors="coerce").notna().any()
    ]
    if not available_features:
        return {
            "feasible": False,
            "message": "No valid numerical features available for clustering.",
            "clustered_df": pd.DataFrame(),
            "cluster_stats_df": pd.DataFrame(),
            "cluster_descriptions_df": pd.DataFrame(),
            "elbow_df": pd.DataFrame(),
            "silhouette_score": None,
            "explained_variance_ratio": [0.0, 0.0],
            "features_used": [],
        }

    X_raw = master_df[available_features].apply(pd.to_numeric, errors="coerce")
    imputer = SimpleImputer(strategy="median")
    X_imp = imputer.fit_transform(X_raw)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_imp)

    n_samples = len(master_df)
    n_unique = int(len(np.unique(np.round(X_scaled, 8), axis=0)))
    if n_unique < 2:
        return {
            "feasible": False,
            "message": "Filtered sessions have identical feature values; clustering requires variance across at least 2 distinct observations.",
            "clustered_df": pd.DataFrame(),
            "cluster_stats_df": pd.DataFrame(),
            "cluster_descriptions_df": pd.DataFrame(),
            "elbow_df": pd.DataFrame(),
            "silhouette_score": None,
            "explained_variance_ratio": [0.0, 0.0],
            "features_used": available_features,
        }

    max_k = min(8, n_unique, n_samples - 1)
    k_eff = max(2, min(int(n_clusters), max_k))

    elbow_rows = []
    for k in range(2, max_k + 1):
        km_k = KMeans(n_clusters=k, random_state=random_state, n_init=10)
        labels_k = km_k.fit_predict(X_scaled)
        sil_k: Optional[float] = None
        if len(np.unique(labels_k)) > 1 and n_samples > k:
            sil_k = round(float(silhouette_score(X_scaled, labels_k)), 4)
        elbow_rows.append({
            "k": k,
            "inertia": round(float(km_k.inertia_), 2),
            "silhouette_score": sil_k,
        })
    elbow_df = pd.DataFrame(elbow_rows)

    km = KMeans(n_clusters=k_eff, random_state=random_state, n_init=10)
    cluster_ids = km.fit_predict(X_scaled)
    n_distinct_labels = int(len(np.unique(cluster_ids)))
    sil_final = (
        round(float(silhouette_score(X_scaled, cluster_ids)), 4)
        if n_distinct_labels > 1 and n_samples > n_distinct_labels
        else None
    )

    if X_scaled.shape[1] >= 2:
        pca = PCA(n_components=2, random_state=random_state)
        coords = pca.fit_transform(X_scaled)
        var_ratio = [round(float(v) * 100.0, 2) for v in pca.explained_variance_ratio_]
    else:
        coords = np.column_stack([X_scaled[:, 0], np.zeros(n_samples)])
        var_ratio = [100.0, 0.0]

    clustered_df = master_df.copy().reset_index(drop=True)
    for i, f in enumerate(available_features):
        clustered_df[f] = np.round(X_imp[:, i], 2)
    clustered_df["cluster_id"] = cluster_ids
    clustered_df["pca_1"] = np.round(coords[:, 0], 4)
    clustered_df["pca_2"] = np.round(coords[:, 1], 4)

    cohort_means = clustered_df[available_features].mean()
    cluster_means = clustered_df.groupby("cluster_id")[available_features].mean().round(2)
    cluster_counts = clustered_df["cluster_id"].value_counts()

    label_map: Dict[int, str] = {}
    desc_rows = []
    used_names: Dict[str, int] = {}
    for cid, mean_row in cluster_means.iterrows():
        base_label, desc_text = _describe_cluster_pattern(mean_row, cohort_means)
        seen = used_names.get(base_label, 0) + 1
        used_names[base_label] = seen
        final_label = base_label if seen == 1 else f"{base_label} ({seen})"
        label_map[int(cid)] = final_label
        cnt = int(cluster_counts.get(cid, 0))
        desc_rows.append({
            "Cluster ID": int(cid),
            "Behavioral Pattern": final_label,
            "Session Count": cnt,
            "Cohort Share (%)": round(cnt / n_samples * 100.0, 2),
            "Pattern Characteristics": desc_text,
        })

    clustered_df["cluster_label"] = clustered_df["cluster_id"].map(label_map)
    cluster_descriptions_df = pd.DataFrame(desc_rows).sort_values("Cluster ID").reset_index(drop=True)

    cluster_stats_df = cluster_means.reset_index().rename(columns={"cluster_id": "Cluster ID"})
    cluster_stats_df.insert(1, "Behavioral Pattern", cluster_stats_df["Cluster ID"].map(label_map))
    cluster_stats_df.insert(2, "Sessions", cluster_stats_df["Cluster ID"].map(cluster_counts.to_dict()))

    return {
        "feasible": True,
        "message": f"K-Means converged for K={k_eff} (random_state={random_state}).",
        "k_used": k_eff,
        "clustered_df": clustered_df,
        "cluster_stats_df": cluster_stats_df,
        "cluster_descriptions_df": cluster_descriptions_df,
        "elbow_df": elbow_df,
        "silhouette_score": sil_final,
        "explained_variance_ratio": var_ratio,
        "features_used": available_features,
    }


def run_isolation_forest_anomaly_detection(
    master_df: pd.DataFrame,
    contamination: float = 0.08,
    features: Optional[Sequence[str]] = None,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Identify statistically unusual sessions using Isolation Forest + IQR/Z-score consensus."""
    if master_df is None or master_df.empty or len(master_df) < 5:
        return {
            "feasible": False,
            "message": "At least 5 sessions are required for Isolation Forest anomaly detection.",
            "anomaly_df": pd.DataFrame(),
            "flagged_df": pd.DataFrame(),
            "feature_contributions_df": pd.DataFrame(),
            "summary": {"total_sessions": 0 if master_df is None else len(master_df), "anomalies_detected": 0, "anomaly_rate_pct": 0.0},
        }

    os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 4))
    from sklearn.ensemble import IsolationForest
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler

    candidate_features = list(features) if features else [
        "duration_minutes",
        "total_events",
        "tab_switch_count",
        "focus_lost_count",
        "face_absence_count",
        "unusual_event_count",
        "integrity_score",
    ]
    avail = [
        f for f in candidate_features
        if f in master_df.columns and pd.to_numeric(master_df[f], errors="coerce").notna().any()
    ]
    if not avail:
        return {
            "feasible": False,
            "message": "No valid numeric features available for anomaly detection.",
            "anomaly_df": pd.DataFrame(),
            "flagged_df": pd.DataFrame(),
            "feature_contributions_df": pd.DataFrame(),
            "summary": {"total_sessions": len(master_df), "anomalies_detected": 0, "anomaly_rate_pct": 0.0},
        }

    df = master_df.copy().reset_index(drop=True)
    X_raw = df[avail].apply(pd.to_numeric, errors="coerce")
    X_imp = SimpleImputer(strategy="median").fit_transform(X_raw)
    X_scaled = StandardScaler().fit_transform(X_imp)

    contam = float(np.clip(contamination, 0.01, 0.45))
    iso = IsolationForest(contamination=contam, random_state=random_state, n_estimators=150)
    preds = iso.fit_predict(X_scaled)
    raw_scores = -iso.score_samples(X_scaled)

    df["isolation_anomaly"] = preds == -1
    df["anomaly_score"] = np.round(raw_scores, 4)

    work_df = df[["session_id", "candidate_id"] + avail].copy()
    for i, f in enumerate(avail):
        work_df[f] = X_imp[:, i]
    iqr_res, _ = detect_iqr_outliers(work_df, avail)
    z_res, _ = detect_zscore_outliers(iqr_res, avail)
    df["iqr_flagged"] = z_res["iqr_is_outlier"].values
    df["zscore_flagged"] = z_res["zscore_is_outlier"].values

    abs_z = np.abs(X_scaled)
    explanations: List[str] = []
    top_contrib_counts: Dict[str, int] = {f: 0 for f in avail}
    for row_idx in range(len(df)):
        order = np.argsort(abs_z[row_idx])[::-1]
        parts: List[str] = []
        for idx_rank, col_idx in enumerate(order[:3]):
            z_val = float(abs_z[row_idx, col_idx])
            feat_name = avail[col_idx]
            if z_val >= 1.2 or idx_rank == 0:
                if df.loc[row_idx, "isolation_anomaly"]:
                    top_contrib_counts[feat_name] += 1
                direction = "high" if X_scaled[row_idx, col_idx] >= 0 else "low"
                parts.append(
                    f"{feat_name.replace('_', ' ').title()} ({direction}: {X_imp[row_idx, col_idx]:.1f}, |z|={z_val:.2f})"
                )
        explanations.append("; ".join(parts) if parts else "Composite multi-feature multivariate pattern")

    df["contributing_features"] = explanations
    df["analytical_note"] = np.where(
        df["isolation_anomaly"],
        "Statistically unusual numeric pattern — verify context (duration, camera/network) before human review; NOT proof of misconduct.",
        "Within expected multivariate cohort distribution.",
    )

    flagged_df = (
        df[df["isolation_anomaly"]]
        .sort_values("anomaly_score", ascending=False)
        [[
            "session_id", "candidate_id", "department", "anomaly_score",
            "iqr_flagged", "zscore_flagged", "integrity_score", "total_events",
            "duration_minutes", "contributing_features", "analytical_note",
        ]]
        .reset_index(drop=True)
    )

    contrib_rows = [
        {
            "Feature": f.replace("_", " ").title(),
            "Anomalies Driven (Top-3)": top_contrib_counts[f],
            "Mean |Z-Score| Among Anomalies": round(float(abs_z[df["isolation_anomaly"].values, i].mean()), 2)
            if df["isolation_anomaly"].any()
            else 0.0,
        }
        for i, f in enumerate(avail)
    ]
    contrib_df = pd.DataFrame(contrib_rows).sort_values("Mean |Z-Score| Among Anomalies", ascending=False).reset_index(drop=True)

    n_anom = int(df["isolation_anomaly"].sum())
    return {
        "feasible": True,
        "message": f"Isolation Forest identified {n_anom} statistically unusual session(s).",
        "anomaly_df": df,
        "flagged_df": flagged_df,
        "feature_contributions_df": contrib_df,
        "summary": {
            "total_sessions": len(df),
            "anomalies_detected": n_anom,
            "anomaly_rate_pct": round(n_anom / len(df) * 100.0, 2),
            "consensus_with_statistical": int((df["isolation_anomaly"] & (df["iqr_flagged"] | df["zscore_flagged"])).sum()),
        },
    }


def compute_cohort_analytics(
    master_df: pd.DataFrame,
    events_df: pd.DataFrame,
) -> Dict[str, Any]:
    """Compute department summaries, event frequencies, and Kruskal-Wallis testing."""
    if master_df is None or master_df.empty:
        return {
            "cohort_summary_df": pd.DataFrame(),
            "dept_event_df": pd.DataFrame(),
            "statistical_test": {"valid": False, "kruskal_h": None, "p_value": None, "summary": "Insufficient cohort data."},
        }

    df = master_df.copy()
    df["_is_high"] = (df["risk_level"] == "High").astype(int)

    cohort_summary = (
        df.groupby("department", as_index=False)
        .agg(
            candidates=("candidate_id", "nunique"),
            sessions=("session_id", "nunique"),
            mean_score=("integrity_score", "mean"),
            median_score=("integrity_score", "median"),
            std_score=("integrity_score", "std"),
            q1_score=("integrity_score", lambda s: s.dropna().quantile(0.25) if not s.dropna().empty else np.nan),
            q3_score=("integrity_score", lambda s: s.dropna().quantile(0.75) if not s.dropna().empty else np.nan),
            mean_events=("total_events", "mean"),
            mean_coverage_pct=("monitoring_coverage_pct", "mean"),
            high_risk_sessions=("_is_high", "sum"),
        )
        .round(2)
    )
    cohort_summary["iqr_score"] = (cohort_summary["q3_score"] - cohort_summary["q1_score"]).round(2)
    cohort_summary["std_score"] = cohort_summary["std_score"].fillna(0.0).round(2)
    cohort_summary["high_risk_pct"] = (
        cohort_summary["high_risk_sessions"] / np.maximum(cohort_summary["sessions"], 1) * 100.0
    ).round(2)
    cohort_summary = cohort_summary.sort_values("mean_score", ascending=False).reset_index(drop=True)

    dept_event_df = pd.DataFrame()
    if events_df is not None and not events_df.empty and {"session_id", "event_type"}.issubset(events_df.columns):
        s_dept = df[["session_id", "department"]].drop_duplicates()
        ev_d = events_df.copy()
        ev_d["session_id"] = ev_d["session_id"].astype(str)
        ev_d = ev_d.merge(s_dept, on="session_id", how="inner")
        if not ev_d.empty:
            dept_event_df = (
                ev_d.groupby(["department", "event_type"], as_index=False)
                .size()
                .rename(columns={"size": "event_count"})
            )

    groups = [
        pd.to_numeric(g["integrity_score"], errors="coerce").dropna().to_numpy()
        for _, g in df.groupby("department")
    ]
    valid_groups = [g for g in groups if len(g) >= 2]
    if len(valid_groups) >= 2:
        try:
            h_stat, p_val = scipy_stats.kruskal(*valid_groups)
            sig = float(p_val) < 0.05
            stat_test = {
                "valid": True,
                "kruskal_h": round(float(h_stat), 4),
                "p_value": round(float(p_val), 6),
                "significant": sig,
                "summary": (
                    f"Kruskal-Wallis H={h_stat:.3f}, p={p_val:.4f} across {len(valid_groups)} groups "
                    + ("(statistically significant difference in score distributions, p < 0.05)." if sig else "(no statistically significant cohort score difference, p >= 0.05).")
                ),
            }
        except Exception:
            stat_test = {"valid": False, "kruskal_h": None, "p_value": None, "summary": "Cohort score distributions are identical."}
    else:
        stat_test = {"valid": False, "kruskal_h": None, "p_value": None, "summary": "At least 2 groups with >= 2 scored sessions needed for Kruskal-Wallis testing."}

    return {
        "cohort_summary_df": cohort_summary,
        "dept_event_df": dept_event_df,
        "statistical_test": stat_test,
    }


def analyze_monitoring_coverage(
    master_df: pd.DataFrame,
    events_df: pd.DataFrame,
    face_ground_truth: Optional[pd.DataFrame] = None,
    raw_events: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """Evaluate coverage while separating camera/network gaps from behavioral face absence."""
    if master_df is None or master_df.empty:
        return {
            "summary": {
                "avg_coverage_pct": 0.0,
                "full_coverage_sessions": 0,
                "partial_coverage_sessions": 0,
                "sessions_with_camera_gaps": 0,
                "sessions_with_network_gaps": 0,
                "face_not_visible_events": 0,
                "camera_gap_events": 0,
                "network_reconnect_events": 0,
                "raw_missing_confidence_events": 0,
            },
            "breakdown_df": pd.DataFrame(),
            "session_coverage_df": pd.DataFrame(),
            "limitations": ["No session records match current filters."],
        }

    total_sess = len(master_df)
    avg_cov = round(float(master_df["monitoring_coverage_pct"].mean()), 2)
    full_cov = int((master_df["monitoring_coverage_pct"] >= 95.0).sum())
    partial_cov = total_sess - full_cov
    cam_gap_sess = int(master_df["has_camera_gap"].sum())
    net_gap_sess = int(master_df["has_network_gap"].sum())

    face_behav_cnt = int(master_df["face_absence_count"].sum())
    cam_gap_cnt = int(master_df["camera_unavailable_count"].sum())
    net_recon_cnt = int(master_df["reconnection_count"].sum())

    raw_missing_conf = 0
    if raw_events is not None and not raw_events.empty and "confidence" in raw_events.columns:
        raw_missing_conf = int(raw_events["confidence"].isna().sum())

    gt_unavail_cnt = 0
    gt_face_absent_cnt = 0
    gt_low_conf_cnt = 0
    if face_ground_truth is not None and not face_ground_truth.empty and "detected_state" in face_ground_truth.columns:
        gt_unavail_cnt = int((face_ground_truth["detected_state"] == "detection_unavailable").sum())
        gt_face_absent_cnt = int((face_ground_truth["detected_state"] == "face_absent").sum())
        if "confidence" in face_ground_truth.columns:
            gt_low_conf_cnt = int((pd.to_numeric(face_ground_truth["confidence"], errors="coerce") < 0.65).sum())

    breakdown_df = pd.DataFrame([
        {
            "Telemetry Signal": "Behavioral Face Not Visible (face_absent / left_seat)",
            "Observed Count": face_behav_cnt,
            "Classification": "Behavioral Indicator (Review Required)",
            "Treatment Rule": "Flag for human review; verify posture/lighting before scoring.",
        },
        {
            "Telemetry Signal": "Technical Camera / Webcam Unavailable (events)",
            "Observed Count": cam_gap_cnt,
            "Classification": "Technical Data Gap",
            "Treatment Rule": "NEVER treated as misconduct; lowers monitoring coverage %.",
        },
        {
            "Telemetry Signal": "Network Disconnect / Reconnection Events",
            "Observed Count": net_recon_cnt,
            "Classification": "Technical Connectivity Gap",
            "Treatment Rule": "Decouple from tab-switch/focus penalties around outages.",
        },
        {
            "Telemetry Signal": "Raw Events Missing CV Confidence Score",
            "Observed Count": raw_missing_conf,
            "Classification": "Unmeasured CV Confidence",
            "Treatment Rule": "Expected on normal heartbeats or non-CV logs; do not infer fault.",
        },
        {
            "Telemetry Signal": "Face Benchmark: Detection Unavailable (Seed 42 CV Ref)",
            "Observed Count": gt_unavail_cnt,
            "Classification": "Technical Occlusion / Lighting Gap",
            "Treatment Rule": f"Excluded from binary misconduct claims ({gt_face_absent_cnt} absent, {gt_low_conf_cnt} confidence < 0.65).",
        },
    ])

    session_cov_cols = [
        "session_id", "candidate_id", "department", "status",
        "monitoring_coverage_pct", "total_events", "face_absence_count",
        "camera_unavailable_count", "reconnection_count", "has_missing_data",
    ]
    session_coverage_df = (
        master_df[[c for c in session_cov_cols if c in master_df.columns]]
        .sort_values("monitoring_coverage_pct", ascending=True)
        .reset_index(drop=True)
    )

    limitations = [
        f"Mean monitoring coverage across {total_sess} sessions is {avg_cov:.2f}% ({partial_cov} session(s) < 95% coverage).",
        f"Technical connectivity/camera gaps ({cam_gap_cnt} camera-gap events, {net_recon_cnt} reconnects, {net_gap_sess} interrupted/reconnect sessions) are isolated from behavioral face absence ({face_behav_cnt} events).",
    ]
    if raw_missing_conf > 0:
        limitations.append(
            f"Raw event telemetry contains {raw_missing_conf:,} record(s) without populated CV confidence (primarily baseline normal heartbeats)."
        )
    if gt_unavail_cnt > 0:
        limitations.append(
            f"Reference CV benchmark records {gt_unavail_cnt} detection_unavailable frame(s) and {gt_low_conf_cnt} low-confidence (<0.65) sample(s), demonstrating lighting/hardware limits."
        )

    return {
        "summary": {
            "avg_coverage_pct": avg_cov,
            "full_coverage_sessions": full_cov,
            "partial_coverage_sessions": partial_cov,
            "sessions_with_camera_gaps": cam_gap_sess,
            "sessions_with_network_gaps": net_gap_sess,
            "face_not_visible_events": face_behav_cnt,
            "camera_gap_events": cam_gap_cnt,
            "network_reconnect_events": net_recon_cnt,
            "raw_missing_confidence_events": raw_missing_conf,
        },
        "breakdown_df": breakdown_df,
        "session_coverage_df": session_coverage_df,
        "limitations": limitations,
    }


def build_data_quality_monitor(
    raw_datasets: Dict[str, pd.DataFrame],
    pipeline_results: Dict[str, Any],
    audit_report: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Consolidate pre-cleaning raw diagnostics and post-cleaning validation checks."""
    candidates = pipeline_results.get("candidates", pd.DataFrame())
    sessions = pipeline_results.get("sessions", pd.DataFrame())
    events = pipeline_results.get("events", pd.DataFrame())
    scores = pipeline_results.get("scores", pd.DataFrame())

    dq_score = generate_data_quality_score(events, sessions, scores, candidates)
    ev_check = check_missing_duplicate_events(events)
    ooo_df = detect_out_of_order_timestamps(events, sessions)
    num_val_df = validate_numerical_metrics(sessions, scores)

    table_health_rows = []
    for key in ["candidates", "sessions", "events", "scores", "risk", "ai_reports"]:
        raw_df = raw_datasets.get(key, pd.DataFrame()) if raw_datasets else pd.DataFrame()
        clean_df = pipeline_results.get(key, pd.DataFrame())
        raw_nulls = int(raw_df.isna().sum().sum()) if isinstance(raw_df, pd.DataFrame) and not raw_df.empty else 0
        raw_dups = int(raw_df.duplicated().sum()) if isinstance(raw_df, pd.DataFrame) and not raw_df.empty else 0
        clean_nulls = int(clean_df.isna().sum().sum()) if isinstance(clean_df, pd.DataFrame) and not clean_df.empty else 0
        clean_dups = int(clean_df.duplicated().sum()) if isinstance(clean_df, pd.DataFrame) and not clean_df.empty else 0
        table_health_rows.append({
            "Dataset": key,
            "Raw Rows": len(raw_df) if isinstance(raw_df, pd.DataFrame) else 0,
            "Clean Rows": len(clean_df) if isinstance(clean_df, pd.DataFrame) else 0,
            "Raw Missing Cells": raw_nulls,
            "Clean Missing Cells": clean_nulls,
            "Raw Duplicate Rows": raw_dups,
            "Clean Duplicate Rows": clean_dups,
        })
    table_health_df = pd.DataFrame(table_health_rows)

    sess_audit = pipeline_results.get("session_audit", {})
    ev_audit = pipeline_results.get("event_audit", {})
    cand_audit = pipeline_results.get("candidate_audit", {})
    orphans = (audit_report or {}).get("orphan_audit", {})

    interrupted_sessions = (
        int((sessions["status"].astype(str).str.lower() != "completed").sum())
        if not sessions.empty and "status" in sessions.columns
        else 0
    )

    inconsistency_df = pd.DataFrame([
        {"Check Category": "Duplicate Candidates Removed", "Observed Count": int(cand_audit.get("duplicates_removed", 0)), "Status": "Handled"},
        {"Check Category": "Duplicate Events Removed", "Observed Count": int(ev_audit.get("duplicates_removed", 0)), "Status": "Handled"},
        {"Check Category": "Invalid/Negative Session Durations Repaired", "Observed Count": int(sess_audit.get("invalid_durations_detected", 0)), "Status": "Handled"},
        {"Check Category": "Raw Sessions Missing End Time", "Observed Count": int(raw_datasets.get("sessions", pd.DataFrame()).get("end_time", pd.Series(dtype=object)).isna().sum()) if raw_datasets and "sessions" in raw_datasets and "end_time" in raw_datasets["sessions"].columns else 0, "Status": "Imputed from duration"},
        {"Check Category": "Orphan Sessions (Missing Candidate Link)", "Observed Count": int(orphans.get("orphan_sessions", 0)), "Status": "Pass" if orphans.get("orphan_sessions", 0) == 0 else "Warning"},
        {"Check Category": "Orphan Events Removed/Detected", "Observed Count": int(ev_audit.get("orphan_events_removed", orphans.get("orphan_events", 0))), "Status": "Verified"},
        {"Check Category": "Out-of-Order Event Timestamps", "Observed Count": int(len(ooo_df)), "Status": "Pass" if len(ooo_df) == 0 else "Warning"},
        {"Check Category": "Non-Completed / Interrupted Sessions", "Observed Count": interrupted_sessions, "Status": "Review Context"},
    ])

    return {
        "dq_score": dq_score,
        "checklist_df": pipeline_results.get("data_quality_report", {}).get("checks_table", pd.DataFrame()),
        "table_health_df": table_health_df,
        "inconsistency_df": inconsistency_df,
        "numerical_validation_df": num_val_df,
        "ooo_events_df": ooo_df,
        "clean_events_audit": ev_check,
    }


def compare_sessions_detail(
    master_df: pd.DataFrame,
    events_df: pd.DataFrame,
    session_ids: Sequence[str],
) -> Dict[str, Any]:
    """Compare two or more selected sessions across score, risk, event counts, and coverage."""
    if master_df is None or master_df.empty or not session_ids:
        return {"comparison_df": pd.DataFrame(), "event_matrix_df": pd.DataFrame()}

    selected = [str(s) for s in session_ids]
    sub = master_df[master_df["session_id"].astype(str).isin(selected)].copy()
    if sub.empty:
        return {"comparison_df": pd.DataFrame(), "event_matrix_df": pd.DataFrame()}

    comp_cols = [
        "session_id", "candidate_id", "department", "status", "duration_minutes",
        "integrity_score", "weighted_risk_score", "risk_level", "total_events",
        "tab_switch_count", "focus_lost_count", "face_absence_count",
        "reconnection_count", "camera_unavailable_count", "monitoring_coverage_pct",
    ]
    avail = [c for c in comp_cols if c in sub.columns]
    comparison_df = sub[avail].reset_index(drop=True)

    event_matrix_df = pd.DataFrame()
    if events_df is not None and not events_df.empty and {"session_id", "event_type"}.issubset(events_df.columns):
        ev_sub = events_df[events_df["session_id"].astype(str).isin(selected)]
        if not ev_sub.empty:
            event_matrix_df = (
                ev_sub.groupby(["session_id", "event_type"], as_index=False)
                .size()
                .rename(columns={"size": "count"})
            )

    return {
        "comparison_df": comparison_df,
        "event_matrix_df": event_matrix_df,
    }


def get_session_event_timeline(
    events_df: pd.DataFrame,
    sessions_df: Optional[pd.DataFrame] = None,
    session_ids: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Return chronologically sorted event timeline with severity labels and elapsed minutes."""
    if events_df is None or events_df.empty:
        return pd.DataFrame(columns=[
            "event_id", "session_id", "candidate_id", "event_type",
            "event_time", "severity", "severity_label", "elapsed_minutes",
        ])

    df = events_df.copy()
    df["session_id"] = df["session_id"].astype(str).str.strip()
    if session_ids:
        sid_set = {str(s) for s in session_ids}
        df = df[df["session_id"].isin(sid_set)].copy()

    if df.empty:
        return df

    time_col = "event_time" if "event_time" in df.columns else ("timestamp" if "timestamp" in df.columns else None)
    if time_col:
        df["event_time"] = pd.to_datetime(df[time_col], errors="coerce")
    else:
        df["event_time"] = pd.NaT

    sev_map = {0: "Normal (Tier 0)", 1: "Warning (Tier 1)", 2: "Critical (Tier 2)"}
    if "severity" in df.columns:
        df["severity_label"] = pd.to_numeric(df["severity"], errors="coerce").fillna(1).astype(int).map(sev_map).fillna("Other")
    else:
        df["severity"] = 1
        df["severity_label"] = "Warning (Tier 1)"

    if sessions_df is not None and not sessions_df.empty and {"session_id", "start_time"}.issubset(sessions_df.columns):
        st_df = sessions_df[["session_id", "start_time"]].drop_duplicates(subset=["session_id"]).copy()
        st_df["session_id"] = st_df["session_id"].astype(str).str.strip()
        st_df["session_start"] = pd.to_datetime(st_df["start_time"], errors="coerce")
        df = df.merge(st_df[["session_id", "session_start"]], on="session_id", how="left")
        df["elapsed_minutes"] = ((df["event_time"] - df["session_start"]).dt.total_seconds() / 60.0).round(2)
        df = df.drop(columns=["session_start"], errors="ignore")
    else:
        df["elapsed_minutes"] = np.nan

    keep_cols = [
        c for c in [
            "event_id", "session_id", "candidate_id", "event_type",
            "event_time", "elapsed_minutes", "severity", "severity_label",
            "duration_seconds", "confidence", "out_of_order",
        ]
        if c in df.columns
    ]
    return df.sort_values("event_time", ascending=True, na_position="last")[keep_cols].reset_index(drop=True)


def generate_smart_insights(
    master_df: pd.DataFrame,
    events_df: pd.DataFrame,
    cohort_res: Optional[Dict[str, Any]] = None,
    coverage_res: Optional[Dict[str, Any]] = None,
    anomaly_res: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Generate structured Observed Facts, Statistical Interpretations, Explanations, and Review Guidance."""
    if master_df is None or master_df.empty:
        empty_df = pd.DataFrame(columns=["Category", "Observed Fact", "Statistical Interpretation", "Possible Explanations", "Recommendation for Human Review"])
        return {"insights_df": empty_df, "headline_stats": {}}

    kpis = compute_executive_kpis(master_df, events_df)
    ev_dist = analyze_event_distributions(events_df)
    freq_tbl = ev_dist.get("frequency_table", pd.DataFrame())
    chi_res = validate_event_distributions(events_df)

    if cohort_res is None:
        cohort_res = compute_cohort_analytics(master_df, events_df)
    if coverage_res is None:
        coverage_res = analyze_monitoring_coverage(master_df, events_df)

    insights: List[Dict[str, str]] = []

    if not freq_tbl.empty:
        top_ev = freq_tbl.iloc[0]
        top_ev_name = str(top_ev["event_type"])
        top_ev_cnt = int(top_ev["count"])
        top_ev_pct = float(top_ev["percentage"])
        non_norm = freq_tbl[freq_tbl["event_type"] != "normal_activity"]
        top_flag_txt = (
            f" Highest non-normal category: '{non_norm.iloc[0]['event_type']}' ({int(non_norm.iloc[0]['count']):,}, {float(non_norm.iloc[0]['percentage']):.1f}%)."
            if not non_norm.empty
            else ""
        )
        insights.append({
            "Category": "Event Category Dominance",
            "Observed Fact": f"'{top_ev_name}' is the highest-frequency event ({top_ev_cnt:,} of {len(events_df):,}, {top_ev_pct:.1f}%).{top_flag_txt}",
            "Statistical Interpretation": chi_res.get("interpretation", "Insufficient data for uniformity test."),
            "Possible Explanations": "Baseline proctoring clients log periodic normal heartbeats frequently, whereas browser focus blur or webcam occlusion depends on environment and exam design.",
            "Recommendation for Human Review": "Filter dashboards to non-normal behavioral events when prioritizing review time so normal heartbeats do not mask alerts.",
        })

    rc = master_df["risk_level"].astype(str).value_counts()
    top_risk = str(rc.index[0]) if not rc.empty else "Medium"
    top_risk_cnt = int(rc.iloc[0]) if not rc.empty else 0
    top_risk_pct = round(top_risk_cnt / max(len(master_df), 1) * 100.0, 1)
    insights.append({
        "Category": "Risk Tier Distribution",
        "Observed Fact": f"'{top_risk}' is the most common risk tier ({top_risk_cnt} of {len(master_df)} sessions, {top_risk_pct}%), with {kpis['high_risk_sessions']} High Risk sessions.",
        "Statistical Interpretation": f"High Risk represents {round(kpis['high_risk_sessions']/max(len(master_df),1)*100, 1)}% of the active selection.",
        "Possible Explanations": "Risk tier boundaries reflect either dataset threshold calibration or clusters of repeated browser/camera events.",
        "Recommendation for Human Review": "Start supervisory review with the High Risk queue while inspecting underlying contributing indicators rather than raw scores alone.",
    })

    sc_vals = pd.to_numeric(master_df["integrity_score"], errors="coerce").dropna()
    if not sc_vals.empty:
        sc_mean = float(sc_vals.mean())
        sc_med = float(sc_vals.median())
        sc_std = float(sc_vals.std(ddof=1)) if len(sc_vals) > 1 else 0.0
        sc_iqr = float(sc_vals.quantile(0.75) - sc_vals.quantile(0.25))
        insights.append({
            "Category": "Integrity Score Distribution",
            "Observed Fact": f"Mean integrity score is {sc_mean:.2f} (median {sc_med:.2f}, SD {sc_std:.2f}, IQR {sc_iqr:.2f}) across {len(sc_vals)} scored sessions.",
            "Statistical Interpretation": (
                f"Mean and median differ by {abs(sc_mean - sc_med):.2f} pts, indicating "
                + ("slight skewness in tail scores." if abs(sc_mean - sc_med) > 2.0 else "roughly balanced central tendency.")
            ),
            "Possible Explanations": "Differences in exam duration, multi-indicator frequency, and hardware stability spread scores across Low, Medium, and High bands.",
            "Recommendation for Human Review": "Inspect sessions below cohort Q1 alongside duration and monitoring coverage before drawing conclusions.",
        })

    multi_vector = int(
        (((master_df["tab_switch_count"] + master_df["focus_lost_count"]) >= 2) & (master_df["face_absence_count"] >= 1)).sum()
    ) if len(master_df) else 0
    anom_cnt = anomaly_res["summary"]["anomalies_detected"] if anomaly_res and anomaly_res.get("feasible") else int((master_df["unusual_event_count"] > master_df["unusual_event_count"].quantile(0.90)).sum())
    insights.append({
        "Category": "Unusual Behavioral Patterns",
        "Observed Fact": f"{anom_cnt} session(s) show statistically elevated multivariate/unusual activity ({multi_vector} with concurrent browser + face-absence flags); {int(((master_df['unusual_event_count'] > 0).sum()))} session(s) have at least 1 non-baseline event.",
        "Statistical Interpretation": "High-percentile or Isolation Forest flags identify multivariate outliers relative to cohort distributions.",
        "Possible Explanations": "Could stem from multi-monitor workflows, brief interruptions, noisy CV confidence frames, or unauthorized reference lookup.",
        "Recommendation for Human Review": "Examine exact chronological event timelines for flagged sessions to verify whether multiple indicators co-occurred intentionally.",
    })

    miss_cnt = int(master_df["has_missing_data"].sum())
    cov_s = coverage_res.get("summary", {})
    insights.append({
        "Category": "Missing Data & Monitoring Coverage",
        "Observed Fact": f"{miss_cnt} of {len(master_df)} session(s) show incomplete data or technical gaps; mean coverage is {cov_s.get('avg_coverage_pct', 0.0):.2f}%.",
        "Statistical Interpretation": f"{cov_s.get('sessions_with_camera_gaps', 0)} session(s) have camera unavailability gaps and {cov_s.get('sessions_with_network_gaps', 0)} show network interruptions/reconnections.",
        "Possible Explanations": "Low bandwidth, browser camera permissions, hardware disconnects, or missing confidence telemetry on heartbeat records.",
        "Recommendation for Human Review": "Treat reduced coverage as unverified observation rather than misconduct; verify technical logs separately.",
    })

    cohort_df = cohort_res.get("cohort_summary_df", pd.DataFrame())
    stat_test = cohort_res.get("statistical_test", {})
    if not cohort_df.empty and len(cohort_df) >= 2:
        best_row = cohort_df.iloc[0]
        worst_row = cohort_df.iloc[-1]
        gap = float(best_row["mean_score"]) - float(worst_row["mean_score"])
        insights.append({
            "Category": "Department / Cohort Score Comparison",
            "Observed Fact": f"Highest department average is '{best_row['department']}' ({best_row['mean_score']:.2f}) vs lowest '{worst_row['department']}' ({worst_row['mean_score']:.2f}), a {gap:.2f}-pt difference.",
            "Statistical Interpretation": stat_test.get("summary", "Kruskal-Wallis cohort comparison computed."),
            "Possible Explanations": "Exam length, subject task structure (e.g., coding/drawing), or hardware setup differences can affect average flag volume across cohorts.",
            "Recommendation for Human Review": "Compare cohorts using rate-normalized events/hour before applying identical thresholds across all departments.",
        })

    if len(master_df) > 5 and master_df["duration_minutes"].std() > 0 and master_df["total_events"].std() > 0:
        r_dur, p_dur = scipy_stats.pearsonr(
            pd.to_numeric(master_df["duration_minutes"], errors="coerce").fillna(0.0),
            pd.to_numeric(master_df["total_events"], errors="coerce").fillna(0.0),
        )
        insights.append({
            "Category": "Session Duration vs Event Volume",
            "Observed Fact": f"Across {len(master_df)} sessions, mean duration is {master_df['duration_minutes'].mean():.1f} min and mean events/session is {master_df['total_events'].mean():.1f}.",
            "Statistical Interpretation": f"Pearson r = {r_dur:.3f} (p = {p_dur:.4f}) between exam duration and total event count.",
            "Possible Explanations": "Longer exams naturally provide greater exposure time for both normal heartbeats and occasional focus/camera events.",
            "Recommendation for Human Review": "Evaluate longer 120m/180m sessions using event density per hour instead of raw cumulative counts alone.",
        })

    return {
        "insights_df": pd.DataFrame(insights),
        "headline_stats": {
            "avg_integrity_score": kpis["avg_integrity_score"],
            "avg_coverage_pct": kpis["monitoring_coverage_pct"],
            "missing_data_sessions": miss_cnt,
            "anomalous_sessions": anom_cnt,
        },
    }


def export_dataframe_csv_bytes(df: pd.DataFrame) -> bytes:
    """Serialize any DataFrame safely to UTF-8-SIG CSV bytes for browser download."""
    if df is None or df.empty:
        return b"Info\nNo records available for the selected filters.\n"
    return df.to_csv(index=False).encode("utf-8-sig")


def build_sprint7_pdf_report(
    kpis: Dict[str, Any],
    master_df: pd.DataFrame,
    risk_res: Dict[str, Any],
    cluster_res: Optional[Dict[str, Any]],
    cohort_res: Dict[str, Any],
    coverage_res: Dict[str, Any],
    insights_res: Dict[str, Any],
    source_provenance: str = "Team 4 Smart Exam Monitoring",
) -> bytes:
    """Generate a downloadable multi-section PDF report with embedded Matplotlib chart panels."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import inch
    from reportlab.platypus import Image as RLImage, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=letter, topMargin=0.55 * inch, bottomMargin=0.55 * inch, leftMargin=0.55 * inch, rightMargin=0.55 * inch)
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("Sprint7Title", parent=styles["Heading1"], fontSize=16, textColor=colors.HexColor("#0a0e27"), spaceAfter=4)
    subtitle_style = ParagraphStyle("Sprint7Sub", parent=styles["Normal"], fontSize=9, textColor=colors.HexColor("#475569"), spaceAfter=10)
    h2_style = ParagraphStyle("Sprint7H2", parent=styles["Heading2"], fontSize=12, textColor=colors.HexColor("#131842"), spaceBefore=10, spaceAfter=6)
    body_style = ParagraphStyle("Sprint7Body", parent=styles["Normal"], fontSize=8.5, leading=11.5, textColor=colors.HexColor("#1e293b"))
    notice_style = ParagraphStyle("Sprint7Notice", parent=styles["Normal"], fontSize=8.2, leading=11, backColor=colors.HexColor("#eef2ff"), borderPadding=6, textColor=colors.HexColor("#1e1b4b"))

    story: List[Any] = [
        Paragraph("Smart Exam Monitoring & Integrity Analytics — Sprint 7 Report", title_style),
        Paragraph(f"Team 4 Data Science Analytics | Source: {source_provenance} | Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}", subtitle_style),
        Paragraph(ETHICAL_REVIEW_NOTICE, notice_style),
        Spacer(1, 10),
    ]

    story.append(Paragraph("1. Executive Dashboard KPIs", h2_style))
    kpi_rows = [
        ["Metric", "Value", "Metric", "Value"],
        ["Total Candidates", f"{kpis.get('total_candidates', 0):,}", "Total Exam Sessions", f"{kpis.get('total_sessions', 0):,}"],
        ["Total Monitoring Events", f"{kpis.get('total_events', 0):,}", "Avg Integrity Score", f"{kpis.get('avg_integrity_score', 0.0):.2f}"],
        ["High Risk Sessions", f"{kpis.get('high_risk_sessions', 0):,}", "Medium Risk Sessions", f"{kpis.get('medium_risk_sessions', 0):,}"],
        ["Low Risk Sessions", f"{kpis.get('low_risk_sessions', 0):,}", "Monitoring Coverage %", f"{kpis.get('monitoring_coverage_pct', 0.0):.2f}%"],
    ]
    kpi_table = Table(kpi_rows, colWidths=[1.8 * inch, 1.4 * inch, 1.8 * inch, 1.4 * inch])
    kpi_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#131842")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.extend([kpi_table, Spacer(1, 10)])

    story.append(Paragraph("2. Visual Analytics Overview", h2_style))
    fig, axes = plt.subplots(2, 2, figsize=(8.2, 5.2), dpi=150)
    fig.patch.set_facecolor("#ffffff")

    ax = axes[0, 0]
    sc_series = pd.to_numeric(master_df.get("integrity_score", pd.Series(dtype=float)), errors="coerce").dropna() if master_df is not None and not master_df.empty else pd.Series(dtype=float)
    if not sc_series.empty:
        ax.hist(sc_series, bins=min(15, max(5, sc_series.nunique())), color="#0284c7", edgecolor="#ffffff")
        ax.axvline(float(sc_series.mean()), color="#10b981", linestyle="--", linewidth=1.3, label=f"Mean {sc_series.mean():.1f}")
        ax.legend(fontsize=7)
    ax.set_title("Integrity Score Distribution", fontsize=9, fontweight="bold")
    ax.set_xlabel("Score", fontsize=8)
    ax.set_ylabel("Sessions", fontsize=8)

    ax = axes[0, 1]
    r_dist = risk_res.get("risk_distribution", pd.DataFrame())
    if not r_dist.empty:
        palette = {"High": "#ef4444", "Medium": "#f59e0b", "Low": "#10b981"}
        bar_cols = [palette.get(x, "#64748b") for x in r_dist["risk_level"]]
        ax.bar(r_dist["risk_level"], r_dist["count"], color=bar_cols)
    ax.set_title("Risk Tier Allocation", fontsize=9, fontweight="bold")
    ax.set_ylabel("Sessions", fontsize=8)

    ax = axes[1, 0]
    coh_df = cohort_res.get("cohort_summary_df", pd.DataFrame())
    if not coh_df.empty:
        ax.barh(coh_df["department"].astype(str), coh_df["mean_score"], color="#6366f1")
        ax.invert_yaxis()
    ax.set_title("Mean Integrity Score by Department", fontsize=9, fontweight="bold")
    ax.set_xlabel("Mean Score", fontsize=8)

    ax = axes[1, 1]
    if cluster_res and cluster_res.get("feasible") and not cluster_res.get("clustered_df", pd.DataFrame()).empty:
        cdf = cluster_res["clustered_df"]
        for cid, grp in cdf.groupby("cluster_id"):
            ax.scatter(grp["pca_1"], grp["pca_2"], s=18, alpha=0.8, label=f"C{cid}")
        ax.legend(fontsize=7, loc="best")
        ax.set_title("K-Means Behavioral Clusters (PCA 2D)", fontsize=9, fontweight="bold")
        ax.set_xlabel("PC1", fontsize=8)
        ax.set_ylabel("PC2", fontsize=8)
    else:
        if master_df is not None and not master_df.empty and "monitoring_coverage_pct" in master_df.columns:
            ax.hist(master_df["monitoring_coverage_pct"], bins=10, color="#10b981", edgecolor="#ffffff")
        ax.set_title("Session Monitoring Coverage %", fontsize=9, fontweight="bold")
        ax.set_xlabel("Coverage %", fontsize=8)

    plt.tight_layout(pad=1.2)
    chart_buf = io.BytesIO()
    fig.savefig(chart_buf, format="png", bbox_inches="tight")
    plt.close(fig)
    chart_buf.seek(0)
    story.extend([RLImage(chart_buf, width=6.9 * inch, height=4.3 * inch), Spacer(1, 10)])

    if cluster_res and cluster_res.get("feasible") and not cluster_res.get("cluster_descriptions_df", pd.DataFrame()).empty:
        story.append(Paragraph("3. K-Means Behavioral Cluster Summary", h2_style))
        cd_df = cluster_res["cluster_descriptions_df"]
        c_rows = [["ID", "Behavioral Pattern", "Sessions", "Share %", "Key Characteristics"]]
        for _, r in cd_df.iterrows():
            c_rows.append([
                str(r["Cluster ID"]),
                Paragraph(str(r["Behavioral Pattern"]), body_style),
                str(r["Session Count"]),
                f"{r['Cohort Share (%)']}%",
                Paragraph(str(r["Pattern Characteristics"]), body_style),
            ])
        c_tbl = Table(c_rows, colWidths=[0.4 * inch, 1.55 * inch, 0.65 * inch, 0.65 * inch, 3.65 * inch])
        c_tbl.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#131842")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ]))
        story.extend([c_tbl, Spacer(1, 10)])

    ins_df = insights_res.get("insights_df", pd.DataFrame())
    if not ins_df.empty:
        story.append(Paragraph("4. Smart Analytics Interpretations", h2_style))
        for _, r in ins_df.iterrows():
            story.append(Paragraph(
                f"<b>{r['Category']}:</b> <i>Fact:</i> {r['Observed Fact']} "
                f"<i>Statistical:</i> {r['Statistical Interpretation']} "
                f"<i>Review Note:</i> {r['Recommendation for Human Review']}",
                body_style,
            ))
            story.append(Spacer(1, 4))

    cov_lims = coverage_res.get("limitations", [])
    if cov_lims:
        story.append(Paragraph("5. Monitoring Coverage & Limitations", h2_style))
        for lim in cov_lims:
            story.append(Paragraph(f"• {lim}", body_style))

    doc.build(story)
    buf.seek(0)
    return buf.getvalue()


def build_candidate_analytics_summary(
    cand_validated_df: Optional[pd.DataFrame],
    master_df: Optional[pd.DataFrame],
) -> Dict[str, Any]:
    """
    Build candidate-level telemetry analytics and Active vs. No-Session participation breakdown.
    Strictly preserves zero risk assignment for candidates without examination sessions.
    """
    cand_df = cand_validated_df.copy() if cand_validated_df is not None else pd.DataFrame()
    mast_df = master_df.copy() if master_df is not None else pd.DataFrame()

    if cand_df.empty and mast_df.empty:
        return {
            "active_summary_df": pd.DataFrame(),
            "no_session_df": pd.DataFrame(),
            "participation_summary_df": pd.DataFrame(),
            "summary": {"total_candidates": 0, "active_candidates": 0, "no_session_candidates": 0},
        }

    # Ensure no-session candidates are isolated and never assigned risk labels
    if not cand_df.empty and "candidate_status" in cand_df.columns:
        no_session_df = cand_df[cand_df["candidate_status"] == "No Session"].copy()
        if not no_session_df.empty:
            no_session_df["highest_observed_session_risk"] = pd.NA
            no_session_df["risk_assignment_note"] = "No risk label assigned (No Session)"
        active_base = cand_df[cand_df["candidate_status"] == "Active"].copy()
    else:
        no_session_df = pd.DataFrame()
        active_base = pd.DataFrame()

    # Aggregate session-level telemetry per candidate from filtered master_df
    cand_agg = pd.DataFrame()
    if not mast_df.empty and "candidate_id" in mast_df.columns:
        work = mast_df.copy()
        work["candidate_id_str"] = work["candidate_id"].astype(str)
        work["integrity_score_num"] = pd.to_numeric(work.get("integrity_score", np.nan), errors="coerce")
        work["weighted_risk_num"] = pd.to_numeric(work.get("weighted_risk_score", np.nan), errors="coerce")
        work["cov_num"] = pd.to_numeric(work.get("monitoring_coverage_pct", np.nan), errors="coerce")

        agg_spec = {
            "sessions_observed": ("session_id", "nunique"),
            "mean_integrity_score": ("integrity_score_num", "mean"),
            "min_integrity_score": ("integrity_score_num", "min"),
            "max_weighted_risk_score": ("weighted_risk_num", "max"),
            "total_events": ("total_events", "sum"),
            "tab_switch_events": ("tab_switch_count", "sum"),
            "focus_lost_events": ("focus_lost_count", "sum"),
            "face_absence_events": ("face_absence_count", "sum"),
            "unusual_events": ("unusual_event_count", "sum"),
            "mean_coverage_pct": ("cov_num", "mean"),
            "high_risk_sessions": ("risk_level", lambda s: int((s.astype(str) == "High").sum())),
            "medium_risk_sessions": ("risk_level", lambda s: int((s.astype(str) == "Medium").sum())),
            "low_risk_sessions": ("risk_level", lambda s: int((s.astype(str) == "Low").sum())),
        }
        cand_agg = work.groupby("candidate_id_str", as_index=False).agg(**agg_spec)
        cand_agg = cand_agg.rename(columns={"candidate_id_str": "candidate_id"})
        for col in ["mean_integrity_score", "min_integrity_score", "max_weighted_risk_score", "mean_coverage_pct"]:
            cand_agg[col] = cand_agg[col].round(2)

        def _highest_risk(row: pd.Series) -> str:
            if row["high_risk_sessions"] > 0:
                return "High"
            if row["medium_risk_sessions"] > 0:
                return "Medium"
            if row["low_risk_sessions"] > 0:
                return "Low"
            return "Unknown"

        cand_agg["highest_observed_session_risk"] = cand_agg.apply(_highest_risk, axis=1)

    if not active_base.empty:
        active_base["candidate_id_str"] = active_base["candidate_id"].astype(str)
        dept_col = "department" if "department" in active_base.columns else ("candidate_group" if "candidate_group" in active_base.columns else None)
        base_cols = [c for c in ["candidate_id_str", "candidate_id", "name", dept_col, "candidate_status"] if c and c in active_base.columns]
        active_clean = active_base[base_cols].drop_duplicates(subset=["candidate_id_str"]).copy()
        if dept_col and dept_col != "department":
            active_clean = active_clean.rename(columns={dept_col: "department"})
        elif not dept_col:
            active_clean["department"] = "Unassigned"
        if not cand_agg.empty:
            cand_agg["candidate_id_str"] = cand_agg["candidate_id"].astype(str)
            active_summary = active_clean.merge(cand_agg.drop(columns=["candidate_id"]), on="candidate_id_str", how="inner")
            active_summary = active_summary.drop(columns=["candidate_id_str"])
        else:
            active_summary = pd.DataFrame()
    elif not cand_agg.empty:
        dept_map = (
            mast_df.assign(candidate_id_str=mast_df["candidate_id"].astype(str))
            .groupby("candidate_id_str")["department"]
            .first()
            .to_dict()
            if "department" in mast_df.columns
            else {}
        )
        cand_agg["department"] = cand_agg["candidate_id"].astype(str).map(dept_map).fillna("Unassigned")
        active_summary = cand_agg.copy()
    else:
        active_summary = pd.DataFrame()

    if not active_summary.empty and "max_weighted_risk_score" in active_summary.columns:
        active_summary = active_summary.sort_values(
            ["high_risk_sessions", "max_weighted_risk_score", "total_events"],
            ascending=[False, False, False],
        ).reset_index(drop=True)

    # Department-level candidate participation breakdown (Active vs No Session)
    part_df = pd.DataFrame()
    if not cand_df.empty and "candidate_status" in cand_df.columns:
        p_work = cand_df.copy()
        grp_col = "department" if "department" in p_work.columns else ("candidate_group" if "candidate_group" in p_work.columns else None)
        p_work["department"] = p_work[grp_col].fillna("Unassigned").astype(str) if grp_col else "Unassigned"
        part_df = (
            p_work.groupby("department", as_index=False)
            .agg(
                total_candidates=("candidate_id", "nunique"),
                active_candidates=("candidate_status", lambda s: int((s == "Active").sum())),
                no_session_candidates=("candidate_status", lambda s: int((s == "No Session").sum())),
            )
        )
        part_df["active_participation_pct"] = (
            (part_df["active_candidates"] / part_df["total_candidates"].replace(0, np.nan)) * 100.0
        ).fillna(0.0).round(2)
        part_df = part_df.sort_values("total_candidates", ascending=False).reset_index(drop=True)

    n_active = int(len(active_summary)) if not active_summary.empty else int(len(active_base))
    n_nosess = int(len(no_session_df))
    return {
        "active_summary_df": active_summary,
        "no_session_df": no_session_df,
        "participation_summary_df": part_df,
        "summary": {
            "total_candidates": n_active + n_nosess,
            "active_candidates": n_active,
            "no_session_candidates": n_nosess,
        },
    }


def build_observations_vs_assumptions(
    master_df: Optional[pd.DataFrame],
    events_df: Optional[pd.DataFrame],
    cluster_res: Optional[Dict[str, Any]] = None,
    risk_res: Optional[Dict[str, Any]] = None,
    cand_validated_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """
    Build a structured table explicitly separating Verified Telemetry Observations
    from Statistical / Modeling Assumptions, Misinterpretation Risks, and Verification Actions.
    """
    m = master_df if master_df is not None else pd.DataFrame()
    e = events_df if events_df is not None else pd.DataFrame()
    rows: List[Dict[str, str]] = []

    n_sess = int(len(m)) if not m.empty else 0
    scores_num = pd.to_numeric(m.get("integrity_score", pd.Series(dtype=float)), errors="coerce").dropna() if not m.empty else pd.Series(dtype=float)
    mean_sc = float(scores_num.mean()) if not scores_num.empty else 0.0
    med_sc = float(scores_num.median()) if not scores_num.empty else 0.0
    std_sc = float(scores_num.std(ddof=1)) if len(scores_num) > 1 else 0.0
    risk_vc = m["risk_level"].astype(str).value_counts().to_dict() if not m.empty and "risk_level" in m.columns else {}

    rows.append({
        "Analytical Area": "1. Integrity Score & Risk Cutoffs",
        "Observed Telemetry Fact": (
            f"Across {n_sess} active sessions: mean={mean_sc:.2f}, median={med_sc:.2f}, SD={std_sc:.2f}; "
            f"risk tiers High={risk_vc.get('High', 0)}, Medium={risk_vc.get('Medium', 0)}, Low={risk_vc.get('Low', 0)}."
        ),
        "Statistical / Modeling Assumption": (
            "Assumes static rule-based thresholds (<65 High, 65–79.99 Medium, >=80 Low) apply uniformly across exams "
            "and departments without labeled historical cheating ground-truth outcomes."
        ),
        "Risk of Misinterpretation": (
            "Borderline scores (e.g., 64 vs. 66) or legacy exceptions such as Session S010 can flip risk tiers without reflecting actual misconduct."
        ),
        "Recommended Verification Action": (
            "Audit boundary sessions manually; avoid punitive action strictly on tier labels without Team 1–3 evidence review."
        ),
    })

    # Risk Factor Contributions
    fc_df = risk_res.get("factor_contribution", pd.DataFrame()) if isinstance(risk_res, dict) else pd.DataFrame()
    if not fc_df.empty:
        top_f = fc_df.iloc[0]
        zero_factors = fc_df.loc[fc_df["Total Raw Incidents"] == 0, "Risk Factor"].tolist()
        zero_note = f" Zero-count factors in active cohort: {', '.join(zero_factors)}." if zero_factors else ""
        fc_obs = (
            f"Top weighted driver is '{top_f['Risk Factor']}' ({top_f['Relative Share (%)']:.1f}% share, "
            f"{int(top_f['Total Raw Incidents'])} raw incidents).{zero_note}"
        )
    else:
        fc_obs = "No risk factor contribution rows computed for active filter selection."

    rows.append({
        "Analytical Area": "2. Weighted Behavioral Risk Indicators",
        "Observed Telemetry Fact": fc_obs,
        "Statistical / Modeling Assumption": (
            "Assumes default weights (0.25 Tab, 0.20 Focus, 0.20 Face Absence, 0.20 Unusual Events, 0.15 Data Quality) "
            "combine additively after max-cap normalization to rank session review priority."
        ),
        "Risk of Misinterpretation": (
            "When an indicator has 0 incidents (e.g., no tab_switch events logged), its 0.25 weight lowers ceiling weighted risk scores (max <65) compared to rule-based integrity labels."
        ),
        "Recommended Verification Action": (
            "Inspect per-indicator raw counts alongside weighted scores and use Weight Sensitivity sweeps before comparing across datasets."
        ),
    })

    # K-Means & PCA
    if isinstance(cluster_res, dict) and cluster_res.get("feasible"):
        k_used = int(cluster_res.get("k_used", 0))
        sil = cluster_res.get("silhouette_score")
        pca_v = cluster_res.get("explained_variance_ratio", [0.0, 0.0])
        km_obs = (
            f"K={k_used} across {len(cluster_res.get('clustered_df', []))} sessions achieved Silhouette={sil:.4f} "
            f"and 2D PCA variance={sum(pca_v):.1f}% (PC1={pca_v[0]:.1f}%, PC2={pca_v[1]:.1f}%)."
        )
    else:
        km_obs = "K-Means / 2D PCA clustering was not feasible for the current subset (insufficient sessions or zero variance)."

    rows.append({
        "Analytical Area": "3. K-Means Clustering & 2D PCA",
        "Observed Telemetry Fact": km_obs,
        "Statistical / Modeling Assumption": (
            "Assumes median imputation + StandardScaler z-scoring makes multi-scale features comparable under Euclidean distance "
            "and that ~44%–59% 2D PCA projection preserves key cluster structure."
        ),
        "Risk of Misinterpretation": (
            "Low-to-moderate Silhouette scores (~0.18–0.25) show overlapping continuous activity rather than distinct 'honest vs. suspicious' species; clusters are NOT classifiers."
        ),
        "Recommended Verification Action": (
            "Interpret cluster profiles strictly as descriptive workload/telemetry bands and inspect full feature averages, not PCA coordinates alone."
        ),
    })

    # Candidate LEFT JOIN vs No Session
    if cand_validated_df is not None and not cand_validated_df.empty and "candidate_status" in cand_validated_df.columns:
        n_tot_c = int(cand_validated_df["candidate_id"].nunique())
        n_act_c = int((cand_validated_df["candidate_status"] == "Active").sum())
        n_ns_c = int((cand_validated_df["candidate_status"] == "No Session").sum())
        c_obs = f"LEFT JOIN retains {n_tot_c} registered candidates: {n_act_c} Active and {n_ns_c} 'No Session' (0 risk labels assigned)."
    else:
        n_act_c = int(m["candidate_id"].nunique()) if not m.empty and "candidate_id" in m.columns else 0
        c_obs = f"{n_act_c} unique candidates observed in active session slice."

    rows.append({
        "Analytical Area": "4. Candidate Participation (LEFT JOIN)",
        "Observed Telemetry Fact": c_obs,
        "Statistical / Modeling Assumption": (
            "Assumes candidates with zero matched rows in sessions.csv never initiated a monitored session and must receive NULL/unassigned risk."
        ),
        "Risk of Misinterpretation": (
            "Counting 'No Session' as zero-risk 'compliant' or assigning imputed risk would distort cohort failure and absentee rates."
        ),
        "Recommended Verification Action": (
            "Cross-check No Session candidate IDs with Team 1 exam registration/scheduling logs before concluding non-attendance."
        ),
    })

    # Technical Gaps & Timestamps
    cov_num = pd.to_numeric(m.get("monitoring_coverage_pct", pd.Series(dtype=float)), errors="coerce").dropna() if not m.empty else pd.Series(dtype=float)
    mean_cov = float(cov_num.mean()) if not cov_num.empty else 100.0
    cam_sess = int(m["has_camera_gap"].sum()) if not m.empty and "has_camera_gap" in m.columns else 0
    net_sess = int(m["has_network_gap"].sum()) if not m.empty and "has_network_gap" in m.columns else 0
    rows.append({
        "Analytical Area": "5. Technical Gaps & Telemetry Completeness",
        "Observed Telemetry Fact": (
            f"Mean monitoring coverage={mean_cov:.2f}% across {n_sess} sessions; camera gaps observed in {cam_sess} session(s) and network reconnects in {net_sess} session(s)."
        ),
        "Statistical / Modeling Assumption": (
            "Assumes 'camera_unavailable' and 'reconnection' reflect peripheral/connectivity disruptions rather than deliberate tampering, "
            "and missing integrity/end_time cells require non-punitive isolation."
        ),
        "Risk of Misinterpretation": (
            "Conflating technical webcam dropouts with behavioral 'face_absent' events would unfairly penalize students with unstable bandwidth/hardware."
        ),
        "Recommended Verification Action": (
            "Review Team 2 webcam permission logs and Team 3 event ingestion latencies whenever monitoring coverage falls below 95%."
        ),
    })

    # Event Volume vs Duration Correlation
    n_ev = int(len(e)) if not e.empty else 0
    corr_obs = f"{n_ev:,} events across {n_sess} sessions."
    if n_sess >= 3 and "duration_minutes" in m.columns and "total_events" in m.columns:
        valid_cd = m[["duration_minutes", "total_events"]].apply(pd.to_numeric, errors="coerce").dropna()
        if len(valid_cd) >= 3 and valid_cd["duration_minutes"].std() > 0 and valid_cd["total_events"].std() > 0:
            r_val, p_val = scipy_stats.pearsonr(valid_cd["duration_minutes"], valid_cd["total_events"])
            corr_obs = f"{n_ev:,} events across {n_sess} sessions; Pearson r(duration, total_events)={r_val:.3f} (p={p_val:.4f})."

    rows.append({
        "Analytical Area": "6. Event Frequency & Temporal Correlation",
        "Observed Telemetry Fact": corr_obs,
        "Statistical / Modeling Assumption": (
            "Assumes event counts scale consistently across session durations and observed timestamp granularity represents true chronological cadence."
        ),
        "Risk of Misinterpretation": (
            "Correlation (or lack of correlation) with exam duration does not imply causal intent; repeated heartbeats inflate raw counts if unseparated."
        ),
        "Recommended Verification Action": (
            "Inspect raw vs. unique payload counts and per-session event timelines rather than total raw event counts alone."
        ),
    })

    return pd.DataFrame(rows)
