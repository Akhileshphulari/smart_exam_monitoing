"""
Sprint 7 – Team 4: Shared Streamlit Dashboard UI Module
Smart Exam Monitoring & Integrity Analytics Platform

Provides the responsive Dark Navy + Cyan (#0a0e27 / #131842 / #00d2ff)
Sprint 7 interface used cleanly by both `pages/10_Sprint7_Advanced_Dashboard.py`
and `app.py` (Module 12) without duplicating UI code.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.event_analysis import analyze_event_distributions, analyze_hourly_patterns
from src.sprint7_analytics import (
    ETHICAL_REVIEW_NOTICE,
    analyze_monitoring_coverage,
    apply_dashboard_filters,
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

SPRINT7_RISK_COLORS = {
    "High": "#ef4444",
    "Medium": "#f59e0b",
    "Low": "#10b981",
    "Unknown": "#64748b",
}

SPRINT7_CHART_PALETTE = [
    "#00d2ff",
    "#10b981",
    "#f59e0b",
    "#6366f1",
    "#ef4444",
    "#8b5cf6",
    "#38bdf8",
]


def inject_sprint7_theme_css() -> None:
    """Inject cohesive Stitch Obsidian-Navy + Cyan Sprint 7 theme CSS."""
    from src.stitch_ui import inject_stitch_theme_css

    inject_stitch_theme_css()
    st.markdown(
        """
        <style>
            .s7-hero {
                background: linear-gradient(135deg, #0b1628 0%, #0f1f38 100%);
                border: 1px solid #1a2d48;
                border-left: 4px solid #00d2ff;
                border-radius: 12px;
                padding: 18px 22px;
                margin-bottom: 18px;
                display: flex;
                justify-content: space-between;
                align-items: center;
                flex-wrap: wrap;
                gap: 12px;
                box-shadow: 0 6px 22px rgba(0, 0, 0, 0.35);
            }
            .s7-kpi {
                background: linear-gradient(145deg, #0b1628 0%, #0f1d33 100%);
                border: 1px solid #1a2b44;
                border-radius: 12px;
                padding: 15px 18px;
                margin-bottom: 10px;
                box-shadow: 0 4px 14px rgba(0, 0, 0, 0.25);
            }
            .s7-kpi-label {
                font-size: 0.72rem;
                font-weight: 600;
                text-transform: uppercase;
                letter-spacing: 0.6px;
                color: #94a3b8;
                margin-bottom: 5px;
            }
            .s7-kpi-val {
                font-family: 'JetBrains Mono', Consolas, monospace;
                font-size: 1.65rem;
                font-weight: 700;
                color: #f8fafc;
                line-height: 1.15;
            }
            .s7-kpi-sub {
                font-size: 0.78rem;
                margin-top: 4px;
                font-weight: 500;
            }
            .s7-notice {
                padding: 12px 16px;
                border-radius: 10px;
                background: rgba(0, 210, 255, 0.08);
                border: 1px solid rgba(0, 210, 255, 0.38);
                border-left: 3px solid #00d2ff;
                color: #cbd5e1;
                font-size: 0.85rem;
                margin-bottom: 16px;
                line-height: 1.45;
            }
            .s7-insight {
                background: #0c1729;
                border: 1px solid #1a2b44;
                border-left: 3px solid #00d2ff;
                border-radius: 10px;
                padding: 14px 16px;
                margin-bottom: 10px;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _style_plotly(fig: go.Figure, height: int = 330) -> go.Figure:
    from src.stitch_ui import style_stitch_plotly

    return style_stitch_plotly(fig, height=height)


def _kpi_card(label: str, value: str, subtext: str, accent_hex: str = "#00d2ff") -> str:
    return (
        f'<div class="s7-kpi">'
        f'<div class="s7-kpi-label">{label}</div>'
        f'<div class="s7-kpi-val">{value}</div>'
        f'<div class="s7-kpi-sub" style="color:{accent_hex};">{subtext}</div>'
        f"</div>"
    )


@st.cache_data(ttl=300, show_spinner=False)
def _cached_master_frame(
    cache_tag: Tuple[Any, ...],
    _candidates: pd.DataFrame,
    _sessions: pd.DataFrame,
    _events: pd.DataFrame,
    _scores: pd.DataFrame,
    _risk: pd.DataFrame,
    _gt: pd.DataFrame,
    _ai_reports: pd.DataFrame,
    _raw_events: pd.DataFrame,
    _raw_sessions: pd.DataFrame,
) -> pd.DataFrame:
    return build_master_session_frame(
        candidates=_candidates,
        sessions=_sessions,
        events=_events,
        scores=_scores,
        risk=_risk,
        face_ground_truth=_gt,
        ai_reports=_ai_reports,
        raw_events=_raw_events,
        raw_sessions=_raw_sessions,
    )


@st.cache_data(ttl=300, show_spinner=False)
def _cached_kmeans(
    filter_tag: Tuple[Any, ...],
    n_clusters: int,
    features_tuple: Tuple[str, ...],
    random_state: int,
    _filtered_master: pd.DataFrame,
) -> Dict[str, Any]:
    return run_kmeans_clustering(
        _filtered_master,
        n_clusters=n_clusters,
        features=list(features_tuple),
        random_state=random_state,
    )


@st.cache_data(ttl=300, show_spinner=False)
def _cached_isolation_forest(
    filter_tag: Tuple[Any, ...],
    contamination: float,
    _filtered_master: pd.DataFrame,
) -> Dict[str, Any]:
    return run_isolation_forest_anomaly_detection(
        _filtered_master,
        contamination=contamination,
        random_state=42,
    )


def render_sprint7_dashboard(
    raw_dict: Dict[str, pd.DataFrame],
    pipeline_dict: Dict[str, Any],
    audit_dict: Optional[Dict[str, Any]] = None,
    key_prefix: str = "s7",
    pre_filter_cand_search: str = "",
    pre_filter_risk: str = "All Risks",
) -> None:
    """Render the full Sprint 7 Data Science Dashboard inside Streamlit."""
    candidates = pipeline_dict.get("candidates", pd.DataFrame())
    sessions = pipeline_dict.get("sessions", pd.DataFrame())
    events = pipeline_dict.get("events", pd.DataFrame())
    scores = pipeline_dict.get("scores", pd.DataFrame())
    risk = pipeline_dict.get("risk", pd.DataFrame())
    gt = pipeline_dict.get("face_ground_truth", pd.DataFrame())
    ai_reports = pipeline_dict.get("ai_reports", pd.DataFrame())
    raw_events = raw_dict.get("events", pd.DataFrame()) if raw_dict else pd.DataFrame()
    raw_sessions = raw_dict.get("sessions", pd.DataFrame()) if raw_dict else pd.DataFrame()

    source_provenance = (audit_dict or {}).get("source_provenance", "Loaded Dataset")
    base_tag = (
        source_provenance,
        len(candidates),
        len(sessions),
        len(events),
        len(scores),
        len(risk),
        len(gt),
    )

    master_all = _cached_master_frame(
        base_tag,
        candidates,
        sessions,
        events,
        scores,
        risk,
        gt,
        ai_reports,
        raw_events,
        raw_sessions,
    )

    st.markdown(
        f"""
        <div class="s7-hero">
            <div>
                <h2 style="margin:0; font-size:1.45rem; color:#ffffff;">Sprint 7: Advanced Data Science &amp; ML Dashboard</h2>
                <p style="margin:4px 0 0 0; font-size:0.86rem; color:#94a3b8;">
                    Executive Telemetry • Interactive Multi-Charts • Risk Intelligence • K-Means PCA Clustering • Anomaly Detection • Insights &amp; PDF Export
                </p>
            </div>
            <div style="display:inline-flex; align-items:center; gap:8px; padding:6px 14px; background:rgba(0,210,255,0.12); border:1px solid #00d2ff; color:#00d2ff; border-radius:9999px; font-size:0.78rem; font-weight:600;">
                Source: {source_provenance}
            </div>
        </div>
        <div class="s7-notice">{ETHICAL_REVIEW_NOTICE}</div>
        """,
        unsafe_allow_html=True,
    )

    if master_all.empty:
        st.warning("No session records found in the active dataset. Load or upload valid examination CSVs to launch Sprint 7 analytics.")
        return

    with st.expander("🎛️ Interactive Multi-Dimensional Filters (updates all KPIs, charts, risk & ML views)", expanded=False):
        fc1, fc2, fc3 = st.columns(3)
        with fc1:
            valid_dates = pd.to_datetime(master_all["session_date"], errors="coerce").dropna().dt.date
            date_range_val: Optional[Tuple[Any, Any]] = None
            if not valid_dates.empty:
                min_d, max_d = valid_dates.min(), valid_dates.max()
                picked = st.date_input(
                    "Exam Date Range",
                    value=(min_d, max_d),
                    min_value=min_d,
                    max_value=max_d,
                    key=f"{key_prefix}_date_range",
                )
                if isinstance(picked, tuple) and len(picked) == 2:
                    date_range_val = picked
            all_depts = sorted(master_all["department"].dropna().astype(str).unique().tolist())
            sel_depts = st.multiselect("Department / Cohort", options=all_depts, default=[], key=f"{key_prefix}_depts")

        with fc2:
            all_risks = [r for r in ["High", "Medium", "Low"] if r in set(master_all["risk_level"].astype(str))]
            default_risks = [pre_filter_risk] if pre_filter_risk in all_risks else []
            sel_risks = st.multiselect("Risk Category", options=all_risks, default=default_risks, key=f"{key_prefix}_risks")

            all_ev_types = sorted(events["event_type"].dropna().astype(str).unique().tolist()) if not events.empty and "event_type" in events.columns else []
            sel_ev_types = st.multiselect("Event Category", options=all_ev_types, default=[], key=f"{key_prefix}_ev_types")

        with fc3:
            all_cands = sorted(master_all["candidate_id"].dropna().astype(str).unique().tolist())
            default_cands = (
                [c for c in all_cands if pre_filter_cand_search.strip().lower() in c.lower()]
                if pre_filter_cand_search.strip()
                else []
            )
            sel_cands = st.multiselect("Candidate ID", options=all_cands, default=default_cands, key=f"{key_prefix}_cands")

            all_sids = sorted(master_all["session_id"].dropna().astype(str).unique().tolist())
            sel_sids = st.multiselect("Session ID", options=all_sids, default=[], key=f"{key_prefix}_sids")

    filtered_master, filtered_events = apply_dashboard_filters(
        master_all,
        events,
        date_range=date_range_val,
        session_ids=sel_sids or None,
        candidate_ids=sel_cands or None,
        departments=sel_depts or None,
        risk_categories=sel_risks or None,
        event_categories=sel_ev_types or None,
    )

    if filtered_master.empty:
        st.warning("No sessions match the selected filters. Adjust or clear filters above to view analytics.")
        return

    filter_tag = (
        base_tag,
        str(date_range_val),
        tuple(sel_depts),
        tuple(sel_risks),
        tuple(sel_ev_types),
        tuple(sel_cands),
        tuple(sel_sids),
        len(filtered_master),
        len(filtered_events),
    )

    kpis = compute_executive_kpis(filtered_master, filtered_events)
    reg_total = int(candidates["candidate_id"].nunique()) if not candidates.empty and "candidate_id" in candidates.columns else kpis["total_candidates"]
    r1 = st.columns(4)
    with r1[0]:
        st.markdown(_kpi_card("Active Candidates", f"{kpis['total_candidates']:,}", f"Registered cohort: {reg_total:,} (No-Session = 0 risk)", "#00d2ff"), unsafe_allow_html=True)
    with r1[1]:
        st.markdown(_kpi_card("Total Exam Sessions", f"{kpis['total_sessions']:,}", "Evaluated sessions", "#6366f1"), unsafe_allow_html=True)
    with r1[2]:
        st.markdown(_kpi_card("Total Monitoring Events", f"{kpis['total_events']:,}", "Telemetry records", "#f59e0b"), unsafe_allow_html=True)
    with r1[3]:
        st.markdown(_kpi_card("Average Integrity Score", f"{kpis['avg_integrity_score']:.2f}", "0–100 observed scale", "#10b981"), unsafe_allow_html=True)

    r2 = st.columns(4)
    with r2[0]:
        st.markdown(_kpi_card("High Risk Sessions", f"{kpis['high_risk_sessions']:,}", "Priority proctor review", "#ef4444"), unsafe_allow_html=True)
    with r2[1]:
        st.markdown(_kpi_card("Medium Risk Sessions", f"{kpis['medium_risk_sessions']:,}", "Secondary review tier", "#f59e0b"), unsafe_allow_html=True)
    with r2[2]:
        st.markdown(_kpi_card("Low Risk Sessions", f"{kpis['low_risk_sessions']:,}", "Nominal baseline", "#10b981"), unsafe_allow_html=True)
    with r2[3]:
        st.markdown(_kpi_card("Monitoring Coverage", f"{kpis['monitoring_coverage_pct']:.2f}%", "Technical stream health", "#00d2ff"), unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    risk_res = build_risk_intelligence(filtered_master)
    cohort_res = compute_cohort_analytics(filtered_master, filtered_events)
    coverage_res = analyze_monitoring_coverage(filtered_master, filtered_events, gt, raw_events)

    tabs = st.tabs([
        "📊 Executive & Charts",
        "🛡️ Risk Intelligence",
        "🤖 ML Clustering (K-Means)",
        "💡 Smart Insights",
        "⚖️ Compare & Timeline",
        "🎯 Anomalies & Cohorts",
        "📡 Coverage, Quality & Export",
    ])

    with tabs[0]:
        c_left, c_right = st.columns(2)
        with c_left:
            st.markdown("##### Risk Distribution (Donut Chart)")
            r_dist = risk_res["risk_distribution"]
            if not r_dist.empty and r_dist["count"].sum() > 0:
                fig_pie = px.pie(
                    r_dist,
                    values="count",
                    names="risk_level",
                    color="risk_level",
                    color_discrete_map=SPRINT7_RISK_COLORS,
                    hole=0.55,
                )
                fig_pie.update_traces(textinfo="percent+label")
                st.plotly_chart(_style_plotly(fig_pie, 310), width="stretch")

        with c_right:
            st.markdown("##### Integrity Score Histogram & Dispersion")
            sc_clean = filtered_master.dropna(subset=["integrity_score"])
            if not sc_clean.empty:
                fig_hist = px.histogram(
                    sc_clean,
                    x="integrity_score",
                    color="risk_level",
                    nbins=18,
                    color_discrete_map=SPRINT7_RISK_COLORS,
                    labels={"integrity_score": "Integrity Score"},
                )
                fig_hist.add_vline(x=kpis["avg_integrity_score"], line_dash="dash", line_color="#00d2ff", annotation_text=f"Mean {kpis['avg_integrity_score']:.1f}")
                st.plotly_chart(_style_plotly(fig_hist, 310), width="stretch")

        c2_l, c2_r = st.columns(2)
        with c2_l:
            st.markdown("##### Event Category Distribution (Bar Chart)")
            ev_dist = analyze_event_distributions(filtered_events)
            freq_tbl = ev_dist.get("frequency_table", pd.DataFrame())
            if not freq_tbl.empty:
                fig_ev = px.bar(
                    freq_tbl,
                    x="event_type",
                    y="count",
                    color="event_type",
                    text="percentage",
                    color_discrete_sequence=SPRINT7_CHART_PALETTE,
                    labels={"event_type": "Event Category", "count": "Count"},
                )
                fig_ev.update_traces(texttemplate="%{text}%", textposition="outside")
                fig_ev.update_layout(showlegend=False)
                st.plotly_chart(_style_plotly(fig_ev, 320), width="stretch")
            else:
                st.info("No events available for the current filter selection.")

        with c2_r:
            st.markdown("##### Department-Wise Score Distribution (Box Plot)")
            if not sc_clean.empty:
                fig_box = px.box(
                    sc_clean,
                    x="department",
                    y="integrity_score",
                    color="department",
                    points="outliers",
                    color_discrete_sequence=SPRINT7_CHART_PALETTE,
                    labels={"department": "Department", "integrity_score": "Integrity Score"},
                )
                fig_box.update_layout(showlegend=False)
                st.plotly_chart(_style_plotly(fig_box, 320), width="stretch")

        c3_l, c3_r = st.columns(2)
        with c3_l:
            st.markdown("##### Session Activity Overview (Scatter Plot)")
            fig_scat = px.scatter(
                filtered_master,
                x="duration_minutes",
                y="total_events",
                color="risk_level",
                size=np.maximum(filtered_master["unusual_event_count"], 1),
                hover_data=["session_id", "candidate_id", "department", "integrity_score"],
                color_discrete_map=SPRINT7_RISK_COLORS,
                labels={"duration_minutes": "Session Duration (min)", "total_events": "Total Events"},
            )
            st.plotly_chart(_style_plotly(fig_scat, 320), width="stretch")

        with c3_r:
            st.markdown("##### Time-Series Hourly Event Activity (Line Chart)")
            hourly = analyze_hourly_patterns(filtered_events)
            if not hourly.empty:
                fig_ts = px.line(
                    hourly,
                    x="hour_formatted",
                    y="event_count",
                    markers=True,
                    line_shape="spline",
                    labels={"hour_formatted": "Hour of Day", "event_count": "Events"},
                )
                fig_ts.update_traces(line=dict(color="#00d2ff", width=3), marker=dict(size=7, color="#10b981"))
                st.plotly_chart(_style_plotly(fig_ts, 320), width="stretch")
            else:
                st.info("No timestamped events available for time-series chart.")

        st.markdown("##### Event Intensity Heatmap (Department × Event Category)")
        dept_ev = cohort_res.get("dept_event_df", pd.DataFrame())
        if not dept_ev.empty:
            piv = dept_ev.pivot(index="department", columns="event_type", values="event_count").fillna(0)
            fig_hm = px.imshow(
                piv,
                text_auto=True,
                aspect="auto",
                color_continuous_scale="Tealgrn",
                labels=dict(x="Event Category", y="Department", color="Events"),
            )
            st.plotly_chart(_style_plotly(fig_hm, 300), width="stretch")

        st.markdown("<hr style='border:0; border-top:1px solid #25306b;'>", unsafe_allow_html=True)
        st.markdown("##### 🔎 Session-Level Drill-Down")
        drill_sid = st.selectbox(
            "Select Session ID to inspect telemetry, scores & events:",
            options=filtered_master["session_id"].astype(str).tolist(),
            key=f"{key_prefix}_drill_sid",
        )
        drill_row = filtered_master[filtered_master["session_id"].astype(str) == str(drill_sid)].iloc[0]
        dk1, dk2, dk3, dk4, dk5 = st.columns(5)
        dk1.metric("Candidate / Dept", f"{drill_row['candidate_id']} ({drill_row['department']})")
        dk2.metric("Integrity Score", f"{drill_row['integrity_score']:.1f}" if pd.notna(drill_row["integrity_score"]) else "N/A")
        dk3.metric("Weighted Risk", f"{drill_row['weighted_risk_score']:.1f} ({drill_row['risk_level']})")
        dk4.metric("Total / Unusual Events", f"{int(drill_row['total_events'])} / {int(drill_row['unusual_event_count'])}")
        dk5.metric("Coverage %", f"{drill_row['monitoring_coverage_pct']:.1f}%")

        st.info(f"**Analytical Context:** {drill_row['flag_explanation']}  \n**AI Report Summary (Team 5 Integration):** {drill_row['ai_report_summary']}")
        drill_events = get_session_event_timeline(filtered_events, sessions, [drill_sid])
        if not drill_events.empty:
            st.dataframe(drill_events, width="stretch", hide_index=True, height=250)
        else:
            st.caption("No events recorded for this session under current event filters.")

    with tabs[1]:
        st.markdown("##### Risk Intelligence, Factor Contributions & Prioritized Review Queue")
        rc1, rc2 = st.columns(2)
        with rc1:
            st.markdown("###### Weighted Risk Factor Contributions")
            fc_df = risk_res["factor_contribution"]
            if not fc_df.empty:
                fig_fc = px.bar(
                    fc_df,
                    x="Relative Share (%)",
                    y="Risk Factor",
                    orientation="h",
                    color="Risk Factor",
                    text="Relative Share (%)",
                    color_discrete_sequence=SPRINT7_CHART_PALETTE,
                )
                fig_fc.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
                fig_fc.update_layout(showlegend=False)
                st.plotly_chart(_style_plotly(fig_fc, 310), width="stretch")

        with rc2:
            st.markdown("###### Risk Trend Across Time Windows")
            rt_df = risk_res["risk_trend"]
            if not rt_df.empty:
                fig_rt = px.line(
                    rt_df,
                    x="time_bucket",
                    y=["avg_weighted_risk", "avg_integrity_score"],
                    markers=True,
                    color_discrete_sequence=["#ef4444", "#10b981"],
                    labels={"time_bucket": "Exam Date / Hour", "value": "Average Score", "variable": "Metric"},
                )
                st.plotly_chart(_style_plotly(fig_rt, 310), width="stretch")
            else:
                st.info("Insufficient timestamp variety to plot risk trend.")

        rc3, rc4 = st.columns(2)
        with rc3:
            st.markdown("###### Department-Wise Risk Tier Distribution")
            dr_df = risk_res["department_risk"]
            if not dr_df.empty:
                fig_dr = px.bar(
                    dr_df,
                    x="department",
                    y="sessions",
                    color="risk_level",
                    barmode="stack",
                    color_discrete_map=SPRINT7_RISK_COLORS,
                    labels={"department": "Department", "sessions": "Sessions"},
                )
                st.plotly_chart(_style_plotly(fig_dr, 310), width="stretch")

        with rc4:
            st.markdown("###### Department × Risk Indicator Heatmap (Normalized Intensity)")
            hm_df = risk_res["risk_heatmap_df"]
            if not hm_df.empty:
                fig_rhm = px.imshow(
                    hm_df,
                    text_auto=True,
                    aspect="auto",
                    color_continuous_scale="YlOrRd",
                    labels=dict(x="Risk Factor", y="Department", color="Mean Intensity"),
                )
                st.plotly_chart(_style_plotly(fig_rhm, 310), width="stretch")

        st.markdown("###### Session-Wise Risk Comparison (Integrity Score vs Weighted Risk)")
        fig_rcomp = px.scatter(
            filtered_master,
            x="integrity_score",
            y="weighted_risk_score",
            color="risk_level",
            hover_data=["session_id", "candidate_id", "department", "tab_switch_count", "focus_lost_count", "face_absence_count"],
            color_discrete_map=SPRINT7_RISK_COLORS,
            labels={"integrity_score": "Integrity Score", "weighted_risk_score": "Weighted Risk Score"},
        )
        st.plotly_chart(_style_plotly(fig_rcomp, 300), width="stretch")

        st.markdown("###### High-Risk & Flagged Session Review Queue")
        st.caption("Risk indicators assist human review only; missing webcam streams or technical network drops are never misconduct.")
        rq_df = risk_res["review_queue"]
        preview_rq = rq_df.head(200) if len(rq_df) > 200 else rq_df
        st.dataframe(preview_rq, width="stretch", hide_index=True, height=320)

    with tabs[2]:
        st.markdown("##### K-Means Behavioral Clustering & 2D PCA Visualization")
        st.caption("Behavioral groupings summarize telemetry activity patterns reproducibly (`random_state`) — never misconduct classifications.")

        cl_c1, cl_c2, cl_c3 = st.columns([1, 1, 2])
        with cl_c1:
            k_selected = st.slider("Number of Clusters (K)", min_value=2, max_value=7, value=3, step=1, key=f"{key_prefix}_kmeans_k")
        with cl_c2:
            r_seed = int(st.number_input("Reproducible Random Seed", min_value=0, max_value=9999, value=42, step=1, key=f"{key_prefix}_kmeans_seed"))
        with cl_c3:
            avail_clust_feats = [
                c for c in [
                    "integrity_score", "total_events", "tab_switch_count",
                    "focus_lost_count", "face_absence_count", "duration_minutes", "monitoring_coverage_pct",
                ]
                if c in filtered_master.columns
            ]
            chosen_feats = st.multiselect(
                "Clustering Features",
                options=avail_clust_feats,
                default=avail_clust_feats,
                key=f"{key_prefix}_kmeans_feats",
            )

        cluster_res = _cached_kmeans(
            filter_tag,
            n_clusters=k_selected,
            features_tuple=tuple(chosen_feats),
            random_state=r_seed,
            _filtered_master=filtered_master,
        )

        if not cluster_res.get("feasible"):
            st.warning(cluster_res.get("message", "Clustering could not be executed for current selection."))
        else:
            var_ratio = cluster_res["explained_variance_ratio"]
            sil_val = cluster_res["silhouette_score"]
            mk1, mk2, mk3, mk4 = st.columns(4)
            mk1.metric("Clusters (K)", str(cluster_res["k_used"]))
            mk2.metric("Silhouette Score", f"{sil_val:.4f}" if sil_val is not None else "N/A")
            mk3.metric("PCA Variance Explained", f"{sum(var_ratio):.1f}% (PC1 {var_ratio[0]:.1f}% + PC2 {var_ratio[1]:.1f}%)")
            mk4.metric("Clustered Sessions", f"{len(cluster_res['clustered_df']):,}")

            p_col1, p_col2 = st.columns([1.3, 1])
            with p_col1:
                st.markdown("###### PCA 2D Cluster Scatter Plot")
                cdf = cluster_res["clustered_df"]
                cluster_opts = sorted(cdf["cluster_label"].astype(str).unique().tolist())
                sel_cluster_filter = st.multiselect("Filter Clusters:", options=cluster_opts, default=[], key=f"{key_prefix}_cluster_filter")
                cdf_view = cdf[cdf["cluster_label"].isin(sel_cluster_filter)] if sel_cluster_filter else cdf
                fig_pca = px.scatter(
                    cdf_view,
                    x="pca_1",
                    y="pca_2",
                    color="cluster_label",
                    hover_data=["session_id", "candidate_id", "department", "integrity_score", "total_events", "monitoring_coverage_pct"],
                    color_discrete_sequence=SPRINT7_CHART_PALETTE,
                    labels={"pca_1": f"PC1 ({var_ratio[0]:.1f}%)", "pca_2": f"PC2 ({var_ratio[1]:.1f}%)", "cluster_label": "Behavioral Pattern"},
                )
                st.plotly_chart(_style_plotly(fig_pca, 360), width="stretch")

            with p_col2:
                st.markdown("###### Elbow Method & Silhouette Selection")
                elb_df = cluster_res["elbow_df"]
                if not elb_df.empty:
                    fig_elb = px.line(
                        elb_df,
                        x="k",
                        y="inertia",
                        markers=True,
                        labels={"k": "Number of Clusters (K)", "inertia": "Within-Cluster SSE (Inertia)"},
                    )
                    fig_elb.update_traces(line=dict(color="#00d2ff", width=3), marker=dict(size=8, color="#f59e0b"))
                    st.plotly_chart(_style_plotly(fig_elb, 200), width="stretch")
                    if elb_df["silhouette_score"].notna().any():
                        fig_sil = px.bar(
                            elb_df.dropna(subset=["silhouette_score"]),
                            x="k",
                            y="silhouette_score",
                            color_discrete_sequence=["#10b981"],
                            labels={"k": "K", "silhouette_score": "Silhouette Score"},
                        )
                        st.plotly_chart(_style_plotly(fig_sil, 155), width="stretch")

            st.markdown("###### Cluster Pattern Descriptions & Behavioral Characteristics")
            st.dataframe(cluster_res["cluster_descriptions_df"], width="stretch", hide_index=True)

            st.markdown("###### Cluster-Wise Feature Means")
            st.dataframe(cluster_res["cluster_stats_df"], width="stretch", hide_index=True)

            export_cols = [c for c in ["session_id", "candidate_id", "department", "cluster_id", "cluster_label", "pca_1", "pca_2", *cluster_res["features_used"]] if c in cdf_view.columns]
            st.download_button(
                "📥 Download Filtered Cluster Assignments (CSV)",
                data=export_dataframe_csv_bytes(cdf_view[export_cols]),
                file_name="sprint7_cluster_results.csv",
                mime="text/csv",
                key=f"{key_prefix}_dl_clusters_tab",
            )

    anom_res = _cached_isolation_forest(filter_tag, contamination=0.08, _filtered_master=filtered_master)

    with tabs[3]:
        st.markdown("##### Smart Analytics Interpretation Engine")
        st.caption("All metrics are computed strictly from active filtered records, separating facts, statistics, plausible context, and review guidance.")
        insights_res = generate_smart_insights(
            filtered_master,
            filtered_events,
            cohort_res=cohort_res,
            coverage_res=coverage_res,
            anomaly_res=anom_res,
        )
        ins_df = insights_res["insights_df"]
        for _, r in ins_df.iterrows():
            st.markdown(
                f"""
                <div class="s7-insight">
                    <div style="font-weight:700; color:#00d2ff; margin-bottom:6px;">{r['Category']}</div>
                    <div style="font-size:0.85rem; margin-bottom:4px;"><strong style="color:#ffffff;">Observed Fact:</strong> {r['Observed Fact']}</div>
                    <div style="font-size:0.84rem; margin-bottom:4px;"><strong style="color:#10b981;">Statistical Interpretation:</strong> {r['Statistical Interpretation']}</div>
                    <div style="font-size:0.83rem; margin-bottom:4px; color:#cbd5e1;"><strong>Possible Explanations:</strong> {r['Possible Explanations']}</div>
                    <div style="font-size:0.83rem; color:#fde68a;"><strong>Recommendation for Human Review:</strong> {r['Recommendation for Human Review']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("###### Observations vs. Modeling Assumptions & Methodological Boundaries")
        obs_df_tab = build_observations_vs_assumptions(filtered_master, filtered_events, risk_res=risk_res)
        st.dataframe(obs_df_tab, width="stretch", hide_index=True)
        st.download_button(
            "📥 Download Observations vs. Assumptions (CSV)",
            data=export_dataframe_csv_bytes(obs_df_tab),
            file_name="sprint7_observations_vs_assumptions.csv",
            mime="text/csv",
            key=f"{key_prefix}_dl_obs_assump",
        )

    with tabs[4]:
        st.markdown("##### A. Multi-Session Comparison")
        sid_choices = filtered_master["session_id"].astype(str).tolist()
        default_cmp = sid_choices[:2] if len(sid_choices) >= 2 else sid_choices
        sel_cmp_sids = st.multiselect(
            "Select 2 or more Session IDs to compare:",
            options=sid_choices,
            default=default_cmp,
            key=f"{key_prefix}_cmp_sids",
        )
        if len(sel_cmp_sids) >= 1:
            cmp_res = compare_sessions_detail(filtered_master, filtered_events, sel_cmp_sids)
            comp_df = cmp_res["comparison_df"]
            st.dataframe(comp_df, width="stretch", hide_index=True)

            cc1, cc2 = st.columns(2)
            with cc1:
                if not comp_df.empty:
                    melted = comp_df.melt(
                        id_vars=["session_id"],
                        value_vars=[c for c in ["integrity_score", "weighted_risk_score", "monitoring_coverage_pct"] if c in comp_df.columns],
                        var_name="Metric",
                        value_name="Value",
                    )
                    fig_cmp = px.bar(
                        melted,
                        x="session_id",
                        y="Value",
                        color="Metric",
                        barmode="group",
                        color_discrete_sequence=["#10b981", "#ef4444", "#00d2ff"],
                    )
                    st.plotly_chart(_style_plotly(fig_cmp, 300), width="stretch")

            with cc2:
                ev_mat = cmp_res["event_matrix_df"]
                if not ev_mat.empty:
                    fig_evc = px.bar(
                        ev_mat,
                        x="event_type",
                        y="count",
                        color="session_id",
                        barmode="group",
                        color_discrete_sequence=SPRINT7_CHART_PALETTE,
                    )
                    st.plotly_chart(_style_plotly(fig_evc, 300), width="stretch")
                else:
                    st.info("No events available for the selected sessions.")

        st.markdown("<hr style='border:0; border-top:1px solid #25306b;'>", unsafe_allow_html=True)
        st.markdown("##### B. Chronological Event Timeline")
        tl_sids = st.multiselect(
            "Filter timeline by Session ID (leave blank for all filtered sessions):",
            options=sid_choices,
            default=sid_choices[:1] if sid_choices else [],
            key=f"{key_prefix}_tl_sids",
        )
        tl_df = get_session_event_timeline(filtered_events, sessions, tl_sids or None)
        if not tl_df.empty:
            tl_plot = tl_df.head(500)
            fig_tl = px.scatter(
                tl_plot,
                x="event_time",
                y="event_type",
                color="severity_label",
                symbol="session_id" if tl_plot["session_id"].nunique() <= 6 else None,
                hover_data=["session_id", "elapsed_minutes", "severity"],
                color_discrete_map={
                    "Normal (Tier 0)": "#10b981",
                    "Warning (Tier 1)": "#f59e0b",
                    "Critical (Tier 2)": "#ef4444",
                },
                labels={"event_time": "Timestamp", "event_type": "Event Category"},
            )
            st.plotly_chart(_style_plotly(fig_tl, 300), width="stretch")
            st.dataframe(tl_df.head(300), width="stretch", hide_index=True, height=260)
        else:
            st.info("No chronological events found for the selected sessions.")

    with tabs[5]:
        st.markdown("##### C. Isolation Forest & Statistical Anomaly Detection")
        contam = st.slider("Isolation Forest Expected Contamination Rate", 0.02, 0.25, 0.08, 0.02, key=f"{key_prefix}_iso_contam")
        anom_tab_res = (
            anom_res
            if abs(contam - 0.08) < 1e-6
            else _cached_isolation_forest(filter_tag, contamination=contam, _filtered_master=filtered_master)
        )

        if not anom_tab_res.get("feasible"):
            st.warning(anom_tab_res.get("message", "Insufficient records for Isolation Forest."))
        else:
            asum = anom_tab_res["summary"]
            ak1, ak2, ak3, ak4 = st.columns(4)
            ak1.metric("Sessions Evaluated", f"{asum['total_sessions']:,}")
            ak2.metric("Isolation Forest Flags", f"{asum['anomalies_detected']:,}")
            ak3.metric("Anomaly Rate", f"{asum['anomaly_rate_pct']:.2f}%")
            ak4.metric("IQR/Z Consensus Overlap", f"{asum['consensus_with_statistical']:,}")

            ac1, ac2 = st.columns([1.2, 1])
            with ac1:
                adf = anom_tab_res["anomaly_df"]
                fig_anom = px.scatter(
                    adf,
                    x="duration_minutes",
                    y="total_events",
                    color="isolation_anomaly",
                    size=(adf["anomaly_score"] - float(adf["anomaly_score"].min()) + 0.05) if not adf.empty else None,
                    hover_data=["session_id", "candidate_id", "integrity_score", "anomaly_score", "contributing_features"],
                    color_discrete_map={True: "#ef4444", False: "#00d2ff"},
                    labels={"isolation_anomaly": "Statistical Anomaly", "duration_minutes": "Duration (min)", "total_events": "Total Events"},
                )
                st.plotly_chart(_style_plotly(fig_anom, 320), width="stretch")

            with ac2:
                f_contrib = anom_tab_res["feature_contributions_df"]
                if not f_contrib.empty:
                    fig_fcon = px.bar(
                        f_contrib,
                        x="Mean |Z-Score| Among Anomalies",
                        y="Feature",
                        orientation="h",
                        color_discrete_sequence=["#f59e0b"],
                    )
                    st.plotly_chart(_style_plotly(fig_fcon, 320), width="stretch")

            st.markdown("###### Flagged Unusual Sessions & Feature Explanations")
            if not anom_tab_res["flagged_df"].empty:
                st.dataframe(anom_tab_res["flagged_df"], width="stretch", hide_index=True, height=260)
            else:
                st.success("No multivariate anomalies flagged at this contamination setting.")

        st.markdown("<hr style='border:0; border-top:1px solid #25306b;'>", unsafe_allow_html=True)
        st.markdown("##### D. Department / Cohort Analytics")
        st.info(cohort_res["statistical_test"]["summary"])
        coh_df = cohort_res["cohort_summary_df"]
        if not coh_df.empty:
            st.dataframe(coh_df, width="stretch", hide_index=True)
            dc1, dc2 = st.columns(2)
            with dc1:
                fig_cmean = px.bar(
                    coh_df,
                    x="department",
                    y=["mean_score", "median_score"],
                    barmode="group",
                    color_discrete_sequence=["#00d2ff", "#10b981"],
                )
                st.plotly_chart(_style_plotly(fig_cmean, 300), width="stretch")
            with dc2:
                dept_ev = cohort_res["dept_event_df"]
                if not dept_ev.empty:
                    fig_dev = px.bar(
                        dept_ev,
                        x="department",
                        y="event_count",
                        color="event_type",
                        barmode="stack",
                        color_discrete_sequence=SPRINT7_CHART_PALETTE,
                    )
                    st.plotly_chart(_style_plotly(fig_dev, 300), width="stretch")

    with tabs[6]:
        st.markdown("##### E. Monitoring Coverage & Technical Gap Separation")
        csum = coverage_res["summary"]
        ck1, ck2, ck3, ck4 = st.columns(4)
        ck1.metric("Avg Coverage %", f"{csum['avg_coverage_pct']:.2f}%")
        ck2.metric("Full Coverage (>=95%)", f"{csum['full_coverage_sessions']:,}")
        ck3.metric("Behavioral Face Absent", f"{csum['face_not_visible_events']:,}")
        ck4.metric("Technical Camera/Net Gaps", f"{csum['camera_gap_events'] + csum['network_reconnect_events']:,}")

        st.dataframe(coverage_res["breakdown_df"], width="stretch", hide_index=True)
        for lim in coverage_res["limitations"]:
            st.caption(f"• {lim}")

        cov_c1, cov_c2 = st.columns(2)
        with cov_c1:
            fig_cov = px.histogram(
                coverage_res["session_coverage_df"],
                x="monitoring_coverage_pct",
                nbins=12,
                color_discrete_sequence=["#00d2ff"],
                labels={"monitoring_coverage_pct": "Session Monitoring Coverage %"},
            )
            st.plotly_chart(_style_plotly(fig_cov, 280), width="stretch")
        with cov_c2:
            st.markdown("###### Lowest-Coverage Sessions")
            st.dataframe(coverage_res["session_coverage_df"].head(50), width="stretch", hide_index=True, height=280)

        st.markdown("<hr style='border:0; border-top:1px solid #25306b;'>", unsafe_allow_html=True)
        st.markdown("##### F. Data Quality Monitor")
        dq_mon = build_data_quality_monitor(raw_dict, pipeline_dict, audit_dict)
        dqs = dq_mon["dq_score"]
        dqk1, dqk2, dqk3, dqk4, dqk5 = st.columns(5)
        dqk1.metric("Overall Quality", f"{dqs['overall_score']}%")
        dqk2.metric("Completeness", f"{dqs['completeness_score']}%")
        dqk3.metric("Consistency", f"{dqs['consistency_score']}%")
        dqk4.metric("Accuracy", f"{dqs['accuracy_score']}%")
        dqk5.metric("Uniqueness", f"{dqs['uniqueness_score']}%")

        q1, q2 = st.columns(2)
        with q1:
            st.markdown("###### Pre- vs Post-Cleaning Table Health")
            st.dataframe(dq_mon["table_health_df"], width="stretch", hide_index=True)
        with q2:
            st.markdown("###### Consistency, Orphans & Timestamp Audits")
            st.dataframe(dq_mon["inconsistency_df"], width="stretch", hide_index=True)

        st.markdown("<hr style='border:0; border-top:1px solid #25306b;'>", unsafe_allow_html=True)
        st.markdown("##### G. Export Center (Filtered CSV & PDF Analytics Report)")
        ex1, ex2, ex3, ex4 = st.columns(4)
        with ex1:
            st.download_button(
                "📥 Filtered Sessions CSV",
                data=export_dataframe_csv_bytes(filtered_master),
                file_name="sprint7_filtered_session_analytics.csv",
                mime="text/csv",
                width="stretch",
                key=f"{key_prefix}_exp_sess",
            )
        with ex2:
            clust_export_df = cluster_res["clustered_df"] if cluster_res.get("feasible") else pd.DataFrame()
            st.download_button(
                "📥 K-Means Clusters CSV",
                data=export_dataframe_csv_bytes(clust_export_df),
                file_name="sprint7_cluster_results.csv",
                mime="text/csv",
                width="stretch",
                key=f"{key_prefix}_exp_clust",
            )
        with ex3:
            anom_export_df = anom_tab_res["flagged_df"] if anom_tab_res.get("feasible") else pd.DataFrame()
            st.download_button(
                "📥 Anomaly Flags CSV",
                data=export_dataframe_csv_bytes(anom_export_df),
                file_name="sprint7_anomaly_flags.csv",
                mime="text/csv",
                width="stretch",
                key=f"{key_prefix}_exp_anom",
            )
        with ex4:
            if st.session_state.get(f"{key_prefix}_pdf_tag") != filter_tag:
                st.session_state.pop(f"{key_prefix}_pdf_bytes", None)
            if st.button("📄 Build PDF Report", type="primary", width="stretch", key=f"{key_prefix}_gen_pdf"):
                with st.spinner("Rendering Sprint 7 PDF report with embedded charts..."):
                    pdf_bytes = build_sprint7_pdf_report(
                        kpis=kpis,
                        master_df=filtered_master,
                        risk_res=risk_res,
                        cluster_res=cluster_res,
                        cohort_res=cohort_res,
                        coverage_res=coverage_res,
                        insights_res=insights_res,
                        source_provenance=source_provenance,
                    )
                    st.session_state[f"{key_prefix}_pdf_bytes"] = pdf_bytes
                    st.session_state[f"{key_prefix}_pdf_tag"] = filter_tag
            if f"{key_prefix}_pdf_bytes" in st.session_state:
                st.download_button(
                    "⬇️ Download Sprint 7 PDF",
                    data=st.session_state[f"{key_prefix}_pdf_bytes"],
                    file_name="Team4_Sprint7_Analytics_Report.pdf",
                    mime="application/pdf",
                    width="stretch",
                    key=f"{key_prefix}_dl_pdf",
                )
