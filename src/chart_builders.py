"""
Interactive Plotly Chart Builders & CSV-Verified Aggregation Helpers
Team 4: Smart Exam Monitoring & Integrity Analytics Platform

Constructs responsive, dark-navy Plotly charts driven exclusively by active,
filtered project CSV dataframes (no hardcoded or fabricated series).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.outlier_detection import (
    build_outlier_feature_matrix,
    detect_iqr_outliers,
    detect_zscore_outliers,
)
from src.stitch_ui import style_stitch_plotly

RISK_PALETTE: Dict[str, str] = {
    "Low": "#10b981",
    "Medium": "#f59e0b",
    "High": "#ef4444",
    "Unknown": "#64748b",
}
RISK_ORDER: List[str] = ["Low", "Medium", "High", "Unknown"]

CANONICAL_DEPT_ORDER: List[str] = ["ECE", "CSE", "MECH", "CIVIL"]
DEPT_PALETTE: Dict[str, str] = {
    "ECE": "#00d2ff",
    "CSE": "#10b981",
    "MECH": "#f59e0b",
    "CIVIL": "#a855f7",
    "Group A": "#00d2ff",
    "Group B": "#10b981",
    "Group C": "#f59e0b",
    "Unassigned": "#64748b",
}
CLUSTER_PALETTE: List[str] = [
    "#00d2ff",
    "#10b981",
    "#f59e0b",
    "#a855f7",
    "#38bdf8",
    "#ef4444",
    "#fb7185",
]
SEVERITY_PALETTE: Dict[str, str] = {
    "Normal (Tier 0)": "#10b981",
    "Warning (Tier 1)": "#f59e0b",
    "Critical (Tier 2)": "#ef4444",
    "Unknown": "#64748b",
}

OUTLIER_FEATURE_DEFS: List[Tuple[str, str]] = [
    ("duration_minutes", "Session Duration (min)"),
    ("total_event_count", "Total Events"),
    ("suspicious_activity_count", "Suspicious Events"),
    ("integrity_score", "Integrity Score"),
]


def order_departments(values: Sequence[Any]) -> List[str]:
    """Order canonical engineering departments (ECE, CSE, MECH, CIVIL) first, then others alphabetically."""
    cleaned = []
    for val in values:
        txt = str(val).strip() if pd.notna(val) and str(val).strip() else "Unassigned"
        if txt not in cleaned:
            cleaned.append(txt)
    head = [d for d in CANONICAL_DEPT_ORDER if d in cleaned]
    tail = sorted(d for d in cleaned if d not in CANONICAL_DEPT_ORDER)
    return head + tail


def _clean_risk_series(series: pd.Series) -> pd.Series:
    """Normalize missing or unknown risk category values consistently."""
    s = series.fillna("Unknown").astype(str).str.strip()
    return s.where(s.isin(["Low", "Medium", "High"]), "Unknown")


def prepare_department_event_matrix(
    events: pd.DataFrame,
    sessions: pd.DataFrame,
    candidates: pd.DataFrame,
) -> pd.DataFrame:
    """
    Aggregate actual event counts into a Department x Event Category pivot table.
    Preserves every row in filtered `events` (unmatched rows are labeled `Unassigned`).
    """
    if events is None or events.empty or "event_type" not in events.columns:
        return pd.DataFrame()

    ev = events[["session_id", "event_type"]].copy() if "session_id" in events.columns else events[["event_type"]].copy()
    ev["event_type"] = ev["event_type"].fillna("unknown").astype(str).str.strip()

    if "session_id" in ev.columns and sessions is not None and not sessions.empty and "session_id" in sessions.columns:
        sess_map = (
            sessions[["session_id", "candidate_id"]]
            .drop_duplicates(subset=["session_id"])
            .copy()
        )
        sess_map["session_id"] = sess_map["session_id"].astype(str).str.strip()
        sess_map["candidate_id"] = sess_map["candidate_id"].astype(str).str.strip()
        ev["session_id"] = ev["session_id"].astype(str).str.strip()
        ev = ev.merge(sess_map, on="session_id", how="left")
    else:
        ev["candidate_id"] = "Unassigned"

    ev["candidate_id"] = ev["candidate_id"].fillna("Unassigned").astype(str).str.strip()

    if candidates is not None and not candidates.empty and "candidate_id" in candidates.columns:
        cand = candidates.drop_duplicates(subset=["candidate_id"]).copy()
        cand["candidate_id"] = cand["candidate_id"].astype(str).str.strip()
        if "department" in cand.columns:
            d_raw = cand["department"].fillna("").astype(str).str.strip()
            grp_raw = (
                cand["candidate_group"].fillna("Unassigned").astype(str).str.strip()
                if "candidate_group" in cand.columns
                else pd.Series("Unassigned", index=cand.index)
            )
            cand["department"] = np.where(d_raw != "", d_raw, grp_raw)
        elif "candidate_group" in cand.columns:
            cand["department"] = cand["candidate_group"].fillna("Unassigned").astype(str).str.strip()
        else:
            cand["department"] = "Unassigned"
        ev = ev.merge(cand[["candidate_id", "department"]], on="candidate_id", how="left")
    else:
        ev["department"] = "Unassigned"

    ev["department"] = ev["department"].fillna("Unassigned").astype(str).str.strip()
    ev["department"] = ev["department"].replace("", "Unassigned")

    pivot = pd.crosstab(ev["department"], ev["event_type"])
    if pivot.empty:
        return pivot

    dept_order = order_departments(pivot.index.tolist())
    col_order = pivot.sum(axis=0).sort_values(ascending=False).index.tolist()
    return pivot.reindex(index=dept_order, columns=col_order, fill_value=0)


# ─────────────────────────────────────────────────────────────────────────────
# Chart 1: Event Category Distribution (Interactive Donut)
# ─────────────────────────────────────────────────────────────────────────────
def build_event_category_donut(freq_tbl: pd.DataFrame, height: int = 330) -> Optional[go.Figure]:
    """Donut chart showing event type labels, percentages, and exact counts on hover."""
    if freq_tbl is None or freq_tbl.empty or "event_type" not in freq_tbl.columns:
        return None
    df = freq_tbl.copy()
    df["count"] = pd.to_numeric(df["count"], errors="coerce").fillna(0).astype(int)
    df = df[df["count"] > 0].sort_values("count", ascending=False)
    if df.empty:
        return None

    fig = px.pie(
        df,
        values="count",
        names="event_type",
        hole=0.56,
        color="event_type",
        color_discrete_sequence=CLUSTER_PALETTE,
    )
    fig.update_traces(
        textposition="inside",
        textinfo="label+percent",
        insidetextorientation="horizontal",
        hovertemplate="<b>%{label}</b><br>Event Count: %{value:,}<br>Percentage: %{percent}<extra></extra>",
        marker=dict(line=dict(color="#0c1729", width=2)),
        pull=[0.02 if i == 0 else 0.0 for i in range(len(df))],
    )
    style_stitch_plotly(fig, height=height, title="1. Event Category Distribution", legend_horizontal=True)
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# Chart 8: Event Frequency Comparison (Bar Chart)
# ─────────────────────────────────────────────────────────────────────────────
def build_event_frequency_bar(freq_tbl: pd.DataFrame, height: int = 330) -> Optional[go.Figure]:
    """Sorted bar chart comparing exact event counts and percentage share across event types."""
    if freq_tbl is None or freq_tbl.empty or "event_type" not in freq_tbl.columns:
        return None
    df = freq_tbl.copy()
    df["count"] = pd.to_numeric(df["count"], errors="coerce").fillna(0).astype(int)
    df = df[df["count"] > 0].sort_values("count", ascending=False)
    if df.empty:
        return None

    total = max(int(df["count"].sum()), 1)
    if "percentage" not in df.columns:
        df["percentage"] = (df["count"] / total * 100.0).round(2)
    else:
        df["percentage"] = pd.to_numeric(df["percentage"], errors="coerce").fillna(0.0).round(2)

    fig = px.bar(
        df,
        x="event_type",
        y="count",
        color="event_type",
        text="count",
        custom_data=["percentage"],
        color_discrete_sequence=CLUSTER_PALETTE,
    )
    fig.update_traces(
        texttemplate="%{y:,}",
        textposition="outside",
        cliponaxis=False,
        hovertemplate="<b>%{x}</b><br>Event Count: %{y:,}<br>Share: %{customdata[0]:.2f}%<extra></extra>",
    )
    style_stitch_plotly(
        fig,
        height=height,
        title="8. Event Frequency Comparison",
        xaxis_title="Event Category",
        yaxis_title="Event Count",
    )
    fig.update_layout(showlegend=False)
    y_max = int(df["count"].max())
    fig.update_yaxes(range=[0, max(y_max * 1.18, 5)])
    return fig


def build_severity_tier_donut(sev_df: pd.DataFrame, height: int = 330) -> Optional[go.Figure]:
    """Upgraded severity tier donut chart preserving exact counts and percentages."""
    if sev_df is None or sev_df.empty:
        return None
    lbl_col = "severity_label" if "severity_label" in sev_df.columns else sev_df.columns[0]
    cnt_col = "count" if "count" in sev_df.columns else sev_df.columns[1]
    df = sev_df.copy()
    df[cnt_col] = pd.to_numeric(df[cnt_col], errors="coerce").fillna(0).astype(int)
    df = df[df[cnt_col] > 0]
    if df.empty:
        return None

    fig = px.pie(
        df,
        values=cnt_col,
        names=lbl_col,
        hole=0.56,
        color=lbl_col,
        color_discrete_map=SEVERITY_PALETTE,
    )
    fig.update_traces(
        textposition="inside",
        textinfo="label+percent",
        hovertemplate="<b>%{label}</b><br>Event Count: %{value:,}<br>Share: %{percent}<extra></extra>",
        marker=dict(line=dict(color="#0c1729", width=2)),
    )
    style_stitch_plotly(fig, height=height, title="Event Severity Tier Breakdown", legend_horizontal=True)
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# Chart 2: Department-wise Score Distribution (Box Plot)
# ─────────────────────────────────────────────────────────────────────────────
def build_department_score_boxplot(
    master_df: pd.DataFrame,
    height: int = 340,
) -> Tuple[Optional[go.Figure], Dict[str, Any]]:
    """
    Interactive Box Plot comparing score distributions across departments (ECE, CSE, MECH, CIVIL
    or cohort groups), explicitly displaying median, Q1/Q3 quartiles, fences, and outliers.
    """
    meta: Dict[str, Any] = {
        "n_valid": 0,
        "n_excluded_missing": 0,
        "departments": [],
        "has_canonical_departments": False,
    }
    if master_df is None or master_df.empty or "integrity_score" not in master_df.columns:
        return None, meta

    df = master_df.copy()
    df["integrity_score"] = pd.to_numeric(df["integrity_score"], errors="coerce")
    n_missing = int(df["integrity_score"].isna().sum())
    df = df.dropna(subset=["integrity_score"]).copy()
    meta["n_excluded_missing"] = n_missing
    meta["n_valid"] = len(df)
    if df.empty:
        return None, meta

    dept_raw = df["department"] if "department" in df.columns else pd.Series("Unassigned", index=df.index)
    df["department"] = dept_raw.fillna("Unassigned").astype(str).str.strip().replace("", "Unassigned")
    df["risk_level"] = _clean_risk_series(df["risk_level"]) if "risk_level" in df.columns else "Unknown"

    dept_order = order_departments(df["department"].unique().tolist())
    meta["departments"] = dept_order
    meta["has_canonical_departments"] = any(d in CANONICAL_DEPT_ORDER for d in dept_order)

    color_map = {
        d: DEPT_PALETTE.get(d, CLUSTER_PALETTE[idx % len(CLUSTER_PALETTE)])
        for idx, d in enumerate(dept_order)
    }
    hover_cols = [c for c in ["session_id", "candidate_id", "risk_level", "total_events"] if c in df.columns]

    fig = px.box(
        df,
        x="department",
        y="integrity_score",
        color="department",
        category_orders={"department": dept_order},
        color_discrete_map=color_map,
        points="outliers",
        hover_data=hover_cols,
    )
    fig.update_traces(
        boxmean=False,
        line=dict(width=2),
        marker=dict(size=7, opacity=0.9, line=dict(width=1, color="#f8fafc")),
        jitter=0.25,
    )
    style_stitch_plotly(
        fig,
        height=height,
        title="2. Department-Wise Score Distribution (Median, Quartiles & Outliers)",
        xaxis_title="Department / Cohort",
        yaxis_title="Integrity Score (0–100)",
    )
    fig.update_layout(showlegend=False)
    y_min = max(0.0, float(df["integrity_score"].min()) - 5.0)
    y_max = min(105.0, float(df["integrity_score"].max()) + 6.0)
    fig.update_yaxes(range=[y_min, y_max])
    return fig, meta


# ─────────────────────────────────────────────────────────────────────────────
# Chart 3: Session Activity Analysis (Scatter Plot)
# ─────────────────────────────────────────────────────────────────────────────
def build_session_activity_scatter(
    master_df: pd.DataFrame,
    height: int = 340,
) -> Tuple[Optional[go.Figure], Dict[str, Any]]:
    """
    Scatter Plot: X = Session Duration (min), Y = Total Events, Color = Risk Category.
    Includes session, candidate, score, department, and status on hover.
    """
    meta: Dict[str, Any] = {"n_plotted": 0, "n_dropped_missing": 0}
    if master_df is None or master_df.empty:
        return None, meta
    if not {"duration_minutes", "total_events"}.issubset(master_df.columns):
        return None, meta

    df = master_df.copy()
    df["duration_minutes"] = pd.to_numeric(df["duration_minutes"], errors="coerce")
    df["total_events"] = pd.to_numeric(df["total_events"], errors="coerce")
    df["integrity_score"] = pd.to_numeric(df.get("integrity_score", np.nan), errors="coerce")
    valid = df.dropna(subset=["duration_minutes", "total_events"]).copy()
    meta["n_dropped_missing"] = len(df) - len(valid)
    meta["n_plotted"] = len(valid)
    if valid.empty:
        return None, meta

    valid["risk_level"] = _clean_risk_series(valid["risk_level"]) if "risk_level" in valid.columns else "Unknown"
    hover_cols = [
        c
        for c in [
            "session_id",
            "candidate_id",
            "department",
            "integrity_score",
            "unusual_event_count",
            "status",
        ]
        if c in valid.columns
    ]

    fig = px.scatter(
        valid,
        x="duration_minutes",
        y="total_events",
        color="risk_level",
        color_discrete_map=RISK_PALETTE,
        category_orders={"risk_level": [r for r in RISK_ORDER if r in valid["risk_level"].unique()]},
        hover_data=hover_cols,
        labels={
            "duration_minutes": "Session Duration (Minutes)",
            "total_events": "Total Events",
            "risk_level": "Risk Category",
        },
    )
    fig.update_traces(marker=dict(size=10, opacity=0.86, line=dict(width=1, color="#060e1a")))
    style_stitch_plotly(
        fig,
        height=height,
        title="3. Session Activity Analysis (Duration vs. Total Events)",
        xaxis_title="Session Duration (Minutes)",
        yaxis_title="Total Monitoring Events",
        legend_horizontal=True,
    )
    return fig, meta


# ─────────────────────────────────────────────────────────────────────────────
# Chart 4: Hourly Event Activity (Line Chart)
# ─────────────────────────────────────────────────────────────────────────────
def build_hourly_activity_line(hourly_df: pd.DataFrame, height: int = 310) -> Optional[go.Figure]:
    """Interactive spline line chart showing exact hourly event counts and day share on hover."""
    if hourly_df is None or hourly_df.empty or "event_count" not in hourly_df.columns:
        return None
    df = hourly_df.copy()
    if "hour" in df.columns:
        df["hour"] = pd.to_numeric(df["hour"], errors="coerce")
        df = df.dropna(subset=["hour"]).sort_values("hour")
    if df.empty:
        return None

    if "hour_formatted" not in df.columns:
        df["hour_formatted"] = df["hour"].apply(lambda h: f"{int(h):02d}:00")
    if "percentage" not in df.columns:
        tot = max(float(df["event_count"].sum()), 1.0)
        df["percentage"] = (df["event_count"] / tot * 100.0).round(2)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df["hour_formatted"].tolist(),
            y=df["event_count"].tolist(),
            customdata=df[["percentage"]].to_numpy(),
            mode="lines+markers",
            name="Events / Hour",
            line=dict(color="#00d2ff", width=3, shape="spline"),
            marker=dict(size=9, color="#10b981", line=dict(width=1.5, color="#f8fafc")),
            fill="tozeroy",
            fillcolor="rgba(0, 210, 255, 0.10)",
            hovertemplate="<b>Hour: %{x}</b><br>Event Count: %{y:,}<br>Share: %{customdata[0]:.2f}%<extra></extra>",
        )
    )
    style_stitch_plotly(
        fig,
        height=height,
        title="4. Hourly Event Activity",
        xaxis_title="Exam Hour (24h Clock)",
        yaxis_title="Event Count",
    )
    fig.update_xaxes(type="category")
    y_max = int(df["event_count"].max())
    fig.update_yaxes(range=[0, max(y_max * 1.15, 5)])
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# Chart 5: Event Intensity Heatmap (Department vs Event Category)
# ─────────────────────────────────────────────────────────────────────────────
def build_event_intensity_heatmap(
    events: pd.DataFrame,
    sessions: pd.DataFrame,
    candidates: pd.DataFrame,
    height: int = 330,
) -> Optional[go.Figure]:
    """Heatmap displaying actual event counts across Departments and Event Categories."""
    pivot = prepare_department_event_matrix(events, sessions, candidates)
    if pivot.empty:
        return None

    fig = px.imshow(
        pivot,
        text_auto=",d",
        aspect="auto",
        color_continuous_scale=[
            [0.0, "#0b1628"],
            [0.2, "#0d4a6b"],
            [0.55, "#00a6d6"],
            [0.85, "#f59e0b"],
            [1.0, "#ef4444"],
        ],
        labels=dict(x="Event Category", y="Department / Cohort", color="Event Count"),
    )
    fig.update_traces(
        hovertemplate="<b>Department: %{y}</b><br>Event Category: %{x}<br>Event Count: %{z:,}<extra></extra>"
    )
    style_stitch_plotly(
        fig,
        height=height,
        title="5. Event Intensity Heatmap (Department vs. Event Category)",
        xaxis_title="Event Category",
        yaxis_title="Department / Cohort",
    )
    fig.update_xaxes(tickangle=-20)
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# Chart 6: Risk Distribution (Donut Chart)
# ─────────────────────────────────────────────────────────────────────────────
def build_risk_distribution_donut(master_df: pd.DataFrame, height: int = 310) -> Optional[go.Figure]:
    """Consistent Low/Medium/High Donut chart with percentage labels and exact session counts on hover."""
    if master_df is None or master_df.empty or "risk_level" not in master_df.columns:
        return None
    df = master_df.copy()
    df["risk_level"] = _clean_risk_series(df["risk_level"])
    vc = df["risk_level"].value_counts()
    rows = []
    for tier in RISK_ORDER:
        cnt = int(vc.get(tier, 0))
        if cnt > 0:
            rows.append({"risk_level": tier, "count": cnt})
    if not rows:
        return None

    rc_df = pd.DataFrame(rows)
    fig = px.pie(
        rc_df,
        values="count",
        names="risk_level",
        color="risk_level",
        color_discrete_map=RISK_PALETTE,
        category_orders={"risk_level": [r["risk_level"] for r in rows]},
        hole=0.58,
    )
    fig.update_traces(
        textposition="inside",
        textinfo="label+percent",
        insidetextorientation="horizontal",
        hovertemplate="<b>%{label} Risk</b><br>Sessions: %{value:,}<br>Share: %{percent}<extra></extra>",
        marker=dict(line=dict(color="#0c1729", width=2)),
        sort=False,
    )
    style_stitch_plotly(fig, height=height, title="6. Risk Category Distribution", legend_horizontal=True)
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# Chart 7: Integrity Score Distribution (Histogram)
# ─────────────────────────────────────────────────────────────────────────────
def build_integrity_histogram(
    master_df: pd.DataFrame,
    height: int = 310,
) -> Tuple[Optional[go.Figure], Dict[str, Any]]:
    """Histogram of session integrity scores colored consistently by risk tier."""
    meta: Dict[str, Any] = {"n_valid": 0, "n_missing": 0}
    if master_df is None or master_df.empty or "integrity_score" not in master_df.columns:
        return None, meta

    df = master_df.copy()
    df["integrity_score"] = pd.to_numeric(df["integrity_score"], errors="coerce")
    meta["n_missing"] = int(df["integrity_score"].isna().sum())
    valid = df.dropna(subset=["integrity_score"]).copy()
    meta["n_valid"] = len(valid)
    if valid.empty:
        return None, meta

    valid["risk_level"] = _clean_risk_series(valid["risk_level"]) if "risk_level" in valid.columns else "Unknown"
    fig = px.histogram(
        valid,
        x="integrity_score",
        color="risk_level",
        nbins=20,
        barmode="stack",
        color_discrete_map=RISK_PALETTE,
        category_orders={"risk_level": [r for r in RISK_ORDER if r in valid["risk_level"].unique()]},
        labels={"integrity_score": "Integrity Score (0–100)", "risk_level": "Risk Category"},
    )
    fig.update_traces(marker=dict(line=dict(color="#0c1729", width=1)))
    fig.add_vline(x=50, line_dash="dot", line_color="#ef4444", annotation_text="50", annotation_position="top left")
    fig.add_vline(x=65, line_dash="dash", line_color="#f59e0b", annotation_text="65", annotation_position="top")
    fig.add_vline(x=80, line_dash="dash", line_color="#10b981", annotation_text="80", annotation_position="top right")
    style_stitch_plotly(
        fig,
        height=height,
        title="7. Integrity Score Distribution",
        xaxis_title="Integrity Score (0–100)",
        yaxis_title="Session Count (Frequency)",
        legend_horizontal=True,
    )
    return fig, meta


# ─────────────────────────────────────────────────────────────────────────────
# Chart 9: K-Means Clustering, Elbow & Silhouette Visualizations
# ─────────────────────────────────────────────────────────────────────────────
def build_elbow_line(elbow_df: pd.DataFrame, k_used: int, height: int = 300) -> Optional[go.Figure]:
    """Elbow Method plot (Inertia vs K)."""
    if elbow_df is None or elbow_df.empty or not {"k", "inertia"}.issubset(elbow_df.columns):
        return None
    df = elbow_df.sort_values("k").copy()
    fig = px.line(
        df,
        x="k",
        y="inertia",
        markers=True,
        labels={"k": "Number of Clusters (K)", "inertia": "Within-Cluster Inertia (SSE)"},
    )
    fig.update_traces(
        line=dict(color="#00d2ff", width=3),
        marker=dict(size=9, color="#10b981", line=dict(width=1.5, color="#f8fafc")),
        hovertemplate="<b>K = %{x}</b><br>Inertia (SSE): %{y:,.2f}<extra></extra>",
    )
    fig.add_vline(
        x=k_used,
        line_dash="dash",
        line_color="#f59e0b",
        annotation_text=f"K={k_used}",
    )
    style_stitch_plotly(
        fig,
        height=height,
        title="Elbow Method (Inertia vs. K)",
        xaxis_title="Number of Clusters (K)",
        yaxis_title="Inertia (Within-Cluster SSE)",
    )
    fig.update_xaxes(dtick=1)
    return fig


def build_silhouette_bar(elbow_df: pd.DataFrame, k_used: int, height: int = 300) -> Optional[go.Figure]:
    """Silhouette Score comparison bar chart across candidate K values."""
    if elbow_df is None or elbow_df.empty or "silhouette_score" not in elbow_df.columns:
        return None
    df = elbow_df.dropna(subset=["silhouette_score"]).sort_values("k").copy()
    if df.empty:
        return None
    fig = px.bar(
        df,
        x="k",
        y="silhouette_score",
        text="silhouette_score",
        color="silhouette_score",
        color_continuous_scale=["#f59e0b", "#00d2ff", "#10b981"],
        labels={"k": "Number of Clusters (K)", "silhouette_score": "Silhouette Score"},
    )
    fig.update_traces(
        texttemplate="%{y:.3f}",
        textposition="outside",
        cliponaxis=False,
        hovertemplate="<b>K = %{x}</b><br>Silhouette Score: %{y:.4f}<extra></extra>",
    )
    fig.add_vline(x=k_used, line_dash="dash", line_color="#f59e0b")
    style_stitch_plotly(
        fig,
        height=height,
        title="Silhouette Score Optimization Across K",
        xaxis_title="Number of Clusters (K)",
        yaxis_title="Silhouette Score",
    )
    fig.update_xaxes(dtick=1)
    y_top = max(float(df["silhouette_score"].max()) * 1.18, 0.2)
    fig.update_yaxes(range=[min(0.0, float(df["silhouette_score"].min()) - 0.05), min(1.05, y_top)])
    return fig


def build_kmeans_pca_scatter(km_res: Dict[str, Any], height: int = 360) -> Optional[go.Figure]:
    """9. 2D PCA K-Means cluster scatter displaying cluster labels, centroids, and valid Silhouette Score."""
    if not km_res or not km_res.get("feasible", False):
        return None
    cl_df = km_res.get("clustered_df", pd.DataFrame())
    if cl_df is None or cl_df.empty or not {"pca_1", "pca_2", "cluster_label"}.issubset(cl_df.columns):
        return None

    var_ratio = km_res.get("explained_variance_ratio", [0.0, 0.0])
    v1 = float(var_ratio[0]) if len(var_ratio) > 0 else 0.0
    v2 = float(var_ratio[1]) if len(var_ratio) > 1 else 0.0
    sil = km_res.get("silhouette_score")
    k_used = km_res.get("k_used", cl_df["cluster_label"].nunique())
    sil_suffix = f"Silhouette = {sil:.3f}" if sil is not None else "Silhouette = N/A"

    hover_cols = [
        c
        for c in ["session_id", "candidate_id", "department", "integrity_score", "risk_level", "total_events"]
        if c in cl_df.columns
    ]
    fig = px.scatter(
        cl_df,
        x="pca_1",
        y="pca_2",
        color="cluster_label",
        color_discrete_sequence=CLUSTER_PALETTE,
        hover_data=hover_cols,
        labels={
            "pca_1": f"PC1 ({v1:.1f}% variance)",
            "pca_2": f"PC2 ({v2:.1f}% variance)",
            "cluster_label": "Behavioral Cluster",
        },
    )
    fig.update_traces(marker=dict(size=10, opacity=0.86, line=dict(width=1, color="#060e1a")))

    # Add cluster centroid markers in PCA 2D space
    centroids = cl_df.groupby("cluster_label", as_index=False)[["pca_1", "pca_2"]].mean()
    if not centroids.empty:
        fig.add_trace(
            go.Scatter(
                x=centroids["pca_1"],
                y=centroids["pca_2"],
                mode="markers+text",
                name="Cluster Centroids",
                text=[f"C{i + 1}" for i in range(len(centroids))],
                textposition="top center",
                textfont=dict(size=11, color="#f8fafc"),
                marker=dict(symbol="diamond-wide", size=14, color="#f8fafc", line=dict(width=2, color="#00d2ff")),
                customdata=centroids[["cluster_label"]].to_numpy(),
                hovertemplate="<b>Centroid: %{customdata[0]}</b><br>PC1: %{x:.3f}<br>PC2: %{y:.3f}<extra></extra>",
            )
        )

    style_stitch_plotly(
        fig,
        height=height,
        title=f"9. K-Means Behavioral Clusters in 2D PCA Space (K={k_used} • {sil_suffix})",
        xaxis_title=f"Principal Component 1 ({v1:.1f}% variance)",
        yaxis_title=f"Principal Component 2 ({v2:.1f}% variance)",
        legend_horizontal=True,
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# Chart 10: Outlier Analysis (Numerical Feature Box Plots & Outlier Counts)
# ─────────────────────────────────────────────────────────────────────────────
def compute_outlier_analysis_bundle(
    sessions: pd.DataFrame,
    events: pd.DataFrame,
    scores: pd.DataFrame,
    core_features: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """
    Compute real session numerical feature matrix, preserve actual NaN integrity_score values
    (without injecting fallback 70.0), run IQR & Z-Score outlier detection, and build both
    native-scale multi-feature Box Plots and an Outlier Count by Feature bar chart.
    """
    all_feat_keys = [f for f, _ in OUTLIER_FEATURE_DEFS]
    stat_features = list(core_features) if core_features else ["duration_minutes", "total_event_count", "suspicious_activity_count"]

    if sessions is None or sessions.empty:
        return {
            "feature_df": pd.DataFrame(),
            "z_df": pd.DataFrame(),
            "bounds": {},
            "z_stats": {},
            "summary_df": pd.DataFrame(),
            "box_fig": None,
            "count_fig": None,
            "iqr_total_sessions": 0,
            "z_total_sessions": 0,
            "consensus_total_sessions": 0,
        }

    f_matrix = build_outlier_feature_matrix(sessions, events, scores).copy()
    # Replace build_outlier_feature_matrix's fillna(70.0) with true nullable CSV scores
    if scores is not None and not scores.empty and "session_id" in scores.columns and "integrity_score" in scores.columns:
        sc_real = scores[["session_id", "integrity_score"]].drop_duplicates(subset=["session_id"]).copy()
        sc_real["session_id"] = sc_real["session_id"].astype(str).str.strip()
        sc_real["integrity_score"] = pd.to_numeric(sc_real["integrity_score"], errors="coerce")
        f_matrix["session_id"] = f_matrix["session_id"].astype(str).str.strip()
        f_matrix = f_matrix.drop(columns=["integrity_score"], errors="ignore").merge(sc_real, on="session_id", how="left")
    else:
        f_matrix["integrity_score"] = np.nan

    # Run detection over core features for session-level KPI totals, and separately across all 4 features for per-feature charts
    iqr_core_df, _ = detect_iqr_outliers(f_matrix, stat_features)
    z_core_df, _ = detect_zscore_outliers(iqr_core_df, stat_features)

    iqr_all_df, bounds_all = detect_iqr_outliers(f_matrix, all_feat_keys)
    z_all_df, z_stats_all = detect_zscore_outliers(iqr_all_df, all_feat_keys)

    iqr_cnt_sess = int(z_core_df["iqr_is_outlier"].sum()) if "iqr_is_outlier" in z_core_df.columns else 0
    z_cnt_sess = int(z_core_df["zscore_is_outlier"].sum()) if "zscore_is_outlier" in z_core_df.columns else 0
    cons_cnt_sess = (
        int((z_core_df["iqr_is_outlier"] & z_core_df["zscore_is_outlier"]).sum())
        if {"iqr_is_outlier", "zscore_is_outlier"}.issubset(z_core_df.columns)
        else 0
    )

    summary_rows: List[Dict[str, Any]] = []
    bar_rows: List[Dict[str, Any]] = []
    valid_panels: List[Tuple[str, str]] = []

    for feat, label in OUTLIER_FEATURE_DEFS:
        if feat not in z_all_df.columns:
            continue
        series = pd.to_numeric(z_all_df[feat], errors="coerce").dropna()
        if series.empty:
            continue
        valid_panels.append((feat, label))
        iqr_col = f"iqr_outlier_{feat}"
        z_col = f"zscore_outlier_{feat}"
        iqr_f = z_all_df.get(iqr_col, pd.Series(False, index=z_all_df.index)).fillna(False).astype(bool)
        z_f = z_all_df.get(z_col, pd.Series(False, index=z_all_df.index)).fillna(False).astype(bool)
        n_valid = len(series)
        c_iqr = int(iqr_f.sum())
        c_z = int(z_f.sum())
        c_both = int((iqr_f & z_f).sum())

        b_info = bounds_all.get(feat, {})
        z_info = z_stats_all.get(feat, {})
        summary_rows.append(
            {
                "Numerical Feature": label,
                "Valid N": n_valid,
                "IQR Outliers": c_iqr,
                "Z-Score Outliers": c_z,
                "Consensus": c_both,
                "Median": round(float(series.median()), 2),
                "IQR Lower": round(float(b_info.get("lower_bound", 0.0)), 2),
                "IQR Upper": round(float(b_info.get("upper_bound", 0.0)), 2),
                "Mean": round(float(z_info.get("mean", 0.0)), 2),
                "Std": round(float(z_info.get("std", 0.0)), 2),
            }
        )
        bar_rows.extend(
            [
                {"Feature": label, "Method": "IQR (1.5x IQR)", "Outlier Count": c_iqr, "Pct": round(c_iqr / max(n_valid, 1) * 100.0, 2)},
                {"Feature": label, "Method": "Z-Score (|Z| > 2.5)", "Outlier Count": c_z, "Pct": round(c_z / max(n_valid, 1) * 100.0, 2)},
                {"Feature": label, "Method": "Consensus (Both)", "Outlier Count": c_both, "Pct": round(c_both / max(n_valid, 1) * 100.0, 2)},
            ]
        )

    summary_df = pd.DataFrame(summary_rows)

    box_fig: Optional[go.Figure] = None
    if valid_panels:
        box_fig = make_subplots(
            rows=1,
            cols=len(valid_panels),
            subplot_titles=[lbl for _, lbl in valid_panels],
            horizontal_spacing=0.07,
        )
        panel_colors = ["#00d2ff", "#10b981", "#f59e0b", "#a855f7"]
        for idx, (feat, lbl) in enumerate(valid_panels, start=1):
            sub_df = z_all_df[["session_id", feat]].copy()
            sub_df[feat] = pd.to_numeric(sub_df[feat], errors="coerce")
            sub_df = sub_df.dropna(subset=[feat])
            col_hex = panel_colors[(idx - 1) % len(panel_colors)]
            box_fig.add_trace(
                go.Box(
                    y=sub_df[feat],
                    name=lbl,
                    boxpoints="outliers",
                    jitter=0.25,
                    marker=dict(color="#ef4444", size=7, line=dict(width=1, color="#f8fafc")),
                    line=dict(color=col_hex, width=2),
                    fillcolor="rgba(0, 210, 255, 0.14)" if col_hex == "#00d2ff" else "rgba(16, 185, 129, 0.14)",
                    customdata=sub_df[["session_id"]].to_numpy(),
                    hovertemplate=f"<b>{lbl}</b><br>Session: %{{customdata[0]}}<br>Value: %{{y}}<extra></extra>",
                    showlegend=False,
                ),
                row=1,
                col=idx,
            )
        style_stitch_plotly(
            box_fig,
            height=340,
            title="10A. Outlier Box Plots by Numerical Feature (Native Scales)",
        )
        box_fig.update_annotations(font=dict(size=11, color="#cbd5e1"))
        box_fig.update_layout(margin=dict(t=80, b=28, l=42, r=18), title_y=0.97)

    count_fig: Optional[go.Figure] = None
    if bar_rows:
        bdf = pd.DataFrame(bar_rows)
        count_fig = px.bar(
            bdf,
            x="Feature",
            y="Outlier Count",
            color="Method",
            barmode="group",
            text="Outlier Count",
            custom_data=["Pct"],
            color_discrete_map={
                "IQR (1.5x IQR)": "#f59e0b",
                "Z-Score (|Z| > 2.5)": "#ef4444",
                "Consensus (Both)": "#10b981",
            },
        )
        count_fig.update_traces(
            textposition="outside",
            cliponaxis=False,
            hovertemplate="<b>%{x}</b><br>%{fullData.name}: %{y:,} sessions (%{customdata[0]:.1f}%)<extra></extra>",
        )
        style_stitch_plotly(
            count_fig,
            height=330,
            title="10B. Outlier Count by Numerical Feature & Method",
            xaxis_title="Numerical Feature",
            yaxis_title="Flagged Sessions (Count)",
            legend_horizontal=True,
        )
        max_out = max(int(bdf["Outlier Count"].max()), 1)
        count_fig.update_yaxes(range=[0, max(max_out * 1.25, 4)])

    return {
        "feature_df": f_matrix,
        "z_df": z_core_df,
        "bounds": bounds_all,
        "z_stats": z_stats_all,
        "summary_df": summary_df,
        "box_fig": box_fig,
        "count_fig": count_fig,
        "iqr_total_sessions": iqr_cnt_sess,
        "z_total_sessions": z_cnt_sess,
        "consensus_total_sessions": cons_cnt_sess,
    }
