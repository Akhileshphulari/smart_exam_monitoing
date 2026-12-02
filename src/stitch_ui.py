"""
Shared Stitch Cyber-Audit Design System & Reusable Components
Team 4: Smart Exam Monitoring & Integrity Analytics Platform

Provides the unified Obsidian-Navy (#060e1a / #0c1729) + Cyan (#00d2ff) +
Emerald (#10b981) aesthetic and reusable, purely data-driven Bento UI components
shared cleanly across `app.py`, `src/ui.py`, and `pages/*.py`.
"""

from __future__ import annotations

import html
import time
from typing import Any, Dict, Optional, Sequence

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.outlier_detection import explain_outliers
from src.statistical_validation import validate_event_distributions

STITCH_BG_CANVAS = "#060e1a"
STITCH_BG_SIDEBAR = "#08111e"
STITCH_BG_CARD = "#0c1729"
STITCH_BG_SUBCARD = "#101e33"
STITCH_BORDER = "#1a2b44"
STITCH_CYAN = "#00d2ff"
STITCH_EMERALD = "#10b981"
STITCH_AMBER = "#f59e0b"
STITCH_CORAL = "#ef4444"
STITCH_SLATE = "#94a3b8"


def _esc(val: Any) -> str:
    return html.escape(str(val))


def inject_stitch_theme_css() -> None:
    """Inject the unified Stitch Obsidian Cyber-Audit CSS across views."""
    st.markdown(
        """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', 'Segoe UI', system-ui, sans-serif;
    }

    .stApp {
        background-color: #060e1a;
        color: #e2e8f0;
    }

    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #050c17 0%, #081220 100%) !important;
        border-right: 1px solid #16253b !important;
    }
    section[data-testid="stSidebar"] * {
        color: #cbd5e1 !important;
    }
    section[data-testid="stSidebar"] .stRadio div[role="radiogroup"] label {
        border: 1px solid transparent;
        border-radius: 8px;
        padding: 4px 8px;
        margin-bottom: 2px;
        transition: background-color 0.15s ease, border-color 0.15s ease;
    }
    section[data-testid="stSidebar"] .stRadio div[role="radiogroup"] label:hover {
        background: rgba(0, 210, 255, 0.08);
        border-color: rgba(0, 210, 255, 0.25);
    }
    section[data-testid="stSidebar"] .stRadio label p {
        font-size: 0.85rem !important;
        font-weight: 500;
    }

    h1, h2, h3, h4, h5, h6 {
        color: #f8fafc !important;
        font-weight: 700;
        letter-spacing: -0.02em;
    }

    .st-mono {
        font-family: 'JetBrains Mono', 'Cascadia Code', Consolas, monospace;
    }

    /* Top Command Strip */
    .st-cmd-bar {
        background: #081220;
        border: 1px solid #16253b;
        border-radius: 10px;
        padding: 10px 16px;
        margin-bottom: 16px;
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 10px;
    }
    .st-cmd-group {
        display: flex;
        align-items: center;
        flex-wrap: wrap;
        gap: 12px;
        font-size: 0.78rem;
        color: #94a3b8;
    }

    /* Hero Header */
    .brand-header, .st-hero {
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
    .brand-header h1, .st-hero h1 {
        margin: 0;
        font-size: 1.45rem;
        color: #f8fafc !important;
    }
    .brand-header p, .st-hero p {
        margin: 4px 0 0 0;
        font-size: 0.85rem;
        color: #94a3b8;
    }
    .st-kicker {
        font-family: 'JetBrains Mono', Consolas, monospace;
        font-size: 0.70rem;
        font-weight: 600;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: #00d2ff;
        margin-bottom: 4px;
    }

    /* KPI Bento Card */
    .kpi-card {
        background: linear-gradient(145deg, #0b1628 0%, #0f1d33 100%);
        border: 1px solid #1a2b44;
        border-radius: 12px;
        padding: 16px 18px;
        margin-bottom: 10px;
        box-shadow: 0 4px 16px rgba(0, 0, 0, 0.25);
        transition: border-color 0.2s ease, transform 0.2s ease;
    }
    .kpi-card:hover {
        border-color: rgba(0, 210, 255, 0.55);
        transform: translateY(-1px);
    }
    .kpi-head {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 6px;
    }
    .kpi-title {
        font-size: 0.72rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.07em;
        color: #94a3b8;
    }
    .kpi-icon {
        background: rgba(0, 210, 255, 0.1);
        border: 1px solid rgba(0, 210, 255, 0.25);
        border-radius: 8px;
        padding: 3px 7px;
        font-size: 0.82rem;
        color: #00d2ff;
    }
    .kpi-value {
        font-family: 'JetBrains Mono', Consolas, monospace;
        font-size: 1.75rem;
        font-weight: 700;
        color: #f8fafc;
        line-height: 1.15;
        margin-bottom: 5px;
    }
    .kpi-delta {
        font-size: 0.78rem;
        font-weight: 500;
        color: #94a3b8;
    }

    /* Section Header / Bento Card */
    .content-card {
        background: #0b1628;
        border: 1px solid #1a2b44;
        border-radius: 12px;
        padding: 18px 20px;
        margin-bottom: 16px;
        box-shadow: 0 4px 16px rgba(0, 0, 0, 0.22);
    }
    .content-card-title {
        font-size: 1.05rem;
        font-weight: 700;
        color: #f8fafc;
        margin-bottom: 3px;
    }
    .content-card-subtitle {
        font-size: 0.82rem;
        color: #94a3b8;
        margin-bottom: 12px;
    }

    /* Non-Punitive Charter Banner & Multipage Helpers */
    .notice-box, .st-charter {
        padding: 14px 18px;
        border-radius: 10px;
        background: linear-gradient(90deg, rgba(0, 210, 255, 0.09) 0%, rgba(16, 185, 129, 0.05) 100%);
        border: 1px solid rgba(0, 210, 255, 0.35);
        border-left: 3px solid #00d2ff;
        color: #cbd5e1;
        margin-bottom: 18px;
        font-size: 0.86rem;
        line-height: 1.5;
    }
    .warning-box {
        padding: 14px 18px;
        border-radius: 10px;
        background: rgba(245, 158, 11, 0.12);
        border: 1px solid rgba(245, 158, 11, 0.55);
        border-left: 3px solid #f59e0b;
        color: #fde68a;
        margin-bottom: 16px;
        font-size: 0.86rem;
        line-height: 1.45;
    }
    .benchmark-banner {
        padding: 10px 16px;
        border-radius: 8px;
        background: rgba(0, 210, 255, 0.1);
        border: 1px dashed #00d2ff;
        color: #7dd3fc;
        font-size: 0.82rem;
        margin-bottom: 16px;
        font-weight: 600;
    }
    .insight-item {
        padding: 12px 16px;
        border-radius: 8px;
        background: #0c1729;
        border: 1px solid #1a2b44;
        border-left: 3px solid #00d2ff;
        margin-bottom: 10px;
        font-size: 0.86rem;
        color: #cbd5e1;
    }

    /* Status Badges & Pills */
    .badge-live, .st-pill-live {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        background-color: rgba(16, 185, 129, 0.14);
        color: #10b981 !important;
        border: 1px solid rgba(16, 185, 129, 0.55);
        padding: 3px 10px;
        border-radius: 9999px;
        font-family: 'JetBrains Mono', Consolas, monospace;
        font-size: 0.71rem;
        font-weight: 600;
    }
    .badge-simulated, .st-pill-cyan {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        background-color: rgba(0, 210, 255, 0.13);
        color: #00d2ff !important;
        border: 1px solid rgba(0, 210, 255, 0.5);
        padding: 3px 10px;
        border-radius: 9999px;
        font-family: 'JetBrains Mono', Consolas, monospace;
        font-size: 0.71rem;
        font-weight: 600;
    }
    .badge-quarantine, .st-pill-warn {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        background-color: rgba(245, 158, 11, 0.14);
        color: #f59e0b !important;
        border: 1px solid rgba(245, 158, 11, 0.55);
        padding: 3px 10px;
        border-radius: 9999px;
        font-family: 'JetBrains Mono', Consolas, monospace;
        font-size: 0.71rem;
        font-weight: 600;
    }
    .st-pill-danger {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        background-color: rgba(239, 68, 68, 0.14);
        color: #f87171 !important;
        border: 1px solid rgba(239, 68, 68, 0.55);
        padding: 3px 10px;
        border-radius: 9999px;
        font-family: 'JetBrains Mono', Consolas, monospace;
        font-size: 0.71rem;
        font-weight: 600;
    }

    /* Pattern Cards, Schema Matrix Cards, Audit Cards, Quadrants */
    .st-pattern-card, .st-schema-card, .st-quad-card, .st-formula-card {
        background: #0c1729;
        border: 1px solid #1a2b44;
        border-radius: 12px;
        padding: 15px 16px;
        margin-bottom: 12px;
    }
    .st-pattern-card:hover, .st-schema-card:hover {
        border-color: rgba(0, 210, 255, 0.45);
    }
    .st-progress-track {
        width: 100%;
        height: 6px;
        background: #16253b;
        border-radius: 9999px;
        overflow: hidden;
        margin-top: 8px;
    }
    .st-progress-fill {
        height: 100%;
        border-radius: 9999px;
    }

    .st-audit-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 10px;
        padding: 8px 12px;
        background: #101e33;
        border: 1px solid #1a2d48;
        border-radius: 8px;
        margin-bottom: 6px;
        font-size: 0.82rem;
    }

    .st-er-box {
        background: #0e1b30;
        border: 1px solid #1f3554;
        border-radius: 10px;
        padding: 12px 10px;
        text-align: center;
    }

    .sidebar-status-card {
        background: #0b1628;
        border: 1px solid #1a2d48;
        border-radius: 10px;
        padding: 12px 14px;
        margin-top: 12px;
    }

    /* Streamlit native metric & table integration */
    div[data-testid="stMetric"] {
        background: linear-gradient(145deg, #0b1628 0%, #0f1d33 100%);
        border: 1px solid #1a2b44;
        padding: 14px 16px;
        border-radius: 10px;
    }
    [data-testid="stMetricValue"] {
        color: #00d2ff !important;
        font-family: 'JetBrains Mono', Consolas, monospace;
        font-weight: 700;
    }
    [data-testid="stMetricLabel"] {
        color: #94a3b8 !important;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        font-size: 0.74rem !important;
    }
    div[data-testid="stDataFrame"] {
        border: 1px solid #1a2b44;
        border-radius: 10px;
        overflow: hidden;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 6px;
        border-bottom: 1px solid #1a2b44;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: #0b1628;
        border: 1px solid #1a2b44;
        border-radius: 8px 8px 0 0;
        padding: 8px 14px;
        color: #94a3b8;
        font-size: 0.82rem;
        font-weight: 600;
    }
    .stTabs [aria-selected="true"] {
        background-color: #10213a !important;
        border-color: #00d2ff !important;
        color: #00d2ff !important;
    }
</style>
        """,
        unsafe_allow_html=True,
    )


def style_stitch_plotly(
    fig: go.Figure,
    height: int = 320,
    title: Optional[str] = None,
    xaxis_title: Optional[str] = None,
    yaxis_title: Optional[str] = None,
    legend_horizontal: bool = False,
) -> go.Figure:
    """Apply consistent matte Obsidian-Navy Stitch styling to Plotly charts."""
    top_margin = 52 if title else 34
    bottom_margin = 56 if legend_horizontal else 42
    layout_kwargs: Dict[str, Any] = dict(
        font=dict(family="Inter, Segoe UI, sans-serif", size=12, color="#cbd5e1"),
        plot_bgcolor="#0c1729",
        paper_bgcolor="#0c1729",
        margin=dict(t=top_margin, b=bottom_margin, l=48, r=24),
        height=height,
        hoverlabel=dict(
            bgcolor="#081220",
            bordercolor="#00d2ff",
            font_size=12,
            font_family="Inter, Segoe UI, sans-serif",
            font_color="#f8fafc",
        ),
        legend=dict(
            bgcolor="rgba(8,18,32,0.72)",
            bordercolor="#1a2b44",
            borderwidth=1,
            font=dict(size=11, color="#cbd5e1"),
        ),
    )
    if legend_horizontal:
        layout_kwargs["legend"].update(
            orientation="h",
            yanchor="top",
            y=-0.18,
            xanchor="center",
            x=0.5,
        )
    if title:
        layout_kwargs["title"] = dict(
            text=title,
            x=0.01,
            xanchor="left",
            y=0.96,
            font=dict(size=14, color="#f8fafc", family="Inter, Segoe UI, sans-serif"),
        )
    if xaxis_title:
        layout_kwargs["xaxis_title"] = xaxis_title
    if yaxis_title:
        layout_kwargs["yaxis_title"] = yaxis_title

    fig.update_layout(**layout_kwargs)
    fig.update_xaxes(
        showgrid=True,
        gridwidth=1,
        gridcolor="#15243b",
        linecolor="#1e3454",
        zerolinecolor="#1e3454",
        tickfont=dict(size=11, color="#94a3b8"),
        title_font=dict(size=12, color="#cbd5e1"),
        automargin=True,
    )
    fig.update_yaxes(
        showgrid=True,
        gridwidth=1,
        gridcolor="#15243b",
        linecolor="#1e3454",
        zerolinecolor="#1e3454",
        tickfont=dict(size=11, color="#94a3b8"),
        title_font=dict(size=12, color="#cbd5e1"),
        automargin=True,
    )
    return fig


def render_stitch_command_bar(
    source_label: str,
    is_fallback: bool,
    n_candidates: int,
    n_sessions: int,
    n_events: int,
    filter_summary: str = "Full Cohort",
) -> None:
    """Render the top Stitch status command strip showing active real CSV provenance."""
    pill_cls = "st-pill-warn" if is_fallback else "st-pill-live"
    pill_txt = "● FALLBACK_BASELINE_CSV" if is_fallback else "● PROD_CSV_INGESTION"
    st.markdown(
        f'<div class="st-cmd-bar">'
        f'<div class="st-cmd-group">'
        f'<span class="{pill_cls}">{_esc(pill_txt)}</span>'
        f'<span>Active Source: <strong style="color:#f8fafc;">{_esc(source_label)}</strong></span>'
        f'<span class="st-mono" style="color:#00d2ff;">{n_candidates:,} Candidates • {n_sessions:,} Sessions • {n_events:,} Events</span>'
        f'</div>'
        f'<div class="st-cmd-group">'
        f'<span class="st-pill-cyan">Scope: {_esc(filter_summary)}</span>'
        f'<span class="st-pill-live">Human Review Protocol Active</span>'
        f'</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_stitch_hero(
    kicker: str,
    title: str,
    subtitle: str,
    right_badges: Optional[Sequence[tuple[str, str]]] = None,
) -> None:
    """Render a Stitch-styled hero header with optional status badges."""
    badges_html = ""
    if right_badges:
        pills = "".join(f'<span class="{cls}">{_esc(txt)}</span>' for txt, cls in right_badges)
        badges_html = f'<div style="display:flex; gap:8px; flex-wrap:wrap;">{pills}</div>'
    st.markdown(
        f'<div class="st-hero">'
        f'<div>'
        f'<div class="st-kicker">{_esc(kicker)}</div>'
        f'<h1>{_esc(title)}</h1>'
        f'<p>{_esc(subtitle)}</p>'
        f'</div>'
        f'{badges_html}'
        f'</div>',
        unsafe_allow_html=True,
    )


def stitch_kpi_card_html(
    label: str,
    value: str,
    subtext: str,
    icon: str = "📊",
    accent_color: str = "#00d2ff",
) -> str:
    """Return HTML for a compact Stitch KPI bento card."""
    return (
        f'<div class="kpi-card">'
        f'<div class="kpi-head">'
        f'<span class="kpi-title">{_esc(label)}</span>'
        f'<span class="kpi-icon">{_esc(icon)}</span>'
        f'</div>'
        f'<div class="kpi-value" style="color:#f8fafc;">{_esc(value)}</div>'
        f'<div class="kpi-delta" style="color:{accent_color};">{_esc(subtext)}</div>'
        f'</div>'
    )


def render_stitch_charter_banner(
    title: str = "Institutional Non-Punitive Telemetry Protocol",
    badge: str = "ANALYTICAL REVIEW ONLY",
    body: str = (
        "All behavioral flags, outlier indicators, and risk scores are transparent probabilistic signals "
        "for qualified human proctor review. Automated accusations or disqualification are strictly prohibited; "
        "hardware disconnects and missing camera data are isolated as technical uncertainty."
    ),
) -> None:
    """Render the teal-bordered ethical proctoring banner."""
    st.markdown(
        f'<div class="st-charter">'
        f'<div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; margin-bottom:6px;">'
        f'<strong style="color:#f8fafc; font-size:0.92rem;">🛡️ {_esc(title)}</strong>'
        f'<span class="st-pill-live">{_esc(badge)}</span>'
        f'</div>'
        f'<div style="color:#cbd5e1;">{_esc(body)}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_stitch_pattern_cards(patterns: Sequence[Dict[str, Any]]) -> None:
    """Render 4 Stitch pattern summary cards across equal columns."""
    cols = st.columns(len(patterns))
    for col, pat in zip(cols, patterns):
        accent = pat.get("accent", "#00d2ff")
        with col:
            st.markdown(
                f'<div class="st-pattern-card">'
                f'<div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:6px;">'
                f'<span class="st-mono" style="font-size:0.68rem; color:#64748b; text-transform:uppercase;">{_esc(pat["code"])}</span>'
                f'<span style="width:8px; height:8px; border-radius:50%; background:{accent};"></span>'
                f'</div>'
                f'<div style="font-size:0.96rem; font-weight:700; color:#f8fafc; margin-bottom:5px;">{_esc(pat["title"])}</div>'
                f'<div style="font-size:0.78rem; color:#94a3b8; line-height:1.4; min-height:46px;">{_esc(pat["description"])}</div>'
                f'<hr style="border:0; border-top:1px solid #16253b; margin:10px 0 8px 0;">'
                f'<div style="display:flex; justify-content:space-between; align-items:baseline;">'
                f'<div>'
                f'<div style="font-size:0.68rem; color:#64748b; text-transform:uppercase;">Flagged Sessions</div>'
                f'<div class="st-mono" style="font-size:1.25rem; font-weight:700; color:{accent};">{_esc(pat["count"])}</div>'
                f'</div>'
                f'<span class="st-mono" style="font-size:0.70rem; color:#cbd5e1; background:#101e33; border:1px solid #1a2d48; border-radius:6px; padding:3px 7px;">{_esc(pat["rule"])}</span>'
                f'</div>'
                f'</div>',
                unsafe_allow_html=True,
            )


def render_stitch_confusion_quadrants(f_eval: Dict[str, Any]) -> None:
    """Render real 2x2 Quadrant Confusion Matrix cards from evaluate_face_detection_accuracy."""
    cm = f_eval.get("confusion_matrix_df")
    if cm is None or cm.empty:
        st.info("Ground-truth confusion matrix is unavailable.")
        return

    tp = int(cm.loc["Actual Present", "Predicted Present"]) if "Actual Present" in cm.index else 0
    fn = int(cm.loc["Actual Present", "Predicted Absent"]) if "Actual Present" in cm.index else 0
    fp = int(cm.loc["Actual Absent", "Predicted Present"]) if "Actual Absent" in cm.index else 0
    tn = int(cm.loc["Actual Absent", "Predicted Absent"]) if "Actual Absent" in cm.index else 0

    act_pos = max(tp + fn, 1)
    act_neg = max(fp + tn, 1)
    quads = [
        ("TP (True Positive)", "Predicted Present | Actual Present", tp, tp / act_pos * 100, "#10b981", "Confirmed face presence"),
        ("FN (False Negative)", "Predicted Absent | Actual Present", fn, fn / act_pos * 100, "#ef4444", "Missed presence (lighting/angle)"),
        ("FP (False Positive)", "Predicted Present | Actual Absent", fp, fp / act_neg * 100, "#f59e0b", "False presence detection"),
        ("TN (True Negative)", "Predicted Absent | Actual Absent", tn, tn / act_neg * 100, "#00d2ff", "Verified absence / empty station"),
    ]

    r1_c1, r1_c2 = st.columns(2)
    r2_c1, r2_c2 = st.columns(2)
    for target_col, (q_title, q_sub, cnt, rate_pct, color, desc) in zip([r1_c1, r1_c2, r2_c1, r2_c2], quads):
        with target_col:
            st.markdown(
                f'<div class="st-quad-card">'
                f'<div style="display:flex; justify-content:space-between; align-items:center;">'
                f'<span class="st-mono" style="font-size:0.72rem; color:{color}; font-weight:700;">{_esc(q_title)}</span>'
                f'<span class="st-mono" style="font-size:0.68rem; color:#94a3b8;">{rate_pct:.1f}% rate</span>'
                f'</div>'
                f'<div class="st-mono" style="font-size:1.75rem; font-weight:700; color:#f8fafc; margin:6px 0 2px 0;">{cnt}</div>'
                f'<div style="font-size:0.75rem; color:#cbd5e1;">{_esc(desc)}</div>'
                f'<div style="font-size:0.68rem; color:#64748b; margin-top:2px;">{_esc(q_sub)}</div>'
                f'<div class="st-progress-track"><div class="st-progress-fill" style="width:{min(max(rate_pct, 3.0), 100.0):.1f}%; background:{color};"></div></div>'
                f'</div>',
                unsafe_allow_html=True,
            )

    m_cols = st.columns(4)
    f1_val = float(f_eval.get("f1", f_eval.get("f1_score", 0.0)))
    metric_cards = [
        ("Precision", f"{f_eval.get('precision', 0) * 100:.1f}%", "TP / (TP + FP)", "#10b981"),
        ("Recall", f"{f_eval.get('recall', 0) * 100:.1f}%", "TP / (TP + FN)", "#00d2ff"),
        ("Specificity", f"{tn / act_neg * 100:.1f}%", "TN / (TN + FP)", "#38bdf8"),
        ("Balanced F1", f"{f1_val:.3f}", f"Acc: {f_eval.get('accuracy', 0) * 100:.1f}%", "#f59e0b"),
    ]
    for col, (m_name, m_val, m_formula, m_col) in zip(m_cols, metric_cards):
        with col:
            st.markdown(
                f'<div class="st-formula-card" style="padding:10px 12px;">'
                f'<div style="font-size:0.68rem; color:#94a3b8; text-transform:uppercase;">{_esc(m_name)}</div>'
                f'<div class="st-mono" style="font-size:1.15rem; font-weight:700; color:{m_col}; margin:2px 0;">{_esc(m_val)}</div>'
                f'<div class="st-mono" style="font-size:0.66rem; color:#64748b;">{_esc(m_formula)}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )


def render_stitch_schema_harmonization_grid(
    raw_dict: Dict[str, pd.DataFrame],
    audit_dict: Dict[str, Any],
) -> None:
    """Render the 3x2 6-CSV Schema Harmonization Matrix and ER Flow pipeline from live data."""
    cards = [
        ("1. Candidates", "candidates", "candidate_id string trim • department -> candidate_group", "Coherent roster"),
        ("2. Sessions", "sessions", "duration_mins -> duration_seconds (*60) • end_time reconstructed", "Temporal alignment"),
        ("3. Events Telemetry", "events", "timestamp -> event_time • normalized taxonomy & severity 0/1/2", "Event stream"),
        ("4. Scores", "scores", "numeric coercion • bounded [0, 100] integrity validation", "Score integrity"),
        ("5. Risk Assessment", "risk", "Moderate -> Medium tier normalizer • Low/Medium/High", "Risk calibration"),
        ("6. AI Reports", "ai_reports", "summary -> notes • report_status mapped safely", "Metadata sync"),
    ]
    for row_start in (0, 3):
        cols = st.columns(3)
        for col, (title, key, rule_txt, foot) in zip(cols, cards[row_start : row_start + 3]):
            df = raw_dict.get(key, pd.DataFrame())
            n_rows = len(df)
            n_cols = len(df.columns) if not df.empty else 0
            pill_cls = "st-pill-live" if n_rows > 0 else "st-pill-warn"
            pill_txt = f"Synced ({n_rows:,} rows)" if n_rows > 0 else "Empty / Fallback"
            cols_preview = ", ".join(list(df.columns)[:4]) + ("..." if n_cols > 4 else "")
            with col:
                st.markdown(
                    f'<div class="st-schema-card">'
                    f'<div style="display:flex; justify-content:space-between; align-items:center; gap:6px; margin-bottom:6px;">'
                    f'<strong style="color:#f8fafc; font-size:0.9rem;">{_esc(title)}</strong>'
                    f'<span class="{pill_cls}">{_esc(pill_txt)}</span>'
                    f'</div>'
                    f'<div class="st-mono" style="font-size:0.70rem; color:#00d2ff; margin-bottom:6px;">Cols ({n_cols}): {_esc(cols_preview or "N/A")}</div>'
                    f'<div style="font-size:0.77rem; color:#94a3b8; line-height:1.4; min-height:36px;">{_esc(rule_txt)}</div>'
                    f'<div style="font-size:0.70rem; color:#64748b; margin-top:8px;">✓ {_esc(foot)}</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

    orphans = audit_dict.get("orphan_audit", {})
    total_orphans = (
        int(orphans.get("orphan_sessions", 0))
        + int(orphans.get("orphan_events", 0))
        + int(orphans.get("orphan_scores", 0))
    )
    er_nodes = [
        ("Candidates", len(raw_dict.get("candidates", pd.DataFrame())), "PK: candidate_id"),
        ("Sessions", len(raw_dict.get("sessions", pd.DataFrame())), "FK: candidate_id"),
        ("Events", len(raw_dict.get("events", pd.DataFrame())), "FK: session_id"),
        ("Scores", len(raw_dict.get("scores", pd.DataFrame())), "FK: session_id"),
        ("Risk", len(raw_dict.get("risk", pd.DataFrame())), "FK: session_id"),
        ("AI Reports", len(raw_dict.get("ai_reports", pd.DataFrame())), "FK: session_id"),
    ]
    st.markdown(
        f'<div style="display:flex; justify-content:space-between; align-items:center; margin:8px 0 8px 0;">'
        f'<strong style="color:#f8fafc; font-size:0.95rem;">🔗 Referential Integrity Pipeline</strong>'
        f'<span class="{"st-pill-live" if total_orphans == 0 else "st-pill-warn"}">Orphans Detected: {total_orphans}</span>'
        f'</div>',
        unsafe_allow_html=True,
    )
    er_cols = st.columns(len(er_nodes))
    for col, (lbl, cnt, key_lbl) in zip(er_cols, er_nodes):
        with col:
            st.markdown(
                f'<div class="st-er-box">'
                f'<div style="font-size:0.78rem; font-weight:700; color:#f8fafc;">{_esc(lbl)}</div>'
                f'<div class="st-mono" style="font-size:1.1rem; font-weight:700; color:#00d2ff; margin:3px 0;">{cnt:,}</div>'
                f'<div class="st-mono" style="font-size:0.66rem; color:#64748b;">{_esc(key_lbl)}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )


def render_stitch_14pt_audit_matrix(checks_df: pd.DataFrame) -> None:
    """Render the 14-point data quality checklist grouped cleanly into 4 visual category blocks."""
    if checks_df is None or checks_df.empty:
        st.info("No 14-point audit checklist records available.")
        return

    groups = [
        ("GROUP 1 // Schema & Data Types", [0, 1, 2, 3]),
        ("GROUP 2 // Integrity & Completeness", [4, 5, 6, 7]),
        ("GROUP 3 // Behavioral & Telemetry Bounds", [8, 9, 10]),
        ("GROUP 4 // Coverage & Score Boundaries", [11, 12, 13]),
    ]
    rows_list = checks_df.to_dict("records")

    for group_title, indices in groups:
        valid_rows = [rows_list[i] for i in indices if i < len(rows_list)]
        passed_in_group = sum(1 for r in valid_rows if str(r.get("Status", "")).upper() == "PASS")
        rows_html = []
        for r in valid_rows:
            status = str(r.get("Status", "PASS")).upper()
            pill = "st-pill-live" if status == "PASS" else ("st-pill-warn" if status == "WARNING" else "st-pill-danger")
            rows_html.append(
                f'<div class="st-audit-row">'
                f'<div style="color:#f8fafc; font-weight:600; min-width:220px;">{_esc(r.get("Check", ""))}</div>'
                f'<div class="st-mono" style="color:#94a3b8; font-size:0.76rem;">{_esc(r.get("Details", ""))}</div>'
                f'<span class="{pill}">{_esc(status)}</span>'
                f'</div>'
            )
        st.markdown(
            f'<div class="content-card" style="padding:14px 16px; margin-bottom:12px;">'
            f'<div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:10px;">'
            f'<span class="st-mono" style="font-size:0.78rem; font-weight:700; color:#f8fafc;">{_esc(group_title)}</span>'
            f'<span class="st-pill-live">{passed_in_group} / {len(valid_rows)} PASSED</span>'
            f'</div>'
            + "".join(rows_html)
            + "</div>",
            unsafe_allow_html=True,
        )


def render_stitch_dropout_quarantine_card(gt_df: pd.DataFrame, abs_dur: Dict[str, Any]) -> None:
    """Render Ethical Rule 2.1 panel separating technical camera gaps from absence events."""
    unavail_cnt = 0
    low_conf_cnt = 0
    absent_cnt = 0
    absent_mins = 0.0
    if gt_df is not None and not gt_df.empty:
        state_col = gt_df.get("detected_state", pd.Series(dtype=str)).astype(str)
        unavail_cnt = int((state_col == "detection_unavailable").sum())
        absent_cnt = int((state_col == "face_absent").sum())
        if "confidence" in gt_df.columns:
            low_conf_cnt = int((pd.to_numeric(gt_df["confidence"], errors="coerce") < 0.65).sum())
        if "absence_duration_seconds" in gt_df.columns:
            absent_mins = round(
                float(pd.to_numeric(gt_df.loc[state_col == "face_absent", "absence_duration_seconds"], errors="coerce").fillna(0).sum()) / 60.0,
                1,
            )

    mean_abs = float(abs_dur.get("mean_duration_seconds", 0.0)) if abs_dur else 0.0
    st.markdown(
        f'<div class="content-card" style="height:100%;">'
        f'<div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">'
        f'<span class="st-mono" style="font-size:0.72rem; color:#00d2ff; font-weight:700;">🛡️ ETHICAL PROCTORING RULE 2.1</span>'
        f'<span class="st-pill-live">Safe-Guard Active</span>'
        f'</div>'
        f'<div class="content-card-title">Technical Dropout Quarantining</div>'
        f'<div class="content-card-subtitle">Hardware camera drops &amp; low-confidence observations isolated from misconduct flags.</div>'
        f'<div class="st-audit-row" style="border-left:3px solid #ef4444;">'
        f'<div><strong style="color:#f8fafc;">Face Absent Events</strong><br>'
        f'<span style="font-size:0.74rem; color:#94a3b8;">{absent_cnt} checks ({absent_mins:.1f} total mins; avg {mean_abs:.1f}s)</span></div>'
        f'<span class="st-pill-warn">FLAGGED FOR REVIEW</span>'
        f'</div>'
        f'<div class="st-audit-row" style="border-left:3px solid #00d2ff;">'
        f'<div><strong style="color:#f8fafc;">Detection Unavailable / Adverse Lighting</strong><br>'
        f'<span style="font-size:0.74rem; color:#94a3b8;">{unavail_cnt} unavailable frames • {low_conf_cnt} low-confidence (&lt;0.65)</span></div>'
        f'<span class="st-pill-live">0 PENALTY APPLIED</span>'
        f'</div>'
        f'<div class="st-formula-card" style="margin-top:10px; margin-bottom:0; padding:10px 12px;">'
        f'<div style="font-size:0.74rem; color:#cbd5e1;">Technical camera failures (`detection_unavailable`) are never treated as intentional departure and always preserve non-punitive review status.</div>'
        f'</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_stitch_session_forensics_drawer(
    sessions_df: pd.DataFrame,
    events_df: pd.DataFrame,
    scores_df: pd.DataFrame,
    risk_df: pd.DataFrame,
    candidates_df: pd.DataFrame,
    candidate_session_ids: Optional[Sequence[str]] = None,
    key_prefix: str = "forensics",
) -> None:
    """Render an interactive Stitch-styled Session Forensics Drawer driven by real CSV records."""
    if sessions_df is None or sessions_df.empty:
        st.info("No sessions available for forensic inspection.")
        return

    avail_ids = (
        [str(x) for x in candidate_session_ids]
        if candidate_session_ids
        else sessions_df["session_id"].astype(str).tolist()
    )
    if not avail_ids:
        st.info("No matching sessions for inspection.")
        return

    st.markdown(
        '<div class="content-card" style="padding:14px 18px; margin-top:8px;">'
        '<div class="st-kicker">SESSION FORENSICS DRAWER</div>'
        '<div class="content-card-title">Single-Session Telemetry &amp; Chronological Audit Log</div>'
        '<div class="content-card-subtitle">Select any session to review real candidate metadata, score indicators, and chronological events (human verification required).</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    sel_sid = st.selectbox("Inspect Session ID:", avail_ids[:150], key=f"{key_prefix}_sid_select")
    s_row = sessions_df[sessions_df["session_id"].astype(str) == str(sel_sid)].head(1)
    if s_row.empty:
        return
    s_info = s_row.iloc[0]
    cid = str(s_info.get("candidate_id", "Unknown"))

    c_row = candidates_df[candidates_df["candidate_id"].astype(str) == cid].head(1) if candidates_df is not None and not candidates_df.empty else pd.DataFrame()
    sc_row = scores_df[scores_df["session_id"].astype(str) == str(sel_sid)].head(1) if scores_df is not None and not scores_df.empty else pd.DataFrame()
    rk_row = risk_df[risk_df["session_id"].astype(str) == str(sel_sid)].head(1) if risk_df is not None and not risk_df.empty else pd.DataFrame()

    cand_label = str(c_row.iloc[0].get("name", cid)) if not c_row.empty else cid
    cohort = str(c_row.iloc[0].get("candidate_group", c_row.iloc[0].get("department", "Unassigned"))) if not c_row.empty else "Unassigned"
    score_val = f"{float(sc_row.iloc[0]['integrity_score']):.1f}" if not sc_row.empty and "integrity_score" in sc_row.columns and pd.notna(sc_row.iloc[0]["integrity_score"]) else "N/A"
    risk_val = str(rk_row.iloc[0].get("risk_level", "Unassigned")) if not rk_row.empty else "Unassigned"
    dur_val = float(pd.to_numeric(s_info.get("duration_minutes", pd.to_numeric(s_info.get("duration_seconds", 0), errors="coerce") / 60.0), errors="coerce") or 0.0)
    status_val = str(s_info.get("status", "unknown"))

    risk_pill = "st-pill-danger" if risk_val == "High" else ("st-pill-warn" if risk_val == "Medium" else "st-pill-live")
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.markdown(stitch_kpi_card_html("Candidate", cand_label, f"ID: {cid} • {cohort}", "👤", "#00d2ff"), unsafe_allow_html=True)
    with m2:
        st.markdown(stitch_kpi_card_html("Exam Session", str(sel_sid), f"{s_info.get('exam_id', 'N/A')} • {status_val}", "📝", "#38bdf8"), unsafe_allow_html=True)
    with m3:
        st.markdown(stitch_kpi_card_html("Integrity Score", score_val, f"Duration: {dur_val:.1f} min", "🎯", "#10b981"), unsafe_allow_html=True)
    with m4:
        st.markdown(
            f'<div class="kpi-card">'
            f'<div class="kpi-head"><span class="kpi-title">Evaluated Tier</span><span class="kpi-icon">⚖️</span></div>'
            f'<div style="margin:6px 0;"><span class="{risk_pill}">{_esc(risk_val)}</span></div>'
            f'<div class="kpi-delta" style="color:#94a3b8;">Human proctor sign-off required</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    if events_df is not None and not events_df.empty and "session_id" in events_df.columns:
        ev_sub = events_df[events_df["session_id"].astype(str) == str(sel_sid)].copy()
        t_col = "event_time" if "event_time" in ev_sub.columns else ("timestamp" if "timestamp" in ev_sub.columns else None)
        if t_col:
            ev_sub = ev_sub.sort_values(t_col)
        show_cols = [c for c in ["event_id", t_col, "event_type", "event_type_raw", "severity", "confidence", "duration_seconds", "out_of_order"] if c and c in ev_sub.columns]
        st.markdown(f"**Chronological Event Timeline (`{len(ev_sub)}` events for `{sel_sid}`)**")
        st.dataframe(ev_sub[show_cols].head(200), width="stretch", hide_index=True, height=240)
    else:
        st.info(f"No telemetry events recorded for session `{sel_sid}`.")


def render_stitch_gof_charts(events_df: pd.DataFrame) -> Dict[str, Any]:
    """Render Stitch Goodness-of-Fit Observed vs Expected Bars & Standardized Residuals."""
    chi_res = validate_event_distributions(events_df)
    dist_df = chi_res.get("distribution_table", pd.DataFrame())
    c_left, c_right = st.columns([1.35, 1])

    with c_left:
        st.markdown(
            '<div class="content-card" style="padding:14px 16px; margin-bottom:8px;">'
            '<div class="content-card-title">Goodness-of-Fit Distribution: Observed vs. Expected</div>'
            f'<div class="content-card-subtitle">Pearson Chi-Square chi2={chi_res.get("chi2_statistic", 0)}, df={chi_res.get("degrees_of_freedom", 0)}, p={chi_res.get("p_value", 1)}</div>'
            '</div>',
            unsafe_allow_html=True,
        )
        if dist_df is not None and not dist_df.empty:
            melted = dist_df.melt(
                id_vars=["event_type"],
                value_vars=["observed_count", "expected_count"],
                var_name="Series",
                value_name="Count",
            )
            melted["Series"] = melted["Series"].map({"observed_count": "Observed", "expected_count": "Expected"})
            fig_gof = px.bar(
                melted,
                y="event_type",
                x="Count",
                color="Series",
                orientation="h",
                barmode="group",
                color_discrete_map={"Observed": "#00d2ff", "Expected": "#475569"},
                labels={"event_type": "Event Category", "Count": "Event Count"},
            )
            fig_gof.update_traces(hovertemplate="<b>%{y}</b><br>%{fullData.name}: %{x:,.1f}<extra></extra>")
            style_stitch_plotly(
                fig_gof,
                height=290,
                xaxis_title="Event Count",
                yaxis_title="Event Category",
                legend_horizontal=True,
            )
            st.plotly_chart(fig_gof, width="stretch")
        else:
            st.info("No event distribution records available.")

    with c_right:
        st.markdown(
            '<div class="content-card" style="padding:14px 16px; margin-bottom:8px;">'
            '<div class="content-card-title">Standardized Residuals (z)</div>'
            '<div class="content-card-subtitle">(Observed - Expected) / sqrt(Expected) across categories</div>'
            '</div>',
            unsafe_allow_html=True,
        )
        if dist_df is not None and not dist_df.empty:
            res_df = dist_df.copy()
            exp_safe = pd.to_numeric(res_df["expected_count"], errors="coerce").replace(0, np.nan)
            res_df["std_residual"] = (pd.to_numeric(res_df["residual"], errors="coerce") / np.sqrt(exp_safe)).fillna(0).round(2)
            res_df["direction"] = np.where(res_df["std_residual"] >= 0, "Above Expected", "Below Expected")
            fig_res = px.bar(
                res_df,
                y="event_type",
                x="std_residual",
                color="direction",
                orientation="h",
                color_discrete_map={"Above Expected": "#10b981", "Below Expected": "#ef4444"},
                labels={"event_type": "Event Category", "std_residual": "Standardized Residual (z)"},
            )
            fig_res.update_traces(hovertemplate="<b>%{y}</b><br>Standardized Residual: %{x:.2f}<extra></extra>")
            fig_res.add_vline(x=0, line_color="#64748b")
            style_stitch_plotly(
                fig_res,
                height=290,
                xaxis_title="Standardized Residual (z)",
                yaxis_title="Event Category",
                legend_horizontal=True,
            )
            st.plotly_chart(fig_res, width="stretch")
        else:
            st.info("No residuals available for current event selection.")
    return chi_res


def render_stitch_outlier_workbench(
    sessions: pd.DataFrame,
    events: pd.DataFrame,
    scores: pd.DataFrame,
    candidates: pd.DataFrame,
    risk: pd.DataFrame,
    key_prefix: str = "outlier_wb",
) -> None:
    """Render Outlier Analysis Box Plots, Feature Counts, Dual-Method Scatter, and Forensics Drawer."""
    from src.chart_builders import compute_outlier_analysis_bundle

    t0 = time.perf_counter()
    features = ["duration_minutes", "total_event_count", "suspicious_activity_count"]
    out_bundle = compute_outlier_analysis_bundle(sessions, events, scores, core_features=features)
    z_df = out_bundle["z_df"]
    bounds = out_bundle["bounds"]
    z_stats = out_bundle["z_stats"]
    explanations = explain_outliers(z_df, features, bounds, z_stats) if not z_df.empty else pd.DataFrame()
    latency_s = time.perf_counter() - t0

    iqr_cnt = out_bundle["iqr_total_sessions"]
    z_cnt = out_bundle["z_total_sessions"]
    both_cnt = out_bundle["consensus_total_sessions"]

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(stitch_kpi_card_html("Analyzed Sessions", f"{len(z_df):,}", "Feature Matrix Built", "🧮", "#00d2ff"), unsafe_allow_html=True)
    with k2:
        st.markdown(stitch_kpi_card_html("IQR Outliers", str(iqr_cnt), "Tukey Fences (1.5x IQR)", "📦", "#f59e0b"), unsafe_allow_html=True)
    with k3:
        st.markdown(stitch_kpi_card_html("Z-Score Outliers", str(z_cnt), "Parametric Cutoff (|Z| > 2.5)", "📐", "#ef4444"), unsafe_allow_html=True)
    with k4:
        st.markdown(stitch_kpi_card_html("Consensus Outliers", str(both_cnt), f"Computed in {latency_s:.3f}s", "⚡", "#10b981"), unsafe_allow_html=True)

    # Chart 10: Multi-feature Box Plot + Outlier Count by Numerical Feature
    ob_left, ob_right = st.columns([1.35, 1])
    with ob_left:
        if out_bundle["box_fig"] is not None:
            st.plotly_chart(out_bundle["box_fig"], width="stretch")
        else:
            st.info("No numerical feature records available for outlier box plots under current filters.")
    with ob_right:
        if out_bundle["count_fig"] is not None:
            st.plotly_chart(out_bundle["count_fig"], width="stretch")
        else:
            st.info("No numerical feature outlier counts available under current filters.")

    c_left, c_right = st.columns([1.45, 1])
    with c_left:
        st.markdown(
            '<div class="content-card" style="padding:14px 16px; margin-bottom:8px;">'
            '<div class="content-card-title">Dual-Method Outlier Distribution: IQR vs. Z-Score</div>'
            '<div class="content-card-subtitle">Session total event volume vs. non-normal event volume colored by outlier consensus</div>'
            '</div>',
            unsafe_allow_html=True,
        )
        if not z_df.empty:
            plot_df = z_df.copy()
            iqr_flag = plot_df.get("iqr_is_outlier", pd.Series(False, index=plot_df.index)).astype(bool)
            z_flag = plot_df.get("zscore_is_outlier", pd.Series(False, index=plot_df.index)).astype(bool)
            plot_df["Outlier Class"] = np.select(
                [iqr_flag & z_flag, iqr_flag | z_flag],
                ["Consensus Outlier (IQR + Z)", "Single-Method Flag (Borderline)"],
                default="Normal Baseline",
            )
            fig_scat = px.scatter(
                plot_df,
                x="total_event_count",
                y="suspicious_activity_count",
                color="Outlier Class",
                hover_data=[c for c in ["session_id", "candidate_id", "duration_minutes", "integrity_score"] if c in plot_df.columns],
                color_discrete_map={
                    "Normal Baseline": "#00d2ff",
                    "Single-Method Flag (Borderline)": "#f59e0b",
                    "Consensus Outlier (IQR + Z)": "#ef4444",
                },
                labels={
                    "total_event_count": "Total Events",
                    "suspicious_activity_count": "Non-Normal / Flag Events",
                },
            )
            fig_scat.update_traces(marker=dict(size=9, opacity=0.88, line=dict(width=1, color="#060e1a")))
            style_stitch_plotly(
                fig_scat,
                height=300,
                xaxis_title="Total Monitoring Events",
                yaxis_title="Non-Normal Event Count",
                legend_horizontal=True,
            )
            st.plotly_chart(fig_scat, width="stretch")
        else:
            st.info("No sessions match active filters for Dual-Method Outlier scatter.")

        f1, f2 = st.columns(2)
        with f1:
            st.markdown(
                '<div class="st-formula-card">'
                '<div class="st-mono" style="font-size:0.75rem; color:#00d2ff; font-weight:700;">IQR // Tukey Boxplot Fences</div>'
                '<div class="st-mono" style="font-size:0.72rem; color:#cbd5e1; margin:4px 0;">[Q1 - 1.5*IQR, Q3 + 1.5*IQR]</div>'
                '<div style="font-size:0.75rem; color:#94a3b8;">Non-parametric fences robust against heavy-tailed telemetry distributions.</div>'
                '</div>',
                unsafe_allow_html=True,
            )
        with f2:
            st.markdown(
                '<div class="st-formula-card">'
                '<div class="st-mono" style="font-size:0.75rem; color:#f59e0b; font-weight:700;">Z // Standard Deviation Score</div>'
                '<div class="st-mono" style="font-size:0.72rem; color:#cbd5e1; margin:4px 0;">Z = (X - mu) / sigma | Trigger: |Z| &gt; 2.5</div>'
                '<div style="font-size:0.75rem; color:#94a3b8;">Parametric deviation screen highlighting extreme cohort departures for review.</div>'
                '</div>',
                unsafe_allow_html=True,
            )

    with c_right:
        st.markdown(
            '<div class="content-card" style="padding:14px 16px; margin-bottom:8px;">'
            '<div class="content-card-title">Numerical Feature Outlier Summary &amp; Fences</div>'
            '<div class="content-card-subtitle">Observed IQR fences, Z-score moments, and outlier counts by numerical feature</div>'
            '</div>',
            unsafe_allow_html=True,
        )
        if not out_bundle["summary_df"].empty:
            st.dataframe(out_bundle["summary_df"], width="stretch", hide_index=True, height=200)
        st.markdown(
            f'<div class="st-formula-card" style="margin-top:8px;">'
            f'<div style="display:flex; justify-content:space-between; align-items:center;">'
            f'<span class="st-mono" style="font-size:0.74rem; color:#10b981;">Vectorized Matrix Eval</span>'
            f'<span class="st-pill-live">{latency_s * 1000:.1f} ms</span>'
            f'</div>'
            f'<div style="font-size:0.76rem; color:#94a3b8; margin-top:6px;">Analyzed {len(events):,} events across {len(z_df):,} sessions in a single vectorized pass without row-by-row iterrows().</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    st.markdown("**Flagged Outliers with Plain-Language Explanations**")
    if not explanations.empty:
        st.dataframe(explanations.head(200), width="stretch", hide_index=True, height=250)
        flagged_sids = explanations["session_id"].astype(str).tolist() if "session_id" in explanations.columns else None
    else:
        st.info("No sessions exceeded Tukey IQR or Z-Score outlier thresholds under the active filter.")
        flagged_sids = None

    render_stitch_session_forensics_drawer(
        sessions_df=sessions,
        events_df=events,
        scores_df=scores,
        risk_df=risk,
        candidates_df=candidates,
        candidate_session_ids=flagged_sids,
        key_prefix=key_prefix,
    )
