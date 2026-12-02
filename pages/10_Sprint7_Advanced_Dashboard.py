"""
Page 10: Sprint 7 – Advanced Data Science, ML & System Integration Dashboard
Smart Exam Monitoring & Integrity Analytics Platform — Team 4
"""

import sys
from pathlib import Path
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.data_loader import get_session_platform_data
from src.ui import inject_sprint7_theme_css, render_sprint7_dashboard

st.set_page_config(
    page_title="Sprint 7 Advanced Analytics | ExamGuard AI",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_sprint7_theme_css()

try:
    raw_dict, pipeline_dict, audit_dict = get_session_platform_data(st.session_state)
except Exception as err:
    st.error(f"Error loading platform datasets: {err}")
    st.stop()

render_sprint7_dashboard(
    raw_dict=raw_dict,
    pipeline_dict=pipeline_dict,
    audit_dict=audit_dict,
    key_prefix="s7_page",
)

