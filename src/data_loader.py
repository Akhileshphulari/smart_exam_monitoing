"""
Module 1: Dataset Management
Team 4: Smart Exam Monitoring & Integrity Analytics Platform
Handles loading, profiling, summary statistics, validation, and integration of all CSV datasets.
Supports local directory files, external production datasets, and custom user uploads.
"""

from pathlib import Path
from typing import Dict, Union, Tuple, Optional, Any
import pandas as pd
import numpy as np

from src.data_integration import get_integrated_datasets


def _load_and_run_pipeline(source_path_str: Optional[str] = None) -> Tuple[Dict[str, pd.DataFrame], Dict[str, Any], Dict[str, Any]]:
    """Uncached loader + preprocessing pipeline worker."""
    from src.preprocessing import run_pipeline
    raw_datasets, audit_report = get_integrated_datasets(source_dir=source_path_str, force_reload=False)
    pipeline_results = run_pipeline(raw_datasets)
    return raw_datasets, pipeline_results, audit_report


_ST_CACHED_LOADER = None


def get_cached_platform_data(source_dir: Optional[Union[str, Path]] = None) -> Tuple[Dict[str, pd.DataFrame], Dict[str, Any], Dict[str, Any]]:
    """
    Shared cached dataset + pipeline loader across app.py and all Streamlit pages.
    Falls back cleanly when called outside a running Streamlit ScriptRunContext.
    """
    global _ST_CACHED_LOADER
    source_str = str(source_dir) if source_dir else None
    try:
        import streamlit as st
        from streamlit.runtime.scriptrunner import get_script_run_ctx
        if get_script_run_ctx() is not None:
            if _ST_CACHED_LOADER is None:
                @st.cache_data(ttl=600, show_spinner=False)
                def _cached_loader(path_key: Optional[str]):
                    return _load_and_run_pipeline(path_key)

                _ST_CACHED_LOADER = _cached_loader
            return _ST_CACHED_LOADER(source_str)
    except Exception:
        pass
    return _load_and_run_pipeline(source_str)


def get_session_platform_data(session_state: Any, source_dir: Optional[Union[str, Path]] = None) -> Tuple[Dict[str, pd.DataFrame], Dict[str, Any], Dict[str, Any]]:
    """
    Returns (raw_data, pipeline_data, audit_data) from session_state when already
    populated for the requested source, or loads via shared @st.cache_data once.
    """
    target_key = "__uploaded__" if session_state.get("using_uploaded_csvs") else (str(source_dir) if source_dir else "__default__")
    has_cached_state = (
        "pipeline_data" in session_state
        and "raw_data" in session_state
        and "audit_data" in session_state
        and (session_state.get("loaded_source_key") == target_key or source_dir is None)
    )
    if has_cached_state:
        return session_state["raw_data"], session_state["pipeline_data"], session_state["audit_data"]

    raw_dict, pipeline_dict, audit_dict = get_cached_platform_data(source_dir=source_dir)
    session_state["raw_data"] = raw_dict
    session_state["pipeline_data"] = pipeline_dict
    session_state["audit_data"] = audit_dict
    session_state["loaded_source_key"] = target_key
    return raw_dict, pipeline_dict, audit_dict


def get_dataset_summary(df: pd.DataFrame, dataset_name: str = "Dataset") -> Dict:
    """
    Generate dataset summary metrics:
    - rows and columns
    - numerical and categorical columns
    - missing values (count and percentage)
    - duplicate records count
    """
    if df.empty:
        return {
            "name": dataset_name,
            "rows": 0,
            "columns": 0,
            "numerical_cols": [],
            "categorical_cols": [],
            "total_missing": 0,
            "missing_pct": 0.0,
            "duplicate_rows": 0,
            "memory_usage_kb": 0.0
        }
        
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()
    
    total_cells = df.shape[0] * df.shape[1]
    missing_cells = int(df.isna().sum().sum())
    missing_pct = round((missing_cells / total_cells * 100), 2) if total_cells > 0 else 0.0
    duplicate_count = int(df.duplicated().sum())
    memory_kb = round(df.memory_usage(deep=True).sum() / 1024, 2)
    
    return {
        "name": dataset_name,
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "numerical_cols": num_cols,
        "categorical_cols": cat_cols,
        "total_missing": missing_cells,
        "missing_pct": missing_pct,
        "duplicate_rows": duplicate_count,
        "memory_usage_kb": memory_kb
    }


def get_column_profiles(df: pd.DataFrame) -> pd.DataFrame:
    """
    Return comprehensive profiling table for every column in the dataset:
    - Data Type
    - Non-Null Count
    - Missing Count & Missing %
    - Unique Count
    - Sample Values
    """
    if df.empty:
        return pd.DataFrame()
        
    profiles = []
    total_rows = len(df)
    
    for col in df.columns:
        series = df[col]
        dtype = str(series.dtype)
        missing = int(series.isna().sum())
        missing_pct = round(missing / total_rows * 100, 2) if total_rows > 0 else 0.0
        unique_cnt = int(series.nunique(dropna=True))
        
        # Grab up to 3 non-null sample values
        samples = series.dropna().unique()[:3]
        samples_str = ", ".join([str(s) for s in samples]) if len(samples) > 0 else "None"
        
        profiles.append({
            "Column Name": col,
            "Data Type": dtype,
            "Type Category": "Numerical" if pd.api.types.is_numeric_dtype(series) else "Categorical/Text",
            "Non-Null Count": total_rows - missing,
            "Missing Count": missing,
            "Missing %": f"{missing_pct}%",
            "Unique Values": unique_cnt,
            "Sample Preview": samples_str
        })
        
    return pd.DataFrame(profiles)


def validate_uploaded_csv(uploaded_file) -> Tuple[bool, Union[pd.DataFrame, str]]:
    """
    Validates user uploaded CSV file.
    Returns (success_flag, DataFrame_or_error_message).
    """
    try:
        df = pd.read_csv(uploaded_file)
        if df.empty:
            return False, "Uploaded CSV file is empty."
        return True, df
    except Exception as e:
        return False, f"Failed to parse CSV file: {str(e)}"
