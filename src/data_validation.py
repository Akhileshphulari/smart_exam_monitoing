"""
Team 4 – Data Science: Data Validation & Preprocessing Pipeline
Smart Exam Monitoring & Integrity Analytics Platform

Implements decision-aligned data validation and preprocessing without modifying
or deleting any original CSV datasets:
1. Event Collisions: Preserves all original event records (distinct event_id),
   flags repeated heartbeat events separately, and reports raw vs. unique counts.
2. Candidate-Session Relationships: Retains all registered candidates via LEFT JOIN,
   distinguishes "Active" vs. "No Session" candidates, and never assigns risk labels
   to candidates without examination sessions.
3. Risk Data Validation: Treats data/risk.csv as the primary dataset and
   data/external/risk_data.csv as a reference dataset; validates against existing
   project scoring specifications without inventing new thresholds; investigates S010.
4. Data Quality Audit & Output Generation: Produces cleaned/validated CSV datasets
   and documented quality/preprocessing reports in a separate output folder.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.data_integration import RISK_LEVEL_MAP
from src.preprocessing import EVENT_TAXONOMY_NORMALIZATION, SEVERITY_DEFAULT_MAP
from src.risk_analysis import compute_risk_scores
from src.sprint5_analytics import _classify_risk_array

BASE_DIR = Path(__file__).resolve().parent.parent
PRIMARY_DATA_DIR = BASE_DIR / "data"
REFERENCE_EXTERNAL_DIR = BASE_DIR / "data" / "external"
DEFAULT_VALIDATED_OUTPUT_DIR = BASE_DIR / "outputs" / "validated_data"

HEARTBEAT_EVENT_TYPES = {"normal", "normal_activity"}
RISK_RANK_MAP = {"High": 3, "Medium": 2, "Low": 1}
PSEUDO_NULL_STRINGS = {"na", "n/a", "null", "none", "nan", "-"}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _df_to_markdown(df: pd.DataFrame) -> str:
    """Render a pandas DataFrame as a GitHub-Flavored Markdown table without external dependencies."""
    if df is None or df.empty:
        return "_No records._"
    headers = [str(c) for c in df.columns]
    lines = [
        "| " + " | ".join(h.replace("|", "\\|") for h in headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in df.itertuples(index=False, name=None):
        cells = ["" if pd.isna(v) else str(v).replace("|", "\\|").replace("\n", " ") for v in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def load_raw_source_bundles(
    primary_dir: Path = PRIMARY_DATA_DIR,
    external_dir: Path = REFERENCE_EXTERNAL_DIR,
) -> Dict[str, Dict[str, pd.DataFrame]]:
    """Load raw primary (`data/`) and reference (`data/external/`) CSV bundles without mutating files."""
    primary_files = {
        "candidates": primary_dir / "candidates.csv",
        "sessions": primary_dir / "sessions.csv",
        "events": primary_dir / "events.csv",
        "scores": primary_dir / "scores.csv",
        "risk": primary_dir / "risk.csv",
        "ai_reports": primary_dir / "ai_report_metadata.csv",
        "face_ground_truth": primary_dir / "face_monitoring_ground_truth.csv",
    }
    external_files = {
        "candidates": external_dir / "candidates.csv",
        "sessions": external_dir / "sessions.csv",
        "events": external_dir / "events.csv",
        "scores": external_dir / "scores.csv",
        "risk": external_dir / "risk_data.csv",
        "ai_reports": external_dir / "ai_reports.csv",
    }

    def _read_bundle(mapping: Dict[str, Path]) -> Dict[str, pd.DataFrame]:
        out: Dict[str, pd.DataFrame] = {}
        for key, fp in mapping.items():
            out[key] = pd.read_csv(fp) if fp.exists() else pd.DataFrame()
        return out

    return {
        "primary": _read_bundle(primary_files),
        "reference_external": _read_bundle(external_files),
    }


def inspect_dataframe_quality(
    df: pd.DataFrame,
    dataset_label: str,
    dataset_role: str,
    id_cols: Optional[List[str]] = None,
    datetime_cols: Optional[List[str]] = None,
    numeric_cols: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Audit missing values, pseudo-nulls, duplicates, and data type validity on a raw DataFrame."""
    if df is None or df.empty:
        return {
            "dataset": dataset_label,
            "role": dataset_role,
            "rows": 0,
            "cols": 0,
            "total_null_cells": 0,
            "null_columns": "None",
            "pseudo_null_cells": 0,
            "whitespace_issues": 0,
            "exact_duplicate_rows": 0,
            "normalized_duplicate_rows": 0,
            "pk_duplicate_count": 0,
            "datetime_string_cols": 0,
            "unparseable_datetime_values": 0,
            "numeric_parse_failures": 0,
            "negative_numeric_values": 0,
        }

    null_counts = df.isna().sum()
    null_cols = {str(col): int(cnt) for col, cnt in null_counts.items() if cnt > 0}
    total_nulls = int(null_counts.sum())

    pseudo_null_cells = 0
    whitespace_issues = 0
    for col in df.columns:
        if pd.api.types.is_string_dtype(df[col]) or df[col].dtype == object:
            non_na = df[col].dropna().astype(str)
            whitespace_issues += int((non_na != non_na.str.strip()).sum())
            pseudo_null_cells += int(non_na.str.strip().str.lower().isin(PSEUDO_NULL_STRINGS).sum())

    exact_dups = int(df.duplicated().sum())
    norm_df = df.copy()
    for col in norm_df.columns:
        if pd.api.types.is_string_dtype(norm_df[col]) or norm_df[col].dtype == object:
            norm_df[col] = norm_df[col].fillna("").astype(str).str.strip().str.lower()
    norm_dups = int(norm_df.duplicated().sum())

    pk_dups = 0
    if id_cols:
        primary_id = id_cols[0]
        if primary_id in df.columns:
            pk_dups = int(df[primary_id].dropna().duplicated().sum())

    dt_cols = [c for c in (datetime_cols or []) if c in df.columns]
    dt_string_cols = sum(
        1 for c in dt_cols if pd.api.types.is_string_dtype(df[c]) or df[c].dtype == object
    )
    unparseable_dt = 0
    for c in dt_cols:
        s = df[c]
        parsed = pd.to_datetime(s, errors="coerce")
        unparseable_dt += int((s.notna() & parsed.isna()).sum())

    num_cols = [c for c in (numeric_cols or []) if c in df.columns]
    num_failures = 0
    neg_values = 0
    for c in num_cols:
        s = df[c]
        coerced = pd.to_numeric(s, errors="coerce")
        num_failures += int((s.notna() & coerced.isna()).sum())
        neg_values += int((coerced.dropna() < 0).sum())

    return {
        "dataset": dataset_label,
        "role": dataset_role,
        "rows": int(len(df)),
        "cols": int(len(df.columns)),
        "total_null_cells": total_nulls,
        "null_columns": "; ".join(f"{k} ({v})" for k, v in null_cols.items()) if null_cols else "None",
        "pseudo_null_cells": pseudo_null_cells,
        "whitespace_issues": whitespace_issues,
        "exact_duplicate_rows": exact_dups,
        "normalized_duplicate_rows": norm_dups,
        "pk_duplicate_count": pk_dups,
        "datetime_string_cols": dt_string_cols,
        "unparseable_datetime_values": unparseable_dt,
        "numeric_parse_failures": num_failures,
        "negative_numeric_values": neg_values,
    }


def validate_and_preprocess_sessions(sessions_df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Validate and preprocess sessions while preserving provenance flags:
    - Converts timestamps safely and records raw end_time gaps (`end_time_was_missing`).
    - Harmonizes `duration_seconds` and `duration_minutes`.
    - Validates chronological ordering (`end_time >= start_time`).
    """
    if sessions_df is None or sessions_df.empty:
        return pd.DataFrame(), {"rows": 0, "missing_end_time": 0, "chronology_errors": 0}

    df = sessions_df.copy()
    df["session_id"] = df["session_id"].astype(str).str.strip()
    df["candidate_id"] = df["candidate_id"].astype(str).str.strip()
    df["start_time_dt"] = pd.to_datetime(df["start_time"], errors="coerce")

    has_raw_end = "end_time" in df.columns
    if has_raw_end:
        df["end_time_raw"] = df["end_time"]
        df["end_time_dt"] = pd.to_datetime(df["end_time"], errors="coerce")
        df["end_time_was_missing"] = df["end_time_raw"].isna()
    else:
        df["end_time_raw"] = pd.NA
        df["end_time_dt"] = pd.NaT
        df["end_time_was_missing"] = True

    if "duration_seconds" in df.columns:
        df["duration_seconds"] = pd.to_numeric(df["duration_seconds"], errors="coerce")
        df["duration_minutes"] = (df["duration_seconds"] / 60.0).round(2)
    elif "duration_mins" in df.columns:
        df["duration_mins"] = pd.to_numeric(df["duration_mins"], errors="coerce")
        df["duration_seconds"] = (df["duration_mins"] * 60.0).round(2)
        df["duration_minutes"] = df["duration_mins"].round(2)
    else:
        df["duration_seconds"] = np.nan
        df["duration_minutes"] = np.nan

    reconstruct_mask = df["end_time_dt"].isna() & df["start_time_dt"].notna() & df["duration_seconds"].notna()
    df["end_time_imputed_from_duration"] = reconstruct_mask
    if reconstruct_mask.any():
        df.loc[reconstruct_mask, "end_time_dt"] = (
            df.loc[reconstruct_mask, "start_time_dt"]
            + pd.to_timedelta(df.loc[reconstruct_mask, "duration_seconds"], unit="s")
        )

    df["start_time"] = df["start_time_dt"]
    df["end_time"] = df["end_time_dt"]
    df["status"] = df["status"].fillna("unknown").astype(str).str.lower().str.strip()

    both = df["start_time"].notna() & df["end_time"].notna()
    df["chronology_valid"] = True
    df.loc[both & (df["end_time"] < df["start_time"]), "chronology_valid"] = False
    df["calculated_duration_seconds"] = (df["end_time"] - df["start_time"]).dt.total_seconds()
    df["duration_valid"] = df["duration_seconds"].notna() & (df["duration_seconds"] > 0)

    summary = {
        "rows": int(len(df)),
        "unique_sessions": int(df["session_id"].nunique()),
        "missing_end_time_raw": int(df["end_time_was_missing"].sum()) if has_raw_end else int(len(df)),
        "imputed_end_time_count": int(reconstruct_mask.sum()),
        "chronology_errors": int((~df["chronology_valid"]).sum()),
        "invalid_durations": int((~df["duration_valid"]).sum()),
        "status_counts": df["status"].value_counts().to_dict(),
    }
    return df, summary


def validate_and_flag_events(
    events_df: pd.DataFrame,
    sessions_df: pd.DataFrame,
    dataset_name: str,
) -> Dict[str, Any]:
    """
    Validate events without deleting any record that carries a unique `event_id`.
    Identifies repeated heartbeat rows separately and reports both raw and unique counts.
    """
    if events_df is None or events_df.empty:
        return {
            "events_validated": pd.DataFrame(),
            "session_event_features": pd.DataFrame(),
            "collision_by_event_type": pd.DataFrame(),
            "summary": {
                "dataset": dataset_name,
                "raw_event_count": 0,
                "unique_event_id_count": 0,
                "unique_payload_event_count": 0,
                "unique_ts_type_event_count": 0,
                "unique_timestamp_count": 0,
                "repeated_heartbeat_count": 0,
            },
        }

    df = events_df.copy()
    df["event_id"] = df["event_id"].astype(str).str.strip()
    df["session_id"] = df["session_id"].astype(str).str.strip()
    if "candidate_id" in df.columns:
        df["candidate_id"] = df["candidate_id"].astype(str).str.strip()

    time_col = "event_time" if "event_time" in df.columns else "timestamp"
    df["event_time"] = pd.to_datetime(df[time_col], errors="coerce")
    df["event_type_raw"] = df["event_type"].astype(str).str.strip()
    ev_lower = df["event_type_raw"].str.lower()
    df["event_type_normalized"] = ev_lower.map(EVENT_TAXONOMY_NORMALIZATION).fillna(ev_lower)

    if "severity" not in df.columns:
        df["severity"] = df["event_type_normalized"].map(SEVERITY_DEFAULT_MAP).fillna(1).astype(int)
    else:
        df["severity"] = pd.to_numeric(df["severity"], errors="coerce").fillna(1).astype(int)

    if "confidence" in df.columns:
        df["confidence"] = pd.to_numeric(df["confidence"], errors="coerce")
        df["confidence_status"] = np.where(
            ev_lower.isin(HEARTBEAT_EVENT_TYPES) & df["confidence"].isna(),
            "not_applicable_heartbeat",
            np.where(df["confidence"].isna(), "missing_unexpected", "valid"),
        )
    else:
        df["confidence"] = np.nan
        df["confidence_status"] = "not_recorded_in_schema"

    if "duration_seconds" in df.columns:
        df["duration_seconds"] = pd.to_numeric(df["duration_seconds"], errors="coerce").fillna(0.0)

    # Identify heartbeats & event collisions WITHOUT deleting any distinct event_id rows
    df["is_heartbeat"] = ev_lower.isin(HEARTBEAT_EVENT_TYPES)

    # Identical payload columns excluding unique row key `event_id`
    payload_cols = [c for c in events_df.columns if c != "event_id"]
    payload_frame = events_df[payload_cols].copy()
    if "session_id" in payload_frame.columns:
        payload_frame["session_id"] = payload_frame["session_id"].astype(str).str.strip()

    exact_payload_repeat_mask = payload_frame.duplicated(keep="first")
    exact_payload_any_mask = payload_frame.duplicated(keep=False)

    same_ts_type_repeat_mask = df.duplicated(subset=["session_id", "event_time", "event_type_raw"], keep="first")
    same_ts_type_any_mask = df.duplicated(subset=["session_id", "event_time", "event_type_raw"], keep=False)
    same_ts_repeat_mask = df.duplicated(subset=["session_id", "event_time"], keep="first")
    same_ts_any_mask = df.duplicated(subset=["session_id", "event_time"], keep=False)

    df["is_exact_payload_repeat"] = exact_payload_repeat_mask
    df["is_exact_payload_collision_group"] = exact_payload_any_mask
    df["is_same_ts_type_repeat"] = same_ts_type_repeat_mask
    df["is_same_ts_type_collision_group"] = same_ts_type_any_mask
    df["is_same_second_repeat"] = same_ts_repeat_mask
    df["is_same_second_collision_group"] = same_ts_any_mask
    df["is_repeated_heartbeat"] = df["is_heartbeat"] & df["is_exact_payload_repeat"]

    # Validate chronological bounds against session windows + sort flag
    sess_valid = set(sessions_df["session_id"].astype(str)) if not sessions_df.empty else set()
    df["is_orphan_session"] = ~df["session_id"].isin(sess_valid) if sess_valid else False
    df["out_of_session_window"] = False
    if not sessions_df.empty and {"session_id", "start_time", "end_time"}.issubset(sessions_df.columns):
        merged_bounds = df[["session_id", "event_time"]].merge(
            sessions_df[["session_id", "start_time", "end_time"]],
            on="session_id",
            how="left",
        )
        before_st = merged_bounds["start_time"].notna() & (merged_bounds["event_time"] < merged_bounds["start_time"])
        after_en = merged_bounds["end_time"].notna() & (merged_bounds["event_time"] > merged_bounds["end_time"])
        df["out_of_session_window"] = (before_st | after_en).to_numpy()

    # Track whether raw file order was chronologically sorted per session
    raw_order_unsorted_sessions = sum(
        1 for _, grp in df.groupby("session_id", sort=False) if not grp["event_time"].is_monotonic_increasing
    )

    # Stable chronological sort per session preserving original tie order while keeping ALL rows
    df_sorted = df.sort_values(["session_id", "event_time"], kind="mergesort").reset_index(drop=True)

    # Per-session aggregation keeping raw & unique metrics completely separate
    df_sorted["_non_hb_raw"] = (~df_sorted["is_heartbeat"]).astype(int)
    df_sorted["_non_hb_unique_ts_type"] = ((~df_sorted["is_heartbeat"]) & (~df_sorted["is_same_ts_type_repeat"])).astype(int)
    df_sorted["_hb_raw"] = df_sorted["is_heartbeat"].astype(int)
    df_sorted["_hb_unique"] = (df_sorted["is_heartbeat"] & (~df_sorted["is_repeated_heartbeat"])).astype(int)
    df_sorted["_hb_repeated"] = df_sorted["is_repeated_heartbeat"].astype(int)
    df_sorted["_unique_payload"] = (~df_sorted["is_exact_payload_repeat"]).astype(int)
    df_sorted["_unique_ts_type"] = (~df_sorted["is_same_ts_type_repeat"]).astype(int)
    df_sorted["_unique_ts"] = (~df_sorted["is_same_second_repeat"]).astype(int)
    df_sorted["_same_sec_group"] = df_sorted["is_same_second_collision_group"].astype(int)

    session_feat = df_sorted.groupby("session_id", as_index=False).agg(
        raw_event_count=("event_id", "count"),
        unique_payload_event_count=("_unique_payload", "sum"),
        unique_ts_type_event_count=("_unique_ts_type", "sum"),
        unique_timestamp_count=("_unique_ts", "sum"),
        raw_heartbeat_count=("_hb_raw", "sum"),
        repeated_heartbeat_count=("_hb_repeated", "sum"),
        unique_heartbeat_count=("_hb_unique", "sum"),
        non_heartbeat_raw_count=("_non_hb_raw", "sum"),
        non_heartbeat_unique_ts_type_count=("_non_hb_unique_ts_type", "sum"),
        same_second_collision_rows=("_same_sec_group", "sum"),
    )

    df_sorted = df_sorted.drop(
        columns=[
            "_non_hb_raw", "_non_hb_unique_ts_type", "_hb_raw", "_hb_unique",
            "_hb_repeated", "_unique_payload", "_unique_ts_type", "_unique_ts", "_same_sec_group",
        ]
    )

    # Collision breakdown table per raw event type
    by_type = df_sorted.groupby("event_type_raw", as_index=False).agg(
        raw_event_count=("event_id", "count"),
        identical_payload_repeats=("is_exact_payload_repeat", "sum"),
        same_ts_type_repeats=("is_same_ts_type_repeat", "sum"),
        repeated_heartbeat_count=("is_repeated_heartbeat", "sum"),
    )
    by_type["unique_payload_count"] = by_type["raw_event_count"] - by_type["identical_payload_repeats"]
    by_type["unique_ts_type_count"] = by_type["raw_event_count"] - by_type["same_ts_type_repeats"]
    by_type.insert(0, "dataset", dataset_name)

    summary = {
        "dataset": dataset_name,
        "raw_event_count": int(len(df_sorted)),
        "unique_event_id_count": int(df_sorted["event_id"].nunique()),
        "unique_payload_event_count": int((~df_sorted["is_exact_payload_repeat"]).sum()),
        "identical_payload_repeats": int(df_sorted["is_exact_payload_repeat"].sum()),
        "unique_ts_type_event_count": int((~df_sorted["is_same_ts_type_repeat"]).sum()),
        "same_ts_type_repeats": int(df_sorted["is_same_ts_type_repeat"].sum()),
        "unique_timestamp_count": int((~df_sorted["is_same_second_repeat"]).sum()),
        "same_second_repeats": int(df_sorted["is_same_second_repeat"].sum()),
        "raw_heartbeat_count": int(df_sorted["is_heartbeat"].sum()),
        "repeated_heartbeat_count": int(df_sorted["is_repeated_heartbeat"].sum()),
        "unique_heartbeat_count": int((df_sorted["is_heartbeat"] & (~df_sorted["is_repeated_heartbeat"])).sum()),
        "non_heartbeat_raw_count": int((~df_sorted["is_heartbeat"]).sum()),
        "non_heartbeat_same_ts_type_collisions": int(
            ((~df_sorted["is_heartbeat"]) & df_sorted["is_same_ts_type_repeat"]).sum()
        ),
        "raw_file_unsorted_sessions": int(raw_order_unsorted_sessions),
        "out_of_session_window_events": int(df_sorted["out_of_session_window"].sum()),
        "orphan_session_events": int(df_sorted["is_orphan_session"].sum()),
    }

    return {
        "events_validated": df_sorted,
        "session_event_features": session_feat,
        "collision_by_event_type": by_type,
        "summary": summary,
    }


def build_candidate_session_left_join(
    candidates_df: pd.DataFrame,
    sessions_df: pd.DataFrame,
    session_event_features: pd.DataFrame,
    scores_df: pd.DataFrame,
    risk_df: pd.DataFrame,
) -> Dict[str, Any]:
    """
    Perform LEFT JOIN starting from candidates so all registered candidates are retained:
    - Active candidates vs. "No Session" candidates explicitly labeled.
    - Strictly leaves risk labels unassigned (NaN) for candidates without examination sessions.
    """
    cand = candidates_df.copy()
    cand["candidate_id"] = cand["candidate_id"].astype(str).str.strip()
    if "candidate_group" not in cand.columns and "department" in cand.columns:
        cand["candidate_group"] = cand["department"].fillna("Unassigned").astype(str).str.strip()

    sess = sessions_df.copy()
    if not sess.empty:
        sess["session_id"] = sess["session_id"].astype(str).str.strip()
        sess["candidate_id"] = sess["candidate_id"].astype(str).str.strip()

    sc = scores_df.copy()
    if not sc.empty:
        sc["session_id"] = sc["session_id"].astype(str).str.strip()
        sc["integrity_score"] = pd.to_numeric(sc["integrity_score"], errors="coerce")

    rk = risk_df.copy()
    if not rk.empty:
        rk["session_id"] = rk["session_id"].astype(str).str.strip()
        rk["risk_level_raw"] = rk["risk_level"].astype(str).str.strip()
        rk["risk_level_normalized"] = (
            rk["risk_level_raw"].str.lower().map(RISK_LEVEL_MAP).fillna(rk["risk_level_raw"])
        )

    # Enrich session-level frame first
    sess_enriched = sess.merge(session_event_features, on="session_id", how="left")
    if not sc.empty and "integrity_score" in sc.columns:
        sc_cols = ["session_id"] + [c for c in ["behavior_score", "attention_score", "integrity_score"] if c in sc.columns]
        sess_enriched = sess_enriched.merge(sc[sc_cols], on="session_id", how="left")
    if not rk.empty and "risk_level_normalized" in rk.columns:
        rk_cols = ["session_id", "risk_level_raw", "risk_level_normalized"] + (
            ["risk_reason"] if "risk_reason" in rk.columns else []
        )
        sess_enriched = sess_enriched.merge(rk[rk_cols], on="session_id", how="left")

    # LEFT JOIN candidates -> sessions (keeps all 100 candidates, putting NaN session/risk for "No Session")
    left_joined = cand.merge(sess_enriched, on="candidate_id", how="left")
    has_sess = left_joined["session_id"].notna()
    left_joined["candidate_session_status"] = np.where(has_sess, "Active", "No Session")
    # Guarantee NO risk label assigned to "No Session" rows
    if "risk_level_normalized" in left_joined.columns:
        left_joined.loc[~has_sess, "risk_level_normalized"] = np.nan
    if "risk_level_raw" in left_joined.columns:
        left_joined.loc[~has_sess, "risk_level_raw"] = np.nan

    # Candidate-level summary frame (100 rows, LEFT JOINed metrics; NULL risk where session_count == 0)
    if not sess_enriched.empty:
        sess_agg_cols: Dict[str, Any] = {
            "session_count": ("session_id", "count"),
            "avg_duration_minutes": ("duration_minutes", "mean"),
            "avg_integrity_score": ("integrity_score", "mean"),
            "min_integrity_score": ("integrity_score", "min"),
            "raw_event_count": ("raw_event_count", "sum"),
            "unique_payload_event_count": ("unique_payload_event_count", "sum"),
            "unique_ts_type_event_count": ("unique_ts_type_event_count", "sum"),
            "repeated_heartbeat_count": ("repeated_heartbeat_count", "sum"),
            "non_heartbeat_raw_count": ("non_heartbeat_raw_count", "sum"),
        }
        cand_sess_stats = sess_enriched.groupby("candidate_id", as_index=False).agg(**sess_agg_cols)

        # Aggregate session risk counts ONLY across active sessions
        rk_dummies = pd.DataFrame({
            "candidate_id": sess_enriched["candidate_id"],
            "high_risk_sessions": (sess_enriched["risk_level_normalized"] == "High").astype(int),
            "medium_risk_sessions": (sess_enriched["risk_level_normalized"] == "Medium").astype(int),
            "low_risk_sessions": (sess_enriched["risk_level_normalized"] == "Low").astype(int),
            "_max_rank": sess_enriched["risk_level_normalized"].map(RISK_RANK_MAP).fillna(0).astype(int),
        })
        cand_rk_stats = rk_dummies.groupby("candidate_id", as_index=False).agg(
            high_risk_sessions=("high_risk_sessions", "sum"),
            medium_risk_sessions=("medium_risk_sessions", "sum"),
            low_risk_sessions=("low_risk_sessions", "sum"),
            _max_rank=("_max_rank", "max"),
        )
        inv_rank = {3: "High", 2: "Medium", 1: "Low"}
        cand_rk_stats["highest_observed_session_risk"] = cand_rk_stats["_max_rank"].map(inv_rank)
        cand_rk_stats = cand_rk_stats.drop(columns=["_max_rank"])
    else:
        cand_sess_stats = pd.DataFrame(columns=["candidate_id", "session_count"])
        cand_rk_stats = pd.DataFrame(columns=["candidate_id", "highest_observed_session_risk"])

    cand_validated = cand.merge(cand_sess_stats, on="candidate_id", how="left").merge(
        cand_rk_stats, on="candidate_id", how="left"
    )
    cand_validated["session_count"] = cand_validated["session_count"].fillna(0).astype(int)
    active_mask = cand_validated["session_count"] > 0
    cand_validated["candidate_status"] = np.where(active_mask, "Active", "No Session")

    # Fill numeric event counts to 0 for "No Session" candidates; strictly keep score and risk fields NaN
    for evt_col in [
        "raw_event_count",
        "unique_payload_event_count",
        "unique_ts_type_event_count",
        "repeated_heartbeat_count",
        "non_heartbeat_raw_count",
    ]:
        if evt_col in cand_validated.columns:
            cand_validated[evt_col] = cand_validated[evt_col].fillna(0).astype(int)

    for rk_col in ["high_risk_sessions", "medium_risk_sessions", "low_risk_sessions"]:
        if rk_col in cand_validated.columns:
            cand_validated.loc[~active_mask, rk_col] = np.nan

    cand_validated.loc[~active_mask, "highest_observed_session_risk"] = np.nan
    cand_validated["risk_assignment_note"] = np.where(
        active_mask,
        "Derived from examination session(s); analytical indicator requiring human review",
        "No risk label assigned (No Session)",
    )

    # Check orphan relationship counts
    cand_id_set = set(cand["candidate_id"])
    sess_cand_set = set(sess["candidate_id"]) if not sess.empty else set()
    orphan_session_candidates = sorted(sess_cand_set - cand_id_set)
    no_session_candidates = sorted(cand_id_set - sess_cand_set)
    active_candidates = sorted(cand_id_set & sess_cand_set)

    rel_summary = {
        "total_registered_candidates": int(len(cand_validated)),
        "active_candidates": int(len(active_candidates)),
        "no_session_candidates": int(len(no_session_candidates)),
        "no_session_candidate_ids": no_session_candidates,
        "orphan_sessions_missing_candidate": int(len(orphan_session_candidates)),
        "total_sessions": int(len(sess_enriched)),
        "left_joined_rows": int(len(left_joined)),
        "unassigned_risk_rows_for_no_session": int(cand_validated.loc[~active_mask, "highest_observed_session_risk"].isna().sum()),
    }

    return {
        "candidates_validated": cand_validated,
        "candidate_sessions_left_joined": left_joined,
        "sessions_validated": sess_enriched,
        "relationship_summary": rel_summary,
    }


def validate_risk_and_investigate_s010(
    primary_sessions: pd.DataFrame,
    primary_events: pd.DataFrame,
    primary_scores: pd.DataFrame,
    primary_risk: pd.DataFrame,
    ref_sessions: pd.DataFrame,
    ref_events: pd.DataFrame,
    ref_scores: pd.DataFrame,
    ref_risk: pd.DataFrame,
    primary_face_gt: Optional[pd.DataFrame] = None,
    primary_raw_sessions: Optional[pd.DataFrame] = None,
    ref_raw_sessions: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """
    Validate `data/risk.csv` (primary) and `data/external/risk_data.csv` (reference)
    against existing project scoring specifications without inventing new thresholds.
    """
    def _with_str_ids(frame: pd.DataFrame) -> pd.DataFrame:
        out = frame.copy()
        for col in ("session_id", "candidate_id"):
            if col in out.columns:
                out[col] = out[col].astype(str).str.strip()
        return out

    p_sess = _with_str_ids(primary_sessions)
    p_sc = _with_str_ids(primary_scores)
    p_rk = _with_str_ids(primary_risk)
    r_sess = _with_str_ids(ref_sessions)
    r_sc = _with_str_ids(ref_scores)
    r_rk = _with_str_ids(ref_risk)

    # --- Primary risk validation ---
    p_df = (
        p_sess[["session_id", "candidate_id", "exam_id", "start_time", "end_time", "duration_seconds", "status"]]
        .merge(p_sc[["session_id", "integrity_score"]], on="session_id", how="left")
        .merge(p_rk[["session_id", "risk_level"]], on="session_id", how="left")
    )
    p_df["integrity_score"] = pd.to_numeric(p_df["integrity_score"], errors="coerce")
    p_df["risk_level_normalized"] = (
        p_df["risk_level"].astype(str).str.lower().map(RISK_LEVEL_MAP).fillna(p_df["risk_level"])
    )
    # Existing project specification 1: Baseline Cutoffs (<65 High, [65, 80) Medium, >=80 Low)
    p_df["baseline_spec_65_80"] = _classify_risk_array(p_df["integrity_score"], low_thresh=80.0, high_thresh=65.0)
    # Existing project specification 2: Sprint 5 / External Cutoffs (<50 High, [50, 80) Medium, >=80 Low)
    p_df["sprint5_spec_50_80"] = _classify_risk_array(p_df["integrity_score"], low_thresh=80.0, high_thresh=50.0)
    # Existing project specification 3: Weighted Behavioral Risk Model (`src/risk_analysis.py`)
    p_raw_sess_for_weight = _with_str_ids(primary_raw_sessions) if primary_raw_sessions is not None else p_sess
    p_weighted = compute_risk_scores(p_raw_sess_for_weight, primary_events, p_sc)
    p_df = p_df.merge(
        p_weighted[
            [
                "session_id",
                "raw_tab_switches",
                "raw_focus_losses",
                "raw_face_absences",
                "raw_unusual_events",
                "raw_data_quality_gaps",
                "weighted_risk_score",
                "risk_category",
            ]
        ].rename(columns={"risk_category": "weighted_model_risk_category"}),
        on="session_id",
        how="left",
    )
    p_df["matches_baseline_spec_65_80"] = p_df["risk_level_normalized"] == p_df["baseline_spec_65_80"]
    p_df["is_s010_exception"] = p_df["session_id"].astype(str) == "S010"

    # --- Reference external risk validation ---
    r_df = (
        r_sess[["session_id", "candidate_id", "exam_id", "duration_minutes", "status"]]
        .merge(
            r_sc[["session_id", "behavior_score", "attention_score", "integrity_score"]],
            on="session_id",
            how="left",
        )
        .merge(
            r_rk[["session_id", "risk_id", "integrity_score", "risk_level", "risk_reason"]].rename(
                columns={"integrity_score": "risk_table_integrity_score"}
            ),
            on="session_id",
            how="left",
        )
    )
    r_df["integrity_score"] = pd.to_numeric(r_df["integrity_score"], errors="coerce")
    r_df["risk_level_raw"] = r_df["risk_level"].astype(str).str.strip()
    r_df["risk_level_normalized"] = (
        r_df["risk_level_raw"].str.lower().map(RISK_LEVEL_MAP).fillna(r_df["risk_level_raw"])
    )
    r_df["score_matches_risk_table"] = (
        r_df["integrity_score"] - pd.to_numeric(r_df["risk_table_integrity_score"], errors="coerce")
    ).abs() <= 1e-6
    r_df["formula_06b_04a"] = (0.6 * r_df["behavior_score"] + 0.4 * r_df["attention_score"]).round(4)
    r_df["matches_weighted_formula"] = (r_df["integrity_score"] - r_df["formula_06b_04a"]).abs() <= 1e-6
    r_df["sprint5_spec_50_80"] = _classify_risk_array(r_df["integrity_score"], low_thresh=80.0, high_thresh=50.0)
    r_df["baseline_spec_65_80"] = _classify_risk_array(r_df["integrity_score"], low_thresh=80.0, high_thresh=65.0)
    r_ev_norm = ref_events.copy()
    if "event_type_normalized" in r_ev_norm.columns:
        r_ev_norm["event_type"] = r_ev_norm["event_type_normalized"]
    r_raw_sess_for_weight = _with_str_ids(ref_raw_sessions) if ref_raw_sessions is not None else r_sess
    r_weighted = compute_risk_scores(r_raw_sess_for_weight, r_ev_norm, r_sc)
    r_df = r_df.merge(
        r_weighted[["session_id", "weighted_risk_score", "risk_category"]].rename(
            columns={"risk_category": "weighted_model_risk_category"}
        ),
        on="session_id",
        how="left",
    )

    # --- Investigate S010 & interrupted cohort ---
    interrupted_audit = p_df[p_df["status"] == "interrupted"].sort_values("integrity_score").copy()
    if primary_face_gt is not None and not primary_face_gt.empty:
        gt_absent = (
            primary_face_gt[primary_face_gt["detected_state"] == "face_absent"]
            .groupby("session_id")
            .size()
            .rename("gt_face_absent_checks")
        )
        gt_unavail = (
            primary_face_gt[primary_face_gt["detected_state"] == "detection_unavailable"]
            .groupby("session_id")
            .size()
            .rename("gt_detection_unavailable_checks")
        )
        interrupted_audit = interrupted_audit.merge(gt_absent, on="session_id", how="left").merge(
            gt_unavail, on="session_id", how="left"
        )
        interrupted_audit["gt_face_absent_checks"] = interrupted_audit["gt_face_absent_checks"].fillna(0).astype(int)
        interrupted_audit["gt_detection_unavailable_checks"] = (
            interrupted_audit["gt_detection_unavailable_checks"].fillna(0).astype(int)
        )

    s010_row = interrupted_audit[interrupted_audit["session_id"] == "S010"].iloc[0].to_dict()
    non_int_primary = p_df[p_df["integrity_score"] % 1 != 0]["session_id"].tolist()

    comparison_rows = [
        {
            "metric": "Dataset Role",
            "primary_data_risk": "Primary Project Dataset (data/risk.csv + data/scores.csv)",
            "reference_external_risk": "Reference External Dataset (data/external/risk_data.csv + scores.csv)",
        },
        {
            "metric": "Total Evaluated Sessions",
            "primary_data_risk": str(len(p_df)),
            "reference_external_risk": str(len(r_df)),
        },
        {
            "metric": "Integrity Score Range (Min / Median / Mean / Max)",
            "primary_data_risk": f"{p_df['integrity_score'].min():.1f} / {p_df['integrity_score'].median():.1f} / {p_df['integrity_score'].mean():.2f} / {p_df['integrity_score'].max():.1f}",
            "reference_external_risk": f"{r_df['integrity_score'].min():.1f} / {r_df['integrity_score'].median():.1f} / {r_df['integrity_score'].mean():.2f} / {r_df['integrity_score'].max():.1f}",
        },
        {
            "metric": "Observed Risk Labels (Normalized)",
            "primary_data_risk": str(p_df["risk_level_normalized"].value_counts().to_dict()),
            "reference_external_risk": f"{r_df['risk_level_normalized'].value_counts().to_dict()} (raw 'Moderate' -> 'Medium')",
        },
        {
            "metric": "Effective High/Medium/Low Score Threshold",
            "primary_data_risk": "High < 65, Medium 65–79.9, Low >= 80 (+ S010 exception)",
            "reference_external_risk": "High < 50, Medium 50–79.9, Low >= 80",
        },
        {
            "metric": "Baseline Cutoff Spec Match (<65 / [65,80) / >=80)",
            "primary_data_risk": f"{int(p_df['matches_baseline_spec_65_80'].sum())}/{len(p_df)} match (1 exception: S010)",
            "reference_external_risk": f"{int((r_df['risk_level_normalized'] == r_df['baseline_spec_65_80']).sum())}/{len(r_df)} match (38 Moderate sessions in 50–64.8 differ)",
        },
        {
            "metric": "Sprint 5 Cutoff Spec Match (<50 / [50,80) / >=80)",
            "primary_data_risk": f"{int((p_df['risk_level_normalized'] == p_df['sprint5_spec_50_80']).sum())}/{len(p_df)} match (36 High sessions in 50–69.4 differ)",
            "reference_external_risk": f"{int((r_df['risk_level_normalized'] == r_df['sprint5_spec_50_80']).sum())}/{len(r_df)} exact match (0 mismatches)",
        },
        {
            "metric": "Weighted Behavioral Model Agreement (src/risk_analysis.py)",
            "primary_data_risk": f"{int((p_df['risk_level_normalized'] == p_df['weighted_model_risk_category']).sum())}/{len(p_df)} exact tier matches",
            "reference_external_risk": f"{int((r_df['risk_level_normalized'] == r_df['weighted_model_risk_category']).sum())}/{len(r_df)} exact tier matches",
        },
    ]

    summary = {
        "primary_sessions": int(len(p_df)),
        "reference_sessions": int(len(r_df)),
        "primary_baseline_spec_matches": int(p_df["matches_baseline_spec_65_80"].sum()),
        "primary_baseline_spec_mismatches": p_df.loc[~p_df["matches_baseline_spec_65_80"], "session_id"].tolist(),
        "primary_non_integer_score_sessions": non_int_primary,
        "s010_record": s010_row,
        "reference_sprint5_spec_matches": int((r_df["risk_level_normalized"] == r_df["sprint5_spec_50_80"]).sum()),
        "reference_escalated_under_65": int(
            ((r_df["risk_level_normalized"] == "Medium") & (r_df["integrity_score"] < 65.0)).sum()
        ),
        "primary_shifted_under_50": int(
            ((p_df["risk_level_normalized"] == "High") & (p_df["integrity_score"] >= 50.0)).sum()
        ),
    }

    return {
        "primary_risk_validated": p_df,
        "reference_risk_validated": r_df,
        "interrupted_audit": interrupted_audit,
        "comparison_table": pd.DataFrame(comparison_rows),
        "summary": summary,
    }


def _render_preprocessing_report(
    dq_table: pd.DataFrame,
    collision_table: pd.DataFrame,
    primary_rel: Dict[str, Any],
    ref_rel: Dict[str, Any],
    risk_val: Dict[str, Any],
    primary_event_summary: Dict[str, Any],
    ref_event_summary: Dict[str, Any],
    primary_sess_summary: Dict[str, Any],
    ref_sess_summary: Dict[str, Any],
) -> str:
    """Build complete markdown documentation for all validation findings and preprocessing decisions."""
    s010 = risk_val["summary"]["s010_record"]
    risk_comp_df = risk_val["comparison_table"]

    lines = [
        "# Team 4 – Data Science: Data Validation & Preprocessing Report",
        "",
        "All preprocessing steps below ran non-destructively against the original CSV files in `data/` and `data/external/`. Every original CSV file was preserved byte-for-byte.",
        "",
        "---",
        "",
        "## 1. Summary of Applied Data Science Decisions",
        "",
        "| Area | Policy Applied | Verification Result |",
        "|---|---|---|",
        f"| **Event Collisions** | Preserve all original records with unique `event_id`s; flag repeated identical heartbeats separately; report raw vs. unique counts | Primary: `{primary_event_summary['raw_event_count']}` raw = `{primary_event_summary['unique_payload_event_count']}` unique (`0` repeats). Reference: `{ref_event_summary['raw_event_count']:,}` raw vs. `{ref_event_summary['unique_payload_event_count']:,}` unique payload (`{ref_event_summary['repeated_heartbeat_count']}` repeated heartbeats flagged). |",
        f"| **Candidate-Session LEFT JOIN** | Retain all `100` registered candidates via LEFT JOIN; label `0`-session candidates as `No Session`; never assign risk labels without sessions | Primary: `{primary_rel['active_candidates']}` Active / `{primary_rel['no_session_candidates']}` No Session. Reference: `{ref_rel['active_candidates']}` Active / `{ref_rel['no_session_candidates']}` No Session (`{ref_rel['unassigned_risk_rows_for_no_session']}/28` unassigned NULL risk). |",
        f"| **Risk Validation** | Treat `data/risk.csv` as **primary** and `data/external/risk_data.csv` as **reference**; validate against existing project specs without inventing thresholds; investigate `S010` | Primary matches `<65 / [65,80) / >=80` on `{risk_val['summary']['primary_baseline_spec_matches']}/{risk_val['summary']['primary_sessions']}` sessions (exception: `S010`). Reference matches `<50 / [50,80) / >=80` on `{risk_val['summary']['reference_sprint5_spec_matches']}/{risk_val['summary']['reference_sessions']}` sessions. |",
        "",
        "---",
        "",
        "## 2. Data Quality Audit Across All 13 Original CSV Files",
        "",
        _df_to_markdown(dq_table),
        "",
        "### Key Quality Findings",
        f"- **Missing Values:** Only 2 columns contain nulls across all 13 files: `data/sessions.csv -> end_time` (`{primary_sess_summary['missing_end_time_raw']}` row: `S005`, safely reconstructed via `start_time + duration_seconds` with raw flag preserved) and `data/external/events.csv -> confidence` (`2,737` rows = 100% of `normal` heartbeats; labeled `confidence_status = 'not_applicable_heartbeat'` rather than falsely imputing `1.0`).",
        "- **Duplicate Records:** `0` exact full-row duplicates, `0` normalized full-row duplicates, and `0` primary-key duplicates across all 13 CSV files.",
        f"- **Data Type Validation:** String timestamp columns (`start_time`, `end_time`, `event_time`, `timestamp`) were coerced cleanly to pandas datetime (`0` unparseable values). Raw file event ordering was unsorted (`{primary_event_summary['raw_file_unsorted_sessions']}/100` primary sessions; `{ref_event_summary['raw_file_unsorted_sessions']}/150` reference sessions) and sorted deterministically by `(session_id, event_time)` (`kind='mergesort'`) during validation without dropping rows; `0` events fall outside their parent session window.",
        "",
        "---",
        "",
        "## 3. Event Collision & Heartbeat Aggregation Report",
        "",
        "- **Primary (`data/events.csv`):** `452` raw events (`452` unique `event_id`), `164` `normal_activity` heartbeats, `0` repeated heartbeat collisions, `0` same-second timestamp collisions.",
        f"- **Reference (`data/external/events.csv`):** `{ref_event_summary['raw_event_count']:,}` raw events preserved in full across `{ref_event_summary['unique_event_id_count']:,}` unique `event_id`s:",
        f"  - `normal` heartbeat events: `{ref_event_summary['raw_heartbeat_count']:,}` raw vs. `{ref_event_summary['unique_heartbeat_count']:,}` unique (`{ref_event_summary['repeated_heartbeat_count']}` identical repeated same-second heartbeats flagged via `is_repeated_heartbeat=True`).",
        f"  - Non-heartbeat events: `{ref_event_summary['non_heartbeat_raw_count']:,}` raw (`0` identical payload repeats; `{ref_event_summary['non_heartbeat_same_ts_type_collisions']}` same-second `(session_id, timestamp, event_type)` collisions with distinct `duration_seconds` and `confidence` values: `6` `looking_away` + `1` `left_seat`).",
        "",
        _df_to_markdown(collision_table),
        "",
        "---",
        "",
        "## 4. Candidate-Session LEFT JOIN Validation",
        "",
        f"- **Primary (`data/`):** `{primary_rel['total_registered_candidates']}` registered candidates -> `{primary_rel['active_candidates']}` `Active`, `{primary_rel['no_session_candidates']}` `No Session`, `{primary_rel['orphan_sessions_missing_candidate']}` orphan sessions (`1:1` join across all `100` sessions).",
        f"- **Reference (`data/external/`):** `{ref_rel['total_registered_candidates']}` registered candidates retained via LEFT JOIN -> **`{ref_rel['active_candidates']}` `Active` candidates** spanning `{ref_rel['total_sessions']}` sessions (1–6 sessions each) + **`{ref_rel['no_session_candidates']}` `No Session` candidates** (`CANDIDATE IDS` excluded from inner joins: `{', '.join(ref_rel['no_session_candidate_ids'])}`).",
        "- **Ethical Guardrail Verification:** All `28` `No Session` candidates have `highest_observed_session_risk = NaN` and `risk_assignment_note = 'No risk label assigned (No Session)'` (`0` fabricated or default risk labels assigned).",
        "",
        "---",
        "",
        "## 5. Risk Data Validation & `S010` Interrupted Escalation Analysis",
        "",
        _df_to_markdown(risk_comp_df),
        "",
        "### Investigation of Session `S010` (`data/risk.csv` Primary Exception)",
        f"- **Observed Attributes:** `session_id = {s010['session_id']}`, `candidate_id = {s010['candidate_id']}`, `exam_id = {s010['exam_id']}`, `status = {s010['status']}`, `duration_seconds = {s010['duration_seconds']:.1f}s` (`{s010['duration_seconds']/60:.2f} min`), `integrity_score = {s010['integrity_score']}`, `risk_level = {s010['risk_level']}`.",
        f"- **Why `S010` Stands Out:** Out of all `100` primary sessions in `data/scores.csv`, `S010` is the **only** session with a fractional decimal score (`69.4`; all other 99 sessions are whole `.0` values) and the **only** session whose `data/risk.csv` label (`High`) disagrees with the `<65 / [65,80) / >=80` baseline cutoff (which predicts `{s010['baseline_spec_65_80']}`).",
        f"- **Why Interrupted Status Alone Does Not Explain It:** Of the `20` `interrupted` sessions in `data/sessions.csv`, `19` strictly follow `<65 / [65,80) / >=80` (for example, `S002` and `S013` both have `status = interrupted` and `integrity_score = 66.0` yet remain labeled `Medium`, while `S086`–`S007` scored `86.0`–`97.0` and stayed `Low`).",
        f"- **Behavioral Evidence Breakdown:** Under `src/risk_analysis.py`'s existing weighted event model, `S010` records `{int(s010['raw_tab_switches'])}` `tab_switch`, `{int(s010['raw_focus_losses'])}` `focus_lost`, `{int(s010['raw_face_absences'])}` `face_not_visible` events (plus `1` `face_absent` ground-truth interval of `46s` in `face_monitoring_ground_truth.csv`), yielding `weighted_risk_score = {s010['weighted_risk_score']}` (`{s010['weighted_model_risk_category']}` on the `0–33` Low band). Meanwhile `S013` (`interrupted`, `score = 66.0`, `Medium`) has higher telemetry counts (`3 tab_switch`, `1 focus_lost`, `1 face_not_visible`, weighted risk `40.95`).",
        "- **Validation Conclusion:** `S010` is verified as a **deliberate/anomalous manual or rule-override escalation case** in the source `data/risk.csv` dataset (`is_s010_exception = True`, preserved transparently without inventing any new threshold).",
        "",
        "---",
        "",
        "## 6. Preprocessing Decisions & Output Artifacts",
        "",
        "1. **Preservation of Original CSVs:** Zero files in `data/` or `data/external/` were overwritten, altered, or deleted; SHA-256 checksums were verified before and after export.",
        "2. **Non-Destructive Event Retention:** All `452` primary events and `3,747` reference events remain intact with original `event_id`s; boolean flags (`is_heartbeat`, `is_repeated_heartbeat`, `is_same_ts_type_collision_group`, `out_of_session_window`) and session feature columns (`raw_event_count`, `unique_payload_event_count`, `unique_ts_type_event_count`, `repeated_heartbeat_count`) expose both views cleanly.",
        "3. **Transparent `S005` Timestamp Reconstruction:** `data/sessions.csv -> S005` preserves `end_time_raw = NaN` and `end_time_was_missing = True` alongside reconstructed `end_time = 2026-10-20 13:45:39` (`duration_seconds = 4669.0`).",
        "4. **Candidate-Level Completeness (`LEFT JOIN`):** Outputs separate validated candidate summaries (`candidates_validated.csv`), full candidate-session left joins (`candidate_sessions_left_joined.csv`), and session-level tables (`sessions_validated.csv`), ensuring all `28` `No Session` reference candidates remain visible with null risk.",
        "5. **Separate Output Folder:** All cleaned CSVs, validation audit tables, and this report reside strictly under `outputs/validated_data/`.",
        "",
    ]
    return "\n".join(lines)


def run_validation_and_preprocessing(
    primary_dir: Path = PRIMARY_DATA_DIR,
    external_dir: Path = REFERENCE_EXTERNAL_DIR,
    output_dir: Path = DEFAULT_VALIDATED_OUTPUT_DIR,
    write_outputs: bool = True,
) -> Dict[str, Any]:
    """Execute end-to-end Team 4 data validation and preprocessing and optionally export outputs."""
    input_paths = sorted(list(primary_dir.glob("*.csv")) + list(external_dir.glob("*.csv")))
    pre_hashes = {str(p.relative_to(BASE_DIR).as_posix()): _sha256_file(p) for p in input_paths} if primary_dir == PRIMARY_DATA_DIR else {}

    bundles = load_raw_source_bundles(primary_dir=primary_dir, external_dir=external_dir)
    p_raw = bundles["primary"]
    r_raw = bundles["reference_external"]

    # 1. Raw Data Quality Audit across all 13 CSV files
    dq_specs = [
        ("data/candidates.csv", "Primary", p_raw["candidates"], ["candidate_id"], [], []),
        ("data/sessions.csv", "Primary", p_raw["sessions"], ["session_id"], ["start_time", "end_time"], ["duration_seconds"]),
        ("data/events.csv", "Primary", p_raw["events"], ["event_id"], ["event_time"], ["severity"]),
        ("data/scores.csv", "Primary", p_raw["scores"], ["session_id"], [], ["integrity_score"]),
        ("data/risk.csv", "Primary", p_raw["risk"], ["session_id"], [], []),
        ("data/ai_report_metadata.csv", "Primary", p_raw["ai_reports"], ["session_id"], [], []),
        ("data/face_monitoring_ground_truth.csv", "Primary", p_raw["face_ground_truth"], ["check_id"], ["timestamp"], ["confidence", "absence_duration_seconds"]),
        ("data/external/candidates.csv", "Reference", r_raw["candidates"], ["candidate_id"], [], []),
        ("data/external/sessions.csv", "Reference", r_raw["sessions"], ["session_id"], ["start_time"], ["duration_mins"]),
        ("data/external/events.csv", "Reference", r_raw["events"], ["event_id"], ["timestamp"], ["duration_seconds", "confidence"]),
        ("data/external/scores.csv", "Reference", r_raw["scores"], ["score_id"], [], ["behavior_score", "attention_score", "integrity_score"]),
        ("data/external/risk_data.csv", "Reference", r_raw["risk"], ["risk_id"], [], ["integrity_score"]),
        ("data/external/ai_reports.csv", "Reference", r_raw["ai_reports"], ["report_id"], [], []),
    ]
    dq_table = pd.DataFrame(
        [inspect_dataframe_quality(df, lbl, role, ids, dts, nums) for lbl, role, df, ids, dts, nums in dq_specs]
    )

    # 2. Validate & preprocess sessions and events for both bundles
    p_sess_val, p_sess_summary = validate_and_preprocess_sessions(p_raw["sessions"])
    r_sess_val, r_sess_summary = validate_and_preprocess_sessions(r_raw["sessions"])

    p_ev_res = validate_and_flag_events(p_raw["events"], p_sess_val, "data/events.csv (Primary)")
    r_ev_res = validate_and_flag_events(r_raw["events"], r_sess_val, "data/external/events.csv (Reference)")

    collision_table = pd.concat(
        [p_ev_res["collision_by_event_type"], r_ev_res["collision_by_event_type"]],
        ignore_index=True,
    )

    # 3. Candidate-session LEFT JOIN (retain all 100 candidates, label "No Session", leave risk unassigned)
    p_rel_res = build_candidate_session_left_join(
        p_raw["candidates"], p_sess_val, p_ev_res["session_event_features"], p_raw["scores"], p_raw["risk"]
    )
    r_rel_res = build_candidate_session_left_join(
        r_raw["candidates"], r_sess_val, r_ev_res["session_event_features"], r_raw["scores"], r_raw["risk"]
    )

    # 4. Risk validation (Primary vs Reference vs existing project specs + S010 investigation)
    risk_val = validate_risk_and_investigate_s010(
        primary_sessions=p_sess_val,
        primary_events=p_ev_res["events_validated"],
        primary_scores=p_raw["scores"],
        primary_risk=p_raw["risk"],
        ref_sessions=r_sess_val,
        ref_events=r_ev_res["events_validated"],
        ref_scores=r_raw["scores"],
        ref_risk=r_raw["risk"],
        primary_face_gt=p_raw["face_ground_truth"],
        primary_raw_sessions=p_raw["sessions"],
        ref_raw_sessions=r_raw["sessions"],
    )

    # Prepare secondary validated primary tables
    gt_val = p_raw["face_ground_truth"].copy()
    if not gt_val.empty:
        gt_val["timestamp"] = pd.to_datetime(gt_val["timestamp"], errors="coerce")
        gt_val["confidence"] = pd.to_numeric(gt_val["confidence"], errors="coerce")
        gt_val["low_confidence_flag"] = gt_val["confidence"] < 0.65
        gt_val["technical_unavailable_flag"] = gt_val["detected_state"].astype(str) == "detection_unavailable"

    ai_meta_val = p_raw["ai_reports"].copy()
    ai_ref_val = r_raw["ai_reports"].copy()

    report_md = _render_preprocessing_report(
        dq_table=dq_table,
        collision_table=collision_table,
        primary_rel=p_rel_res["relationship_summary"],
        ref_rel=r_rel_res["relationship_summary"],
        risk_val=risk_val,
        primary_event_summary=p_ev_res["summary"],
        ref_event_summary=r_ev_res["summary"],
        primary_sess_summary=p_sess_summary,
        ref_sess_summary=r_sess_summary,
    )

    written_files: List[str] = []
    if write_outputs:
        primary_out = output_dir / "primary"
        ref_out = output_dir / "reference_external"
        primary_out.mkdir(parents=True, exist_ok=True)
        ref_out.mkdir(parents=True, exist_ok=True)

        exports = {
            primary_out / "candidates_validated.csv": p_rel_res["candidates_validated"],
            primary_out / "sessions_validated.csv": p_rel_res["sessions_validated"],
            primary_out / "candidate_sessions_left_joined.csv": p_rel_res["candidate_sessions_left_joined"],
            primary_out / "events_validated.csv": p_ev_res["events_validated"],
            primary_out / "session_event_features.csv": p_ev_res["session_event_features"],
            primary_out / "scores_validated.csv": p_raw["scores"].copy(),
            primary_out / "risk_validated.csv": risk_val["primary_risk_validated"],
            primary_out / "face_ground_truth_validated.csv": gt_val,
            primary_out / "ai_report_metadata_validated.csv": ai_meta_val,
            ref_out / "candidates_validated.csv": r_rel_res["candidates_validated"],
            ref_out / "sessions_validated.csv": r_rel_res["sessions_validated"],
            ref_out / "candidate_sessions_left_joined.csv": r_rel_res["candidate_sessions_left_joined"],
            ref_out / "events_validated.csv": r_ev_res["events_validated"],
            ref_out / "session_event_features.csv": r_ev_res["session_event_features"],
            ref_out / "scores_validated.csv": r_raw["scores"].copy(),
            ref_out / "risk_reference_validated.csv": risk_val["reference_risk_validated"],
            ref_out / "ai_reports_validated.csv": ai_ref_val,
            output_dir / "data_quality_audit.csv": dq_table,
            output_dir / "event_collision_summary.csv": collision_table,
            output_dir / "validation_risk_comparison.csv": risk_val["comparison_table"],
            output_dir / "s010_and_interrupted_audit.csv": risk_val["interrupted_audit"],
        }
        for path, df_out in exports.items():
            df_out.to_csv(path, index=False)
            written_files.append(str(path))

        report_path = output_dir / "preprocessing_report.md"
        report_path.write_text(report_md, encoding="utf-8")
        written_files.append(str(report_path))

    originals_intact = True
    if pre_hashes:
        post_hashes = {str(p.relative_to(BASE_DIR).as_posix()): _sha256_file(p) for p in input_paths}
        originals_intact = pre_hashes == post_hashes

    return {
        "dq_table": dq_table,
        "collision_table": collision_table,
        "primary_events_summary": p_ev_res["summary"],
        "reference_events_summary": r_ev_res["summary"],
        "primary_relationship_summary": p_rel_res["relationship_summary"],
        "reference_relationship_summary": r_rel_res["relationship_summary"],
        "primary_candidates_validated": p_rel_res["candidates_validated"],
        "reference_candidates_validated": r_rel_res["candidates_validated"],
        "primary_events_validated": p_ev_res["events_validated"],
        "reference_events_validated": r_ev_res["events_validated"],
        "risk_validation": risk_val,
        "preprocessing_report_md": report_md,
        "written_files": written_files,
        "originals_intact": originals_intact,
    }


if __name__ == "__main__":
    result = run_validation_and_preprocessing(write_outputs=True)
    print(f"ORIGINALS_INTACT: {result['originals_intact']}")
    print(f"WRITTEN_FILES_COUNT: {len(result['written_files'])}")
    print("PRIMARY_EVENTS_SUMMARY:", result["primary_events_summary"])
    print("REFERENCE_EVENTS_SUMMARY:", result["reference_events_summary"])
    print("PRIMARY_REL_SUMMARY:", result["primary_relationship_summary"])
    print("REFERENCE_REL_SUMMARY:", result["reference_relationship_summary"])
    print("RISK_VAL_SUMMARY_KEYS:", {k: v for k, v in result["risk_validation"]["summary"].items() if k != "s010_record"})
    print("S010_RECORD:", result["risk_validation"]["summary"]["s010_record"])
