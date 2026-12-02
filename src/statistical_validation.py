"""
Module 4 (Step 5): Statistical Validation
Team 4: Smart Exam Monitoring & Integrity Analytics Platform
Provides statistical validation utilities: chi-square distribution tests,
missing/duplicate detection, timestamp ordering checks, numerical metric
validation, synthetic test-data evaluation, data quality scoring,
descriptive statistics, and correlation analysis.
"""

from typing import Dict, List
import pandas as pd
import numpy as np
from scipy.stats import chisquare


# ---------------------------------------------------------------------------
# 1. Event distribution validation (chi-square goodness-of-fit)
# ---------------------------------------------------------------------------

def validate_event_distributions(events: pd.DataFrame) -> Dict:
    """
    Use chi-square goodness-of-fit test to check whether the observed
    event-type distribution differs significantly from a uniform
    (equal-probability) expectation.

    Parameters
    ----------
    events : pd.DataFrame
        Events dataset containing at least an ``event_type`` column.

    Returns
    -------
    Dict
        Keys: ``chi2_statistic``, ``p_value``, ``degrees_of_freedom``,
        ``observed_counts`` (dict), ``expected_counts`` (dict),
        ``interpretation`` (str).
    """
    if events.empty or "event_type" not in events.columns:
        return {
            "chi2_statistic": 0.0,
            "chi2_stat": 0.0,
            "p_value": 1.0,
            "degrees_of_freedom": 0,
            "observed_counts": {},
            "expected_counts": {},
            "distribution_table": pd.DataFrame(),
            "interpretation": "No event data available for distribution testing."
        }

    observed_series = events["event_type"].value_counts()
    observed = observed_series.values.astype(float)
    labels = observed_series.index.tolist()

    # Uniform expected frequencies (equal probability for each category)
    n_categories = len(observed)
    total = observed.sum()
    expected = np.full(n_categories, total / n_categories)

    chi2_stat, p_val = chisquare(f_obs=observed, f_exp=expected)
    dof = n_categories - 1

    alpha = 0.05
    if p_val < alpha:
        interpretation = (
            f"The event-type distribution is statistically non-uniform "
            f"(chi2={round(chi2_stat, 4)}, p={round(p_val, 6)}, df={dof}). "
            f"Some event types occur significantly more often than others."
        )
    else:
        interpretation = (
            f"The event-type distribution does not significantly deviate from "
            f"uniformity (chi2={round(chi2_stat, 4)}, p={round(p_val, 6)}, df={dof})."
        )

    dist_table = pd.DataFrame({
        "event_type": labels,
        "observed_count": observed.astype(int),
        "expected_count": np.round(expected, 2),
        "residual": (observed - expected).round(2)
    })

    return {
        "chi2_statistic": round(float(chi2_stat), 4),
        "chi2_stat": round(float(chi2_stat), 4),
        "p_value": round(float(p_val), 6),
        "degrees_of_freedom": int(dof),
        "observed_counts": dict(zip(labels, observed.astype(int).tolist())),
        "expected_counts": dict(zip(labels, np.round(expected, 2).tolist())),
        "distribution_table": dist_table,
        "interpretation": interpretation
    }


# ---------------------------------------------------------------------------
# 2. Missing & duplicate event detection
# ---------------------------------------------------------------------------

def check_missing_duplicate_events(events: pd.DataFrame) -> Dict:
    """
    Audit the events DataFrame for missing values, duplicates, collisions,
    repeated heartbeats, and invalid timestamps (preserving all rows).
    """
    if events.empty:
        return {
            "missing_per_column": {},
            "total_missing_cells": 0,
            "unexpected_missing_cells": 0,
            "heartbeat_missing_confidence_count": 0,
            "total_rows": 0,
            "total_duplicate_rows": 0,
            "exact_payload_repeats": 0,
            "same_timestamp_collisions": 0,
            "same_ts_type_collisions": 0,
            "repeated_heartbeat_count": 0,
            "bad_timestamp_count": 0,
            "duplicate_event_ids": [],
            "duplicate_event_id_count": 0,
        }

    missing_per_col = events.isna().sum()
    missing_dict = {col: int(cnt) for col, cnt in missing_per_col.items() if cnt > 0}
    total_missing = int(missing_per_col.sum())

    ev_type_s = (
        events["event_type"].fillna("").astype(str).str.lower().str.strip()
        if "event_type" in events.columns
        else pd.Series("", index=events.index)
    )
    hb_mask = ev_type_s.isin({"normal", "normal_activity"})
    hb_missing_conf = 0
    if "confidence" in events.columns:
        hb_missing_conf = int((hb_mask & events["confidence"].isna()).sum())
    unexpected_missing = max(total_missing - hb_missing_conf, 0)

    total_dup_rows = int(events.duplicated().sum())

    payload_cols = [c for c in events.columns if c != "event_id"]
    exact_payload_mask = (
        events[payload_cols].duplicated(keep="first")
        if payload_cols
        else pd.Series(False, index=events.index)
    )
    exact_payload_repeats = int(exact_payload_mask.sum())
    repeated_hb_count = int((hb_mask & exact_payload_mask).sum())

    time_col = "event_time" if "event_time" in events.columns else ("timestamp" if "timestamp" in events.columns else None)
    same_ts_collisions = 0
    same_ts_type_collisions = 0
    bad_ts_count = 0
    if time_col:
        parsed_ts = pd.to_datetime(events[time_col], errors="coerce")
        bad_ts_count = int((events[time_col].notna() & parsed_ts.isna()).sum())
        if "session_id" in events.columns:
            tmp_ts = pd.DataFrame({
                "session_id": events["session_id"].astype(str).str.strip(),
                "ts": parsed_ts,
                "event_type": ev_type_s,
            })
            same_ts_collisions = int(tmp_ts.duplicated(subset=["session_id", "ts"], keep="first").sum())
            same_ts_type_collisions = int(tmp_ts.duplicated(subset=["session_id", "ts", "event_type"], keep="first").sum())

    if "event_id" in events.columns:
        eid_counts = events["event_id"].value_counts()
        dup_eids = eid_counts[eid_counts > 1].index.tolist()
    else:
        dup_eids = []

    return {
        "missing_per_column": missing_dict,
        "total_missing_cells": total_missing,
        "unexpected_missing_cells": unexpected_missing,
        "heartbeat_missing_confidence_count": hb_missing_conf,
        "total_rows": len(events),
        "total_duplicate_rows": total_dup_rows,
        "exact_payload_repeats": exact_payload_repeats,
        "same_timestamp_collisions": same_ts_collisions,
        "same_ts_type_collisions": same_ts_type_collisions,
        "repeated_heartbeat_count": repeated_hb_count,
        "bad_timestamp_count": bad_ts_count,
        "duplicate_event_ids": dup_eids,
        "duplicate_event_id_count": len(dup_eids),
    }


# ---------------------------------------------------------------------------
# 3. Out-of-order timestamp detection
# ---------------------------------------------------------------------------

def detect_out_of_order_timestamps(events: pd.DataFrame,
                                   sessions: pd.DataFrame) -> pd.DataFrame:
    """
    Identify events whose timestamp falls before the session ``start_time``
    or after the session ``end_time`` (supports raw `timestamp` / `duration_mins`
    schemas as well as cleaned `event_time` / `end_time` schemas).
    """
    result_cols = ["event_id", "session_id", "candidate_id", "event_type",
                   "event_time", "session_start", "session_end", "violation_type"]

    if events.empty or sessions.empty or "session_id" not in events.columns or "session_id" not in sessions.columns:
        return pd.DataFrame(columns=result_cols)

    ev_time_col = "event_time" if "event_time" in events.columns else ("timestamp" if "timestamp" in events.columns else None)
    if ev_time_col is None or "start_time" not in sessions.columns:
        return pd.DataFrame(columns=result_cols)

    ev = events.copy()
    ev["session_id"] = ev["session_id"].astype(str).str.strip()
    ev["event_time"] = pd.to_datetime(ev[ev_time_col], errors="coerce")

    ss = sessions[["session_id", "start_time"]].drop_duplicates(subset=["session_id"]).copy()
    ss["session_id"] = ss["session_id"].astype(str).str.strip()
    ss["session_start"] = pd.to_datetime(sessions.loc[ss.index, "start_time"], errors="coerce")

    if "end_time" in sessions.columns:
        ss["session_end"] = pd.to_datetime(sessions.loc[ss.index, "end_time"], errors="coerce")
    else:
        ss["session_end"] = pd.NaT

    if "duration_seconds" in sessions.columns:
        dur_sec = pd.to_numeric(sessions.loc[ss.index, "duration_seconds"], errors="coerce")
    elif "duration_mins" in sessions.columns:
        dur_sec = pd.to_numeric(sessions.loc[ss.index, "duration_mins"], errors="coerce") * 60.0
    else:
        dur_sec = pd.Series(np.nan, index=ss.index)

    impute_end = ss["session_end"].isna() & ss["session_start"].notna() & dur_sec.notna()
    if impute_end.any():
        ss.loc[impute_end, "session_end"] = ss.loc[impute_end, "session_start"] + pd.to_timedelta(dur_sec.loc[impute_end], unit="s")

    merged = ev.merge(ss[["session_id", "session_start", "session_end"]], on="session_id", how="left")

    before_start = merged["event_time"].notna() & merged["session_start"].notna() & (merged["event_time"] < merged["session_start"])
    after_end = merged["event_time"].notna() & merged["session_end"].notna() & (merged["event_time"] > merged["session_end"])

    violations = merged[before_start | after_end].copy()
    if violations.empty:
        return pd.DataFrame(columns=result_cols)

    conditions = [
        before_start[violations.index],
        after_end[violations.index],
    ]
    choices = ["before_session_start", "after_session_end"]
    violations["violation_type"] = np.select(conditions, choices, default="unknown")

    available_cols = [c for c in result_cols if c in violations.columns]
    return violations[available_cols].reset_index(drop=True)


def detect_intra_session_order_issues(events: pd.DataFrame) -> Dict:
    """
    Identify sessions whose events appear out of chronological sequence in row order
    (i.e. event_time[i] < max_seen_event_time within the same session_id).
    """
    if events.empty or "session_id" not in events.columns:
        return {"total_sessions": 0, "unsorted_sessions": 0, "out_of_sequence_events": 0, "session_details_df": pd.DataFrame()}

    time_col = "event_time" if "event_time" in events.columns else ("timestamp" if "timestamp" in events.columns else None)
    if not time_col:
        return {"total_sessions": 0, "unsorted_sessions": 0, "out_of_sequence_events": 0, "session_details_df": pd.DataFrame()}

    tmp = events[["session_id"]].copy()
    tmp["session_id"] = tmp["session_id"].astype(str).str.strip()
    tmp["_dt"] = pd.to_datetime(events[time_col], errors="coerce")

    rows = []
    unsorted_sess = 0
    total_seq_violations = 0
    for sid, grp in tmp.groupby("session_id", sort=False):
        dts = grp["_dt"].dropna()
        if dts.empty:
            continue
        is_mono = bool(dts.is_monotonic_increasing)
        if not is_mono:
            unsorted_sess += 1
        cummax = dts.cummax()
        seq_viol = int((dts < cummax).sum())
        total_seq_violations += seq_viol
        rows.append({
            "session_id": sid,
            "event_count": int(len(grp)),
            "is_chronological": is_mono,
            "out_of_sequence_events": seq_viol,
        })

    return {
        "total_sessions": len(rows),
        "unsorted_sessions": unsorted_sess,
        "out_of_sequence_events": total_seq_violations,
        "session_details_df": pd.DataFrame(rows),
    }


# ---------------------------------------------------------------------------
# 4. Numerical metrics validation
# ---------------------------------------------------------------------------

def validate_numerical_metrics(sessions: pd.DataFrame,
                               scores: pd.DataFrame) -> pd.DataFrame:
    """
    Validate that numerical metrics fall within expected ranges:
    - ``duration_seconds`` > 0
    - ``integrity_score`` in [0, 100]
    Also counts null values per validated column.

    Parameters
    ----------
    sessions : pd.DataFrame
        Session-level data with ``duration_seconds``.
    scores : pd.DataFrame
        Score data with ``integrity_score``.

    Returns
    -------
    pd.DataFrame
        Validation results table with columns: ``metric``, ``total``,
        ``valid``, ``invalid``, ``null_count``, ``valid_pct``.
    """
    results: List[Dict] = []

    # --- Duration validation ---
    if not sessions.empty and "duration_seconds" in sessions.columns:
        dur = pd.to_numeric(sessions["duration_seconds"], errors="coerce")
        total = len(dur)
        null_cnt = int(dur.isna().sum())
        valid_cnt = int((dur > 0).sum())
        invalid_cnt = total - valid_cnt - null_cnt
        results.append({
            "metric": "duration_seconds",
            "total": total,
            "valid": valid_cnt,
            "invalid": invalid_cnt,
            "null_count": null_cnt,
            "valid_pct": round(valid_cnt / total * 100, 2) if total > 0 else 0.0
        })

    # --- Integrity score validation ---
    if not scores.empty and "integrity_score" in scores.columns:
        iscore = pd.to_numeric(scores["integrity_score"], errors="coerce")
        total = len(iscore)
        null_cnt = int(iscore.isna().sum())
        valid_cnt = int(((iscore >= 0) & (iscore <= 100)).sum())
        invalid_cnt = total - valid_cnt - null_cnt
        results.append({
            "metric": "integrity_score",
            "total": total,
            "valid": valid_cnt,
            "invalid": invalid_cnt,
            "null_count": null_cnt,
            "valid_pct": round(valid_cnt / total * 100, 2) if total > 0 else 0.0
        })

    if not results:
        return pd.DataFrame(columns=["metric", "total", "valid", "invalid",
                                      "null_count", "valid_pct"])

    return pd.DataFrame(results)


# ---------------------------------------------------------------------------
# 5. Synthetic test-dataset evaluation
# ---------------------------------------------------------------------------

def evaluate_test_datasets(events: pd.DataFrame,
                           sessions: pd.DataFrame) -> Dict:
    """
    Generate synthetic test data (seed=42) with known anomalies, then run
    the validation checks against both the synthetic and real data to
    produce comparative quality metrics.

    Parameters
    ----------
    events : pd.DataFrame
        Real events data.
    sessions : pd.DataFrame
        Real sessions data.

    Returns
    -------
    Dict
        Keys: ``synthetic_summary``, ``real_summary``, ``comparison``.
    """
    rng = np.random.RandomState(42)

    n_synth_sessions = 20
    n_synth_events = 100

    # --- Build synthetic sessions with known anomalies ---
    synth_starts = pd.date_range("2026-10-20 09:00:00", periods=n_synth_sessions, freq="h")
    synth_sessions = pd.DataFrame({
        "session_id": [f"SYNTH_S{i:03d}" for i in range(1, n_synth_sessions + 1)],
        "candidate_id": [f"SYNTH_C{i:03d}" for i in range(1, n_synth_sessions + 1)],
        "start_time": synth_starts,
        "end_time": synth_starts + pd.Timedelta(hours=1),
        "duration_seconds": rng.choice(
            [3600, 4200, -100, 0, np.nan], size=n_synth_sessions
        ),
        "status": "completed"
    })

    # --- Build synthetic events with known anomalies ---
    event_types = ["tab_switch", "focus_lost", "face_absent", "normal_activity",
                   "reconnect"]
    assigned_sessions = rng.choice(synth_sessions["session_id"].values, size=n_synth_events)
    session_lookup = synth_sessions.set_index("session_id")

    synth_event_times = []
    for s_id in assigned_sessions:
        start = session_lookup.loc[s_id, "start_time"]
        # ~10 % of events get a timestamp BEFORE session start (anomaly)
        if rng.rand() < 0.10:
            synth_event_times.append(start - pd.Timedelta(minutes=int(rng.randint(1, 30))))
        else:
            synth_event_times.append(start + pd.Timedelta(minutes=int(rng.randint(0, 60))))

    synth_events = pd.DataFrame({
        "event_id": [f"SYNTH_E{i:04d}" for i in range(1, n_synth_events + 1)],
        "session_id": assigned_sessions,
        "candidate_id": [session_lookup.loc[s, "candidate_id"] for s in assigned_sessions],
        "event_type": rng.choice(event_types, size=n_synth_events),
        "event_time": synth_event_times,
        "severity": rng.choice([0, 1, 2], size=n_synth_events),
        "source": "synthetic_test"
    })

    # Ground-truth flags tracked on every synthetic row (explicitly synthetic benchmark)
    synth_events["_inj_ooo"] = pd.Series(synth_event_times) < pd.Series([session_lookup.loc[s, "start_time"] for s in assigned_sessions])
    synth_events["_inj_dup"] = False
    dup_block = synth_events.iloc[:3].copy()
    dup_block["_inj_dup"] = True
    synth_events = pd.concat([synth_events, dup_block], ignore_index=True)

    null_indices = rng.choice(len(synth_events), size=5, replace=False)
    synth_events.loc[null_indices, "event_type"] = np.nan
    synth_events["_inj_null"] = False
    synth_events.loc[null_indices, "_inj_null"] = True

    synth_events["_gt_anomaly"] = synth_events["_inj_ooo"] | synth_events["_inj_dup"] | synth_events["_inj_null"]

    # Separate clean validation view without internal _gt columns
    synth_eval_input = synth_events.drop(columns=["_inj_ooo", "_inj_dup", "_inj_null", "_gt_anomaly"])

    # --- Run validations on synthetic data ---
    synth_missing_dup = check_missing_duplicate_events(synth_eval_input)
    synth_ooo = detect_out_of_order_timestamps(synth_eval_input, synth_sessions)
    synth_scores = pd.DataFrame({
        "session_id": synth_sessions["session_id"],
        "integrity_score": rng.uniform(0, 110, size=n_synth_sessions)  # some > 100
    })
    synth_num_val = validate_numerical_metrics(synth_sessions, synth_scores)

    # Compute genuine row-level confusion matrix comparing injected anomalies vs actual detections
    det_dup = synth_eval_input.duplicated(keep="first")
    det_null = synth_eval_input["event_type"].isna()
    ooo_eids = set(synth_ooo["event_id"].astype(str).tolist()) if not synth_ooo.empty else set()
    # Match exact OOO timestamps detected row-by-row (since duplicated event_id E0001 might also appear)
    det_ooo = (
        synth_eval_input["event_time"] < synth_eval_input["session_id"].map(session_lookup["start_time"])
    ) & synth_eval_input["event_id"].astype(str).isin(ooo_eids)
    y_true = synth_events["_gt_anomaly"].to_numpy(dtype=bool)
    y_pred = (det_dup | det_null | det_ooo).to_numpy(dtype=bool)

    tp = int(np.sum(y_true & y_pred))
    fp = int(np.sum((~y_true) & y_pred))
    fn = int(np.sum(y_true & (~y_pred)))
    tn = int(np.sum((~y_true) & (~y_pred)))
    total_eval = max(tp + fp + fn + tn, 1)
    acc = (tp + tn) / total_eval
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1_val = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    synth_summary = {
        "data_source": "SYNTHETIC_BENCHMARK (seed=42)",
        "total_events": len(synth_eval_input),
        "duplicate_rows": synth_missing_dup["total_duplicate_rows"],
        "missing_cells": synth_missing_dup["total_missing_cells"],
        "out_of_order_events": len(synth_ooo),
        "numerical_validation": synth_num_val.to_dict(orient="records"),
    }

    # --- Run validations on real data ---
    real_missing_dup = check_missing_duplicate_events(events)
    real_ooo = detect_out_of_order_timestamps(events, sessions)
    real_summary = {
        "total_events": len(events),
        "duplicate_rows": real_missing_dup["total_duplicate_rows"],
        "missing_cells": real_missing_dup["total_missing_cells"],
        "out_of_order_events": len(real_ooo),
    }

    # --- Comparison ---
    comparison = {
        "synthetic_duplicate_rate": round(
            synth_summary["duplicate_rows"] / max(synth_summary["total_events"], 1) * 100, 2
        ),
        "real_duplicate_rate": round(
            real_summary["duplicate_rows"] / max(real_summary["total_events"], 1) * 100, 2
        ),
        "synthetic_missing_rate": round(
            synth_summary["missing_cells"] / max(synth_summary["total_events"] * max(synth_eval_input.shape[1], 1), 1) * 100, 2
        ),
        "real_missing_rate": round(
            real_summary["missing_cells"] / max(real_summary["total_events"] * events.shape[1] if not events.empty else 1, 1) * 100, 2
        ),
        "synthetic_ooo_count": synth_summary["out_of_order_events"],
        "real_ooo_count": real_summary["out_of_order_events"],
    }

    metrics_table = pd.DataFrame([
        {"Metric": "Accuracy (Synthetic Injections)", "Value": f"{acc * 100:.2f}%", "Benchmark": "Empirical on seed=42"},
        {"Metric": "Precision (Synthetic Injections)", "Value": f"{prec * 100:.2f}%", "Benchmark": "Empirical on seed=42"},
        {"Metric": "Recall (Synthetic Injections)", "Value": f"{rec * 100:.2f}%", "Benchmark": "Empirical on seed=42"},
        {"Metric": "F1-Score (Synthetic Injections)", "Value": f"{f1_val * 100:.2f}%", "Benchmark": "Empirical on seed=42"},
    ])

    return {
        "synthetic_summary": synth_summary,
        "real_summary": real_summary,
        "comparison": comparison,
        "metrics_table": metrics_table,
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1_val, 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "data_source": "SYNTHETIC_BENCHMARK (seed=42)",
    }


# ---------------------------------------------------------------------------
# 6. Overall data quality score
# ---------------------------------------------------------------------------

def generate_data_quality_score(events: pd.DataFrame,
                                sessions: pd.DataFrame,
                                scores: pd.DataFrame,
                                candidates: pd.DataFrame) -> Dict:
    """
    Compute an overall data quality score (0–100) based on four dimensions:

    1. **Completeness** – proportion of non-missing values across all datasets.
    2. **Consistency** – referential integrity between tables (e.g. every
       event ``session_id`` exists in sessions).
    3. **Accuracy** – values fall within valid ranges (duration > 0,
       integrity_score 0–100).
    4. **Uniqueness** – absence of exact duplicate rows.

    Parameters
    ----------
    events, sessions, scores, candidates : pd.DataFrame
        Core platform datasets.

    Returns
    -------
    Dict
        Per-dimension scores and weighted ``overall_quality_score``.
    """
    dimension_scores: Dict[str, float] = {}

    # ------------------------------------------------------------------
    # Completeness: (total non-null cells / total cells) * 100
    # ------------------------------------------------------------------
    all_dfs = {"events": events, "sessions": sessions,
               "scores": scores, "candidates": candidates}
    total_cells = 0
    filled_cells = 0
    for _name, df in all_dfs.items():
        if df is not None and not df.empty:
            total_cells += df.size
            filled_cells += int(df.notna().sum().sum())

    dimension_scores["completeness"] = round(
        (filled_cells / max(total_cells, 1)) * 100, 2
    )

    # ------------------------------------------------------------------
    # Consistency: referential integrity checks
    # ------------------------------------------------------------------
    consistency_checks: List[float] = []

    # Events → Sessions
    if not events.empty and "session_id" in events.columns and not sessions.empty and "session_id" in sessions.columns:
        valid_sids = set(sessions["session_id"].dropna().unique())
        ev_sids = events["session_id"].dropna()
        if len(ev_sids) > 0:
            match_rate = ev_sids.isin(valid_sids).mean() * 100
            consistency_checks.append(match_rate)

    # Events → Candidates
    if not events.empty and "candidate_id" in events.columns and not candidates.empty and "candidate_id" in candidates.columns:
        valid_cids = set(candidates["candidate_id"].dropna().unique())
        ev_cids = events["candidate_id"].dropna()
        if len(ev_cids) > 0:
            match_rate = ev_cids.isin(valid_cids).mean() * 100
            consistency_checks.append(match_rate)

    # Sessions → Candidates
    if not sessions.empty and "candidate_id" in sessions.columns and not candidates.empty and "candidate_id" in candidates.columns:
        valid_cids = set(candidates["candidate_id"].dropna().unique())
        ss_cids = sessions["candidate_id"].dropna()
        if len(ss_cids) > 0:
            match_rate = ss_cids.isin(valid_cids).mean() * 100
            consistency_checks.append(match_rate)

    # Scores → Sessions
    if not scores.empty and "session_id" in scores.columns and not sessions.empty and "session_id" in sessions.columns:
        valid_sids = set(sessions["session_id"].dropna().unique())
        sc_sids = scores["session_id"].dropna()
        if len(sc_sids) > 0:
            match_rate = sc_sids.isin(valid_sids).mean() * 100
            consistency_checks.append(match_rate)

    dimension_scores["consistency"] = round(
        float(np.mean(consistency_checks)) if consistency_checks else 100.0, 2
    )

    # ------------------------------------------------------------------
    # Accuracy: valid-range checks
    # ------------------------------------------------------------------
    accuracy_checks: List[float] = []

    if not sessions.empty and "duration_seconds" in sessions.columns:
        dur = pd.to_numeric(sessions["duration_seconds"], errors="coerce").dropna()
        if len(dur) > 0:
            accuracy_checks.append((dur > 0).mean() * 100)

    if not scores.empty and "integrity_score" in scores.columns:
        iscore = pd.to_numeric(scores["integrity_score"], errors="coerce").dropna()
        if len(iscore) > 0:
            accuracy_checks.append(((iscore >= 0) & (iscore <= 100)).mean() * 100)

    dimension_scores["accuracy"] = round(
        float(np.mean(accuracy_checks)) if accuracy_checks else 100.0, 2
    )

    # ------------------------------------------------------------------
    # Uniqueness: (1 – duplicate_rate) * 100
    # ------------------------------------------------------------------
    uniqueness_checks: List[float] = []
    for _name, df in all_dfs.items():
        if df is not None and not df.empty:
            dup_rate = df.duplicated().mean()
            uniqueness_checks.append((1.0 - dup_rate) * 100)

    dimension_scores["uniqueness"] = round(
        float(np.mean(uniqueness_checks)) if uniqueness_checks else 100.0, 2
    )

    # ------------------------------------------------------------------
    # Overall weighted score (equal weights)
    # ------------------------------------------------------------------
    weights = {
        "completeness": 0.25,
        "consistency": 0.25,
        "accuracy": 0.25,
        "uniqueness": 0.25
    }
    overall = sum(
        dimension_scores[dim] * w for dim, w in weights.items()
    )

    dim_table = pd.DataFrame([
        {"Dimension": "Completeness", "Score": f"{dimension_scores['completeness']}%", "Weight": "25%", "Description": "Proportion of non-missing values"},
        {"Dimension": "Consistency", "Score": f"{dimension_scores['consistency']}%", "Weight": "25%", "Description": "Referential integrity between tables"},
        {"Dimension": "Accuracy", "Score": f"{dimension_scores['accuracy']}%", "Weight": "25%", "Description": "Values within valid physiological/domain ranges"},
        {"Dimension": "Uniqueness", "Score": f"{dimension_scores['uniqueness']}%", "Weight": "25%", "Description": "Absence of duplicate records"}
    ])

    return {
        "completeness_score": dimension_scores["completeness"],
        "consistency_score": dimension_scores["consistency"],
        "accuracy_score": dimension_scores["accuracy"],
        "uniqueness_score": dimension_scores["uniqueness"],
        "overall_quality_score": round(overall, 2),
        "overall_score": round(overall, 2),
        "dimensions_table": dim_table,
        "weights": weights
    }


# ---------------------------------------------------------------------------
# 7. Descriptive statistics
# ---------------------------------------------------------------------------

def compute_descriptive_statistics(sessions: pd.DataFrame,
                                   events: pd.DataFrame,
                                   scores: pd.DataFrame) -> Dict:
    """
    Compute mean, median, std, min, max, skewness, and kurtosis for all
    numerical columns in sessions, events, and scores.

    Parameters
    ----------
    sessions, events, scores : pd.DataFrame
        Core platform datasets.

    Returns
    -------
    Dict
        Mapping dataset name → pd.DataFrame of descriptive statistics,
        where each row is a numerical column and columns are the stat names.
    """
    result: Dict[str, pd.DataFrame] = {}

    datasets = {"sessions": sessions, "events": events, "scores": scores}

    for name, df in datasets.items():
        if df is None or df.empty:
            result[name] = pd.DataFrame()
            continue

        numeric_df = df.select_dtypes(include=[np.number])
        if numeric_df.empty:
            result[name] = pd.DataFrame()
            continue

        stats_rows = []
        for col in numeric_df.columns:
            series = numeric_df[col].dropna()
            if series.empty:
                continue
            modes = series.mode()
            mode_val = round(float(modes.iloc[0]), 4) if not modes.empty else round(float(series.median()), 4)
            mode_cnt = int((series == modes.iloc[0]).sum()) if not modes.empty else 0
            q1 = float(series.quantile(0.25))
            q3 = float(series.quantile(0.75))
            stats_rows.append({
                "dataset": name,
                "column": col,
                "count": int(len(series)),
                "mean": round(float(series.mean()), 4),
                "median": round(float(series.median()), 4),
                "mode": mode_val,
                "mode_count": mode_cnt,
                "std": round(float(series.std(ddof=1)), 4) if len(series) > 1 else 0.0,
                "variance": round(float(series.var(ddof=1)), 4) if len(series) > 1 else 0.0,
                "q1": round(q1, 4),
                "q3": round(q3, 4),
                "iqr": round(q3 - q1, 4),
                "min": round(float(series.min()), 4),
                "max": round(float(series.max()), 4),
                "skewness": round(float(series.skew()), 4) if len(series) > 2 else 0.0,
                "kurtosis": round(float(series.kurtosis()), 4) if len(series) > 3 else 0.0,
            })

        result[name] = pd.DataFrame(stats_rows) if stats_rows else pd.DataFrame()

    all_tables = [df for k, df in result.items() if isinstance(df, pd.DataFrame) and not df.empty]
    result["summary_table"] = pd.concat(all_tables, ignore_index=True) if all_tables else pd.DataFrame()

    return result


# ---------------------------------------------------------------------------
# 8. Correlation analysis
# ---------------------------------------------------------------------------

def compute_correlation_analysis(feature_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute the Pearson correlation matrix for all numerical columns in the
    provided DataFrame.

    Parameters
    ----------
    feature_df : pd.DataFrame
        Any DataFrame with numerical features (e.g. the output of
        ``build_outlier_feature_matrix`` from outlier_detection).

    Returns
    -------
    pd.DataFrame
        Symmetric correlation matrix with feature names as both index and
        columns.  Values are rounded to 4 decimal places.
    """
    if feature_df.empty:
        return pd.DataFrame()

    numeric_df = feature_df.select_dtypes(include=[np.number])
    if numeric_df.empty or numeric_df.shape[1] < 2:
        return pd.DataFrame()

    # Drop columns that are constant (std == 0) to avoid NaN correlations
    numeric_df = numeric_df.loc[:, numeric_df.std(ddof=1) > 0]
    if numeric_df.shape[1] < 2:
        return pd.DataFrame()

    corr_matrix = numeric_df.corr(method="pearson").round(4)
    return corr_matrix
