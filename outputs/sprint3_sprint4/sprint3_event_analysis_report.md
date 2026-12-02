# Sprint 3 – Event Analysis Validation Report (Team 4: Data Science)

> **Validation Integrity:** Original CSVs in `data/` and `data/external/` untouched (`SHA-256 Originals Intact: True`). All metrics are directly calculated from CSV files; synthetic datasets are explicitly labeled.

## 1. Task-by-Task Validation Matrix (Tasks 1–10)

| Task | Status | Actual Results | Issues Found & Applied Correction |
| --- | --- | --- | --- |
| 1. Total events & counts by event_type | Completed (Fixed External Category Coverage) | External: 3,747 across 6 types (normal=2,737, focus_lost=568, audio_detected=180, face_absent=129, multiple_faces=67, unauthorized_device=66). Primary [SYNTHETIC]: 452 across 5 types. | `analyze_event_distributions` initially omitted audio_detected (180), multiple_faces (67), and unauthorized_device (66) from `specific_counts`/`specific_summary_df`; corrected to cover all 8 normalized & raw categories. |
| 2. Session-wise event frequency | Completed | External: 150 sessions, min=10, median=25.5, mean=24.98, max=40 (sum=3,747). Primary [SYNTHETIC]: 100 sessions, min=1, median=5.0, mean=4.52, max=8 (sum=452). | `compute_session_metrics` reported only raw counts; paired with `session_event_features` (`data_validation.py`) to report raw vs. unique payload vs. non-heartbeat counts separately. |
| 3. Identify duplicate event records | Completed (Expanded Collision Awareness) | 0 exact full-row duplicates & 0 duplicate `event_id`s in both datasets; 174 identical non-ID payload repeats in External (0 in Primary). All distinct `event_id`s preserved. | `check_missing_duplicate_events` checked only exact row/ID duplicates; expanded to also report `exact_payload_repeats` and `repeated_heartbeat_count` without deleting rows. |
| 4. Same-timestamp event collisions | Completed (Fixed Reporting in statistical_validation) | External: 306 same-second repeats, 181 same (session, ts, type) repeats (174 repeated heartbeats + 7 non-heartbeat). Primary [SYNTHETIC]: 0 collisions. | `check_missing_duplicate_events` omitted same-timestamp collision metrics; added `same_timestamp_collisions`, `same_ts_type_collisions`, and `repeated_heartbeat_count`. |
| 5. Detect missing event values | Completed (Added Heartbeat Confidence Separation) | Primary: 0 missing cells. External: 2,737 null `confidence` cells, 100% on `normal` heartbeats (`heartbeat_missing_confidence_count=2737`), `unexpected_missing_cells=0`. | `check_missing_duplicate_events` previously flagged all 2,737 heartbeat `NaN`s identically to missing data; added separate tracking for `heartbeat_missing_confidence_count` vs. `unexpected_missing_cells`. |
| 6. Incorrect / unparseable timestamps | Completed (Fixed Raw Schema Support) | External: 0 invalid timestamps out of 3,747; Primary [SYNTHETIC]: 0 invalid out of 452 (`bad_timestamp_count=0`). | `detect_out_of_order_timestamps` silently returned empty on raw External CSVs (`timestamp` vs `event_time`, `duration_mins` without `end_time`); updated to handle both raw and cleaned schemas. |
| 7. Out-of-order events within each session | Completed (Added Intra-Session Sequence Validator) | Out-of-window (`<start` or `>end`): 0 in both datasets. Intra-session unsorted raw CSV row order: External 150/150 sessions (3200 seq violations); Primary 79/100 sessions (255 seq violations). Post-sort: 0 unsorted sessions. | `detect_out_of_order_timestamps` only checked `[start_time, end_time]` window bounds, missing intra-session disorder (`79/100` Primary & `150/150` External); added `detect_intra_session_order_issues`. |
| 8. Event frequency & distribution analysis | Completed | Chi-square uniformity rejected in both: External chi2=8857.7702 (df=5, p=0.0); Primary [SYNTHETIC] chi2=123.9735 (df=4, p=0.0). | Note: Primary `data/events.csv` natively labels `tab_switch` as Severity 2 while `SEVERITY_DEFAULT_MAP` uses Severity 1; preserved CSV severity during ingestion and documented specification difference. |
| 9. Event summary tables & PNG visualizations | Completed | Generated `sprint3_event_summary.csv`, `sprint3_event_analysis_report.md`, and 3 PNG charts under `outputs/sprint3_sprint4/charts/`. | Added reproducible matplotlib PNG exporter alongside Streamlit Plotly dashboards. |
| 10. Validate all calculations against original CSVs | Completed | Original CSV SHA-256 unchanged (`originals_intact=True`); `len(raw_events) == sum(category_counts) == sum(session_totals)` holds cleanly (`3,747` External, `452` Primary). | Zero destructive row drops; all `event_id`s preserved. |

## 2. Issues Identified During Code Inspection & Applied Fixes

1. **`src/event_analysis.py` (`analyze_event_distributions`):** Previously only populated 5 legacy keys (`normal_activity`, `tab_switch`, `focus_lost`, `face_absent`, `reconnect`) in `specific_counts`, omitting `audio_detected` (`180`), `multiple_faces` (`67`), and `unauthorized_device` (`66`) on `data/external/events.csv`. **Fixed** to support both raw external aliases and normalized categories across all 8 event vectors.
2. **`src/statistical_validation.py` (`check_missing_duplicate_events`):** Previously missed same-timestamp collisions and confused `2,737` heartbeat `NaN` confidence cells with missingness corruption. **Fixed** to also compute `same_timestamp_collisions`, `same_ts_type_collisions`, `exact_payload_repeats`, `repeated_heartbeat_count`, `heartbeat_missing_confidence_count`, and `unexpected_missing_cells` without dropping any rows.
3. **`src/statistical_validation.py` (`detect_out_of_order_timestamps` & `detect_intra_session_order_issues`):** Failed silently on raw `data/external/` schemas (`timestamp` / `duration_mins` without `end_time`) and missed intra-session row sequence disorder (`150/150` External sessions, `79/100` Primary sessions). **Fixed** raw schema reconstruction and added intra-session chronological validation.

## 3. Empirical Results — External Production Telemetry (`data/external/events.csv`, N=3,747)

| event_type | count | percentage |
| --- | --- | --- |
| normal_activity | 2737 | 73.05 |
| focus_lost | 568 | 15.16 |
| audio_detected | 180 | 4.8 |
| face_absent | 129 | 3.44 |
| multiple_faces | 67 | 1.79 |
| unauthorized_device | 66 | 1.76 |

### Severity Breakdown (External) & Non-Destructive Collision Summary

| severity_code | count | severity_label | percentage |
| --- | --- | --- | --- |
| 0 | 2737 | Normal (Tier 0) | 73.05 |
| 1 | 748 | Warning (Tier 1) | 19.96 |
| 2 | 262 | Critical (Tier 2) | 6.99 |

| dataset | event_type_raw | raw_event_count | identical_payload_repeats | same_ts_type_repeats | repeated_heartbeat_count | unique_payload_count | unique_ts_type_count |
| --- | --- | --- | --- | --- | --- | --- | --- |
| external events.csv | left_seat | 129 | 0 | 1 | 0 | 129 | 128 |
| external events.csv | looking_away | 568 | 0 | 6 | 0 | 568 | 562 |
| external events.csv | multiple_persons | 67 | 0 | 0 | 0 | 67 | 67 |
| external events.csv | normal | 2737 | 174 | 174 | 174 | 2563 | 2563 |
| external events.csv | phone_detected | 66 | 0 | 0 | 0 | 66 | 66 |
| external events.csv | talking | 180 | 0 | 0 | 0 | 180 | 180 |

## 4. Empirical Results — Primary Baseline / Synthetic Demo (`data/events.csv`, N=452 — `[SYNTHETIC_DEMO]`)

| event_type | count | percentage |
| --- | --- | --- |
| normal_activity | 164 | 36.28 |
| tab_switch | 113 | 25.0 |
| focus_lost | 93 | 20.58 |
| face_absent | 55 | 12.17 |
| reconnection | 27 | 5.97 |

## 5. Generated Charts (PNG)

- [sprint3_event_type_distribution.png](charts/sprint3_event_type_distribution.png)
- [sprint3_session_frequency_and_collisions.png](charts/sprint3_session_frequency_and_collisions.png)
- [sprint3_hourly_and_order_audit.png](charts/sprint3_hourly_and_order_audit.png)
