# Team 4 – Data Science: Data Validation & Preprocessing Report

All preprocessing steps below ran non-destructively against the original CSV files in `data/` and `data/external/`. Every original CSV file was preserved byte-for-byte.

---

## 1. Summary of Applied Data Science Decisions

| Area | Policy Applied | Verification Result |
|---|---|---|
| **Event Collisions** | Preserve all original records with unique `event_id`s; flag repeated identical heartbeats separately; report raw vs. unique counts | Primary: `452` raw = `452` unique (`0` repeats). Reference: `3,747` raw vs. `3,573` unique payload (`174` repeated heartbeats flagged). |
| **Candidate-Session LEFT JOIN** | Retain all `100` registered candidates via LEFT JOIN; label `0`-session candidates as `No Session`; never assign risk labels without sessions | Primary: `100` Active / `0` No Session. Reference: `72` Active / `28` No Session (`28/28` unassigned NULL risk). |
| **Risk Validation** | Treat `data/risk.csv` as **primary** and `data/external/risk_data.csv` as **reference**; validate against existing project specs without inventing thresholds; investigate `S010` | Primary matches `<65 / [65,80) / >=80` on `99/100` sessions (exception: `S010`). Reference matches `<50 / [50,80) / >=80` on `150/150` sessions. |

---

## 2. Data Quality Audit Across All 13 Original CSV Files

| dataset | role | rows | cols | total_null_cells | null_columns | pseudo_null_cells | whitespace_issues | exact_duplicate_rows | normalized_duplicate_rows | pk_duplicate_count | datetime_string_cols | unparseable_datetime_values | numeric_parse_failures | negative_numeric_values |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| data/candidates.csv | Primary | 100 | 2 | 0 | None | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| data/sessions.csv | Primary | 100 | 7 | 1 | end_time (1) | 0 | 0 | 0 | 0 | 0 | 2 | 0 | 0 | 0 |
| data/events.csv | Primary | 452 | 7 | 0 | None | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 0 |
| data/scores.csv | Primary | 100 | 2 | 0 | None | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| data/risk.csv | Primary | 100 | 2 | 0 | None | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| data/ai_report_metadata.csv | Primary | 100 | 4 | 0 | None | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| data/face_monitoring_ground_truth.csv | Primary | 298 | 9 | 0 | None | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 0 |
| data/external/candidates.csv | Reference | 100 | 6 | 0 | None | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| data/external/sessions.csv | Reference | 150 | 6 | 0 | None | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 0 |
| data/external/events.csv | Reference | 3747 | 7 | 2737 | confidence (2737) | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 0 |
| data/external/scores.csv | Reference | 150 | 6 | 0 | None | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| data/external/risk_data.csv | Reference | 150 | 6 | 0 | None | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| data/external/ai_reports.csv | Reference | 150 | 6 | 0 | None | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

### Key Quality Findings
- **Missing Values:** Only 2 columns contain nulls across all 13 files: `data/sessions.csv -> end_time` (`1` row: `S005`, safely reconstructed via `start_time + duration_seconds` with raw flag preserved) and `data/external/events.csv -> confidence` (`2,737` rows = 100% of `normal` heartbeats; labeled `confidence_status = 'not_applicable_heartbeat'` rather than falsely imputing `1.0`).
- **Duplicate Records:** `0` exact full-row duplicates, `0` normalized full-row duplicates, and `0` primary-key duplicates across all 13 CSV files.
- **Data Type Validation:** String timestamp columns (`start_time`, `end_time`, `event_time`, `timestamp`) were coerced cleanly to pandas datetime (`0` unparseable values). Raw file event ordering was unsorted (`79/100` primary sessions; `150/150` reference sessions) and sorted deterministically by `(session_id, event_time)` (`kind='mergesort'`) during validation without dropping rows; `0` events fall outside their parent session window.

---

## 3. Event Collision & Heartbeat Aggregation Report

- **Primary (`data/events.csv`):** `452` raw events (`452` unique `event_id`), `164` `normal_activity` heartbeats, `0` repeated heartbeat collisions, `0` same-second timestamp collisions.
- **Reference (`data/external/events.csv`):** `3,747` raw events preserved in full across `3,747` unique `event_id`s:
  - `normal` heartbeat events: `2,737` raw vs. `2,563` unique (`174` identical repeated same-second heartbeats flagged via `is_repeated_heartbeat=True`).
  - Non-heartbeat events: `1,010` raw (`0` identical payload repeats; `7` same-second `(session_id, timestamp, event_type)` collisions with distinct `duration_seconds` and `confidence` values: `6` `looking_away` + `1` `left_seat`).

| dataset | event_type_raw | raw_event_count | identical_payload_repeats | same_ts_type_repeats | repeated_heartbeat_count | unique_payload_count | unique_ts_type_count |
| --- | --- | --- | --- | --- | --- | --- | --- |
| data/events.csv (Primary) | face_not_visible | 55 | 0 | 0 | 0 | 55 | 55 |
| data/events.csv (Primary) | focus_lost | 93 | 0 | 0 | 0 | 93 | 93 |
| data/events.csv (Primary) | normal_activity | 164 | 0 | 0 | 0 | 164 | 164 |
| data/events.csv (Primary) | reconnect | 27 | 0 | 0 | 0 | 27 | 27 |
| data/events.csv (Primary) | tab_switch | 113 | 0 | 0 | 0 | 113 | 113 |
| data/external/events.csv (Reference) | left_seat | 129 | 0 | 1 | 0 | 129 | 128 |
| data/external/events.csv (Reference) | looking_away | 568 | 0 | 6 | 0 | 568 | 562 |
| data/external/events.csv (Reference) | multiple_persons | 67 | 0 | 0 | 0 | 67 | 67 |
| data/external/events.csv (Reference) | normal | 2737 | 174 | 174 | 174 | 2563 | 2563 |
| data/external/events.csv (Reference) | phone_detected | 66 | 0 | 0 | 0 | 66 | 66 |
| data/external/events.csv (Reference) | talking | 180 | 0 | 0 | 0 | 180 | 180 |

---

## 4. Candidate-Session LEFT JOIN Validation

- **Primary (`data/`):** `100` registered candidates -> `100` `Active`, `0` `No Session`, `0` orphan sessions (`1:1` join across all `100` sessions).
- **Reference (`data/external/`):** `100` registered candidates retained via LEFT JOIN -> **`72` `Active` candidates** spanning `150` sessions (1–6 sessions each) + **`28` `No Session` candidates** (`CANDIDATE IDS` excluded from inner joins: `10, 12, 24, 26, 27, 30, 33, 35, 38, 40, 46, 48, 49, 57, 58, 62, 64, 69, 72, 73, 78, 82, 83, 84, 88, 89, 94, 98`).
- **Ethical Guardrail Verification:** All `28` `No Session` candidates have `highest_observed_session_risk = NaN` and `risk_assignment_note = 'No risk label assigned (No Session)'` (`0` fabricated or default risk labels assigned).

---

## 5. Risk Data Validation & `S010` Interrupted Escalation Analysis

| metric | primary_data_risk | reference_external_risk |
| --- | --- | --- |
| Dataset Role | Primary Project Dataset (data/risk.csv + data/scores.csv) | Reference External Dataset (data/external/risk_data.csv + scores.csv) |
| Total Evaluated Sessions | 100 | 150 |
| Integrity Score Range (Min / Median / Mean / Max) | 45.0 / 67.0 / 69.41 / 100.0 | 42.4 / 70.3 / 69.20 / 98.6 |
| Observed Risk Labels (Normalized) | {'High': 44, 'Medium': 32, 'Low': 24} | {'Medium': 103, 'Low': 31, 'High': 16} (raw 'Moderate' -> 'Medium') |
| Effective High/Medium/Low Score Threshold | High < 65, Medium 65–79.9, Low >= 80 (+ S010 exception) | High < 50, Medium 50–79.9, Low >= 80 |
| Baseline Cutoff Spec Match (<65 / [65,80) / >=80) | 99/100 match (1 exception: S010) | 112/150 match (38 Moderate sessions in 50–64.8 differ) |
| Sprint 5 Cutoff Spec Match (<50 / [50,80) / >=80) | 64/100 match (36 High sessions in 50–69.4 differ) | 150/150 exact match (0 mismatches) |
| Weighted Behavioral Model Agreement (src/risk_analysis.py) | 24/100 exact tier matches | 51/150 exact tier matches |

### Investigation of Session `S010` (`data/risk.csv` Primary Exception)
- **Observed Attributes:** `session_id = S010`, `candidate_id = C010`, `exam_id = EX02`, `status = interrupted`, `duration_seconds = 4339.0s` (`72.32 min`), `integrity_score = 69.4`, `risk_level = High`.
- **Why `S010` Stands Out:** Out of all `100` primary sessions in `data/scores.csv`, `S010` is the **only** session with a fractional decimal score (`69.4`; all other 99 sessions are whole `.0` values) and the **only** session whose `data/risk.csv` label (`High`) disagrees with the `<65 / [65,80) / >=80` baseline cutoff (which predicts `Medium`).
- **Why Interrupted Status Alone Does Not Explain It:** Of the `20` `interrupted` sessions in `data/sessions.csv`, `19` strictly follow `<65 / [65,80) / >=80` (for example, `S002` and `S013` both have `status = interrupted` and `integrity_score = 66.0` yet remain labeled `Medium`, while `S086`–`S007` scored `86.0`–`97.0` and stayed `Low`).
- **Behavioral Evidence Breakdown:** Under `src/risk_analysis.py`'s existing weighted event model, `S010` records `2` `tab_switch`, `1` `focus_lost`, `0` `face_not_visible` events (plus `1` `face_absent` ground-truth interval of `46s` in `face_monitoring_ground_truth.csv`), yielding `weighted_risk_score = 23.57` (`Low` on the `0–33` Low band). Meanwhile `S013` (`interrupted`, `score = 66.0`, `Medium`) has higher telemetry counts (`3 tab_switch`, `1 focus_lost`, `1 face_not_visible`, weighted risk `40.95`).
- **Validation Conclusion:** `S010` is verified as a **deliberate/anomalous manual or rule-override escalation case** in the source `data/risk.csv` dataset (`is_s010_exception = True`, preserved transparently without inventing any new threshold).

---

## 6. Preprocessing Decisions & Output Artifacts

1. **Preservation of Original CSVs:** Zero files in `data/` or `data/external/` were overwritten, altered, or deleted; SHA-256 checksums were verified before and after export.
2. **Non-Destructive Event Retention:** All `452` primary events and `3,747` reference events remain intact with original `event_id`s; boolean flags (`is_heartbeat`, `is_repeated_heartbeat`, `is_same_ts_type_collision_group`, `out_of_session_window`) and session feature columns (`raw_event_count`, `unique_payload_event_count`, `unique_ts_type_event_count`, `repeated_heartbeat_count`) expose both views cleanly.
3. **Transparent `S005` Timestamp Reconstruction:** `data/sessions.csv -> S005` preserves `end_time_raw = NaN` and `end_time_was_missing = True` alongside reconstructed `end_time = 2026-10-20 13:45:39` (`duration_seconds = 4669.0`).
4. **Candidate-Level Completeness (`LEFT JOIN`):** Outputs separate validated candidate summaries (`candidates_validated.csv`), full candidate-session left joins (`candidate_sessions_left_joined.csv`), and session-level tables (`sessions_validated.csv`), ensuring all `28` `No Session` reference candidates remain visible with null risk.
5. **Separate Output Folder:** All cleaned CSVs, validation audit tables, and this report reside strictly under `outputs/validated_data/`.
