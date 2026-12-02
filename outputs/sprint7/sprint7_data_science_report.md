# Sprint 7 – Team 4 Data Science: Advanced Visualization & Analytics Report

> **Scope & Governance:** Executed exclusively for **Team 4 – Data Science** using real project CSV datasets (`data/external/` and `data/`). No synthetic misconduct labels were created, no scoring thresholds or weights were invented, and **0** original CSV files were modified.

## 1. Executive Task Inspection & Implementation Status

Prior to updating, the existing dashboard (`app.py`, `src/sprint7_analytics.py`, `src/ui.py`) already had core Plotly charts, K-Means/PCA clustering, session comparison, event timeline scatter, and 3 CSV downloads, while missing: (a) cohort-level `factor_contribution` and timestamp `risk_trend` charts inside `app.py`, (b) dedicated Candidate-Level Analytics drill-down charts, (c) explicit **Observations vs. Assumptions** tabular separation, and (d) CSV downloads for K-Means clusters, risk review queue, and chronological timeline logs. All identified gaps have now been resolved.

| Sprint 7 Area | Feature | Status | Evidence |
| --- | --- | --- | --- |
| 1. Interactive Visualization | Plotly charts, KPIs, event/risk/score distributions | Completed | External N=150 sessions / 3747 events; Fallback N=100 sessions / 452 events |
| 2. Risk Visualization | Risk distribution, timestamp trends & factor contribution charts | Completed (Upgraded in app.py) | Added cohort factor_contribution + risk_trend (6 External daily buckets, 8 Fallback hourly buckets) + review queue |
| 3. Clustering Analysis | K-Means + StandardScaler + Elbow + Silhouette + 2D PCA + feature explanations | Completed (Upgraded exports & notes) | External K=3 Sil=0.2258, PCA=59.09%; Fallback K=3 Sil=0.1819, PCA=43.75% |
| 4. Analytics Interpretation | Important patterns, stats, recommendations & Observations vs Assumptions | Completed (Added explicit separation table) | 7 automated insights + 6-row Observations vs. Assumptions matrix |
| 5. Dashboard Improvements | Interactive filters, session comparison, candidate analytics, timeline & CSV/PDF | Completed (Upgraded Candidate & Timeline exports) | Added Candidate-Level Analytics tab (72 Active / 28 No Session @ 0 risk), timeline log + 7 CSV exports & PDF (90605 bytes) |

- **Original CSV Preservation Check:** `True` (all `13` CSV files match bit-for-bit SHA-256 before and after execution).
- **Candidates Without Sessions Safeguard (`No Session`):** Verified `28` of `100` External candidates have `No Session` with `0` assigned risk labels (`"No risk label assigned (No Session)"`).

## 2. Dataset KPIs & Candidate Participation Summary

### 2.1 External Dataset (`data/external/`)
- **Registered / Active / No Session Candidates:** `100` registered (`72` active, `28` `No Session` with zero risk assigned)
- **Sessions / Events / Mean Integrity:** `150` sessions, `3,747` events, mean integrity score `69.20`
- **Risk Distribution:** High `16` (`10.67%`), Medium `103` (`68.67%`), Low `31` (`20.67%`)
- **Cohort Score Comparison:** `Kruskal-Wallis H=6.314, p=0.0973 across 4 groups (no statistically significant cohort score difference, p >= 0.05).`
- **Monitoring Coverage:** `100.00%` mean coverage (`0` camera/reconnection technical gap events; `129` behavioral face-absence events)

| department | total_candidates | active_candidates | no_session_candidates | active_participation_pct |
| --- | --- | --- | --- | --- |
| MECH | 28 | 21 | 7 | 75.0 |
| ECE | 26 | 18 | 8 | 69.23 |
| CSE | 25 | 17 | 8 | 68.0 |
| CIVIL | 21 | 16 | 5 | 76.19 |

### 2.2 Baseline / Fallback Dataset (`data/`)
- **Registered / Active / No Session Candidates:** `100` registered (`100` active, `0` `No Session`)
- **Sessions / Events / Mean Integrity:** `100` sessions, `452` events, mean integrity score `69.41`
- **Risk Distribution:** High `44` (`44.0%`), Medium `32` (`32.0%`), Low `24` (`24.0%`)
- **Monitoring Coverage:** `92.94%` mean coverage (`7` sessions with camera gaps, `38` with network reconnects cleanly separated from behavioral risk)

## 3. Risk Visualization: Factor Contributions & Timestamp Trends

### 3.1 Weighted Factor Contributions (External vs. Fallback)
- **Important Dataset Contrast:** `data/external/` contains `0` `tab_switch` events and `0` data-quality gap flags (`0.0%` contribution from those two weights summing to `0.40`), so all weighted risk comes from Unusual Events (`44.77%`), Focus Loss (`35.23%`), and Face Absence (`20.01%`). By contrast, `data/` includes `113` `tab_switch` incidents contributing `26.36%` alongside Unusual Events (`34.81%`), Focus Loss (`21.70%`), and Face Absence (`17.13%`).

**External (`data/external/`):**
| Risk Factor | Weight | Total Raw Incidents | Mean Normalized Intensity | Mean Weighted Contribution | Relative Share (%) |
| --- | --- | --- | --- | --- | --- |
| Unusual Event Count | 0.2 | 1010.0 | 48.1 | 9.62 | 44.77 |
| Focus Loss | 0.2 | 568.0 | 37.87 | 7.57 | 35.23 |
| Face Absence | 0.2 | 129.0 | 21.5 | 4.3 | 20.01 |
| Tab Switching | 0.25 | 0.0 | 0.0 | 0.0 | 0.0 |
| Data Quality Gaps | 0.15 | 0.0 | 0.0 | 0.0 | 0.0 |

**Fallback (`data/`):**
| Risk Factor | Weight | Total Raw Incidents | Mean Normalized Intensity | Mean Weighted Contribution | Relative Share (%) |
| --- | --- | --- | --- | --- | --- |
| Unusual Event Count | 0.2 | 261.0 | 37.29 | 7.46 | 34.81 |
| Tab Switching | 0.25 | 113.0 | 22.6 | 5.65 | 26.36 |
| Focus Loss | 0.2 | 93.0 | 23.25 | 4.65 | 21.7 |
| Face Absence | 0.2 | 55.0 | 18.33 | 3.67 | 17.13 |
| Data Quality Gaps | 0.15 | 0.0 | 0.0 | 0.0 | 0.0 |

### 3.2 Timestamp-Supported Risk & Integrity Trends
- External spans 6 daily buckets (`2024-03-15` to `2024-03-20`); Fallback spans 8 hourly buckets (`2026-10-20 09:00` to `16:00`).

**External Daily Trend (`data/external/`):**
| time_bucket | sessions | avg_weighted_risk | avg_integrity_score | high_risk_count | medium_risk_count | low_risk_count |
| --- | --- | --- | --- | --- | --- | --- |
| 2024-03-15 | 28 | 19.91 | 71.14 | 1 | 18 | 9 |
| 2024-03-16 | 20 | 22.09 | 69.96 | 0 | 14 | 6 |
| 2024-03-17 | 22 | 19.84 | 70.48 | 1 | 18 | 3 |
| 2024-03-18 | 24 | 22.01 | 68.48 | 3 | 19 | 2 |
| 2024-03-19 | 31 | 22.02 | 70.08 | 6 | 16 | 9 |
| 2024-03-20 | 25 | 23.1 | 64.89 | 5 | 18 | 2 |

**Fallback Hourly Trend (`data/`):**
| time_bucket | sessions | avg_weighted_risk | avg_integrity_score | high_risk_count | medium_risk_count | low_risk_count |
| --- | --- | --- | --- | --- | --- | --- |
| 2026-10-20 09:00 | 9 | 26.98 | 82.49 | 2 | 3 | 4 |
| 2026-10-20 10:00 | 13 | 15.49 | 70.69 | 6 | 5 | 2 |
| 2026-10-20 11:00 | 10 | 22.79 | 64.7 | 5 | 2 | 3 |
| 2026-10-20 12:00 | 16 | 21.18 | 70.75 | 5 | 7 | 4 |
| 2026-10-20 13:00 | 7 | 18.03 | 59.71 | 6 | 0 | 1 |
| 2026-10-20 14:00 | 17 | 22.14 | 68.82 | 5 | 9 | 3 |
| 2026-10-20 15:00 | 18 | 20.75 | 72.33 | 7 | 5 | 6 |
| 2026-10-20 16:00 | 10 | 25.52 | 61.1 | 8 | 1 | 1 |

## 4. Clustering Analysis (StandardScaler, Elbow, Silhouette, 2D PCA)

Features (`integrity_score`, `total_events`, `tab_switch_count`, `focus_lost_count`, `face_absence_count`, `duration_minutes`, `monitoring_coverage_pct`) were median-imputed and standardized using `StandardScaler` prior to `KMeans(..., random_state=42)` and 2D PCA.

- **External (`data/external/`, N=150):** Selected `K=3` gives Silhouette = `0.2258` (vs `K=2` optimal `0.2447`); 2D PCA captures `59.09%` variance (`PC1 = 36.22%`, `PC2 = 22.87%`).
- **Fallback (`data/`, N=100):** Selected `K=3` gives Silhouette = `0.1819` (vs `K=2` `0.1893`); 2D PCA captures `43.75%` variance (`PC1 = 26.56%`, `PC2 = 17.19%`).
- **Interpretation of Silhouette Values (<0.50):** Examination telemetry varies continuously rather than separating into isolated discrete species; clusters summarize activity intensity bands and must not be treated as misconduct labels.

### 4.1 External K=3 Cluster Profiles & Actual Feature Means
| Cluster ID | Behavioral Pattern | Session Count | Cohort Share (%) | Pattern Characteristics |
| --- | --- | --- | --- | --- |
| 0 | Low Activity Pattern | 57 | 38.0 | Avg integrity score 69.4 vs cohort 69.2; Avg total events 15.7 vs cohort 25.0; behavioral grouping only (not a misconduct label) |
| 1 | High Event Activity Pattern | 46 | 30.67 | Avg integrity score 63.5 vs cohort 69.2; Avg total events 32.4 vs cohort 25.0; elevated focus-loss frequency; elevated face-not-visible observations; behavioral grouping only (not a misconduct label) |
| 2 | Moderate Activity Pattern | 47 | 31.33 | Avg integrity score 74.6 vs cohort 69.2; Avg total events 28.9 vs cohort 25.0; elevated focus-loss frequency; behavioral grouping only (not a misconduct label) |

| Cluster ID | Behavioral Pattern | Sessions | integrity_score | total_events | tab_switch_count | focus_lost_count | face_absence_count | duration_minutes | monitoring_coverage_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | Low Activity Pattern | 57 | 69.41 | 15.74 | 0.0 | 1.93 | 0.46 | 128.42 | 100.0 |
| 1 | High Event Activity Pattern | 46 | 63.47 | 32.41 | 0.0 | 4.93 | 1.89 | 143.48 | 100.0 |
| 2 | Moderate Activity Pattern | 47 | 74.56 | 28.91 | 0.0 | 4.91 | 0.34 | 88.09 | 100.0 |

### 4.2 Elbow & Silhouette Sweep (External `data/external/`)
| k | inertia | silhouette_score |
| --- | --- | --- |
| 2 | 552.77 | 0.2447 |
| 3 | 453.33 | 0.2258 |
| 4 | 399.59 | 0.2024 |
| 5 | 363.98 | 0.1981 |
| 6 | 337.33 | 0.1925 |
| 7 | 309.59 | 0.1947 |
| 8 | 286.63 | 0.1927 |

### 4.3 Isolation Forest Multivariate Anomaly Cross-Check (`contamination=0.08`)
- External flagged `12` of `150` sessions (`8.0%`), with `3` overlapping IQR/Z-Score extreme tails (note: sessions can also appear unusual due to *exceptionally high* integrity scores + low event volume, e.g., Session `101` with `98.4`).
- Fallback flagged `8` of `100` sessions (`8.0%`), with `5` IQR/Z-Score consensus overlaps.

## 5. Analytics Interpretation: Observations vs. Assumptions

| Analytical Area | Observed Telemetry Fact | Statistical / Modeling Assumption | Risk of Misinterpretation | Recommended Verification Action |
| --- | --- | --- | --- | --- |
| 1. Integrity Score & Risk Cutoffs | Across 150 active sessions: mean=69.20, median=70.30, SD=13.29; risk tiers High=16, Medium=103, Low=31. | Assumes static rule-based thresholds (<65 High, 65–79.99 Medium, >=80 Low) apply uniformly across exams and departments without labeled historical cheating ground-truth outcomes. | Borderline scores (e.g., 64 vs. 66) or legacy exceptions such as Session S010 can flip risk tiers without reflecting actual misconduct. | Audit boundary sessions manually; avoid punitive action strictly on tier labels without Team 1–3 evidence review. |
| 2. Weighted Behavioral Risk Indicators | Top weighted driver is 'Unusual Event Count' (44.8% share, 1010 raw incidents). Zero-count factors in active cohort: Tab Switching, Data Quality Gaps. | Assumes default weights (0.25 Tab, 0.20 Focus, 0.20 Face Absence, 0.20 Unusual Events, 0.15 Data Quality) combine additively after max-cap normalization to rank session review priority. | When an indicator has 0 incidents (e.g., no tab_switch events logged), its 0.25 weight lowers ceiling weighted risk scores (max <65) compared to rule-based integrity labels. | Inspect per-indicator raw counts alongside weighted scores and use Weight Sensitivity sweeps before comparing across datasets. |
| 3. K-Means Clustering & 2D PCA | K=3 across 150 sessions achieved Silhouette=0.2258 and 2D PCA variance=59.1% (PC1=36.2%, PC2=22.9%). | Assumes median imputation + StandardScaler z-scoring makes multi-scale features comparable under Euclidean distance and that ~44%–59% 2D PCA projection preserves key cluster structure. | Low-to-moderate Silhouette scores (~0.18–0.25) show overlapping continuous activity rather than distinct 'honest vs. suspicious' species; clusters are NOT classifiers. | Interpret cluster profiles strictly as descriptive workload/telemetry bands and inspect full feature averages, not PCA coordinates alone. |
| 4. Candidate Participation (LEFT JOIN) | LEFT JOIN retains 100 registered candidates: 72 Active and 28 'No Session' (0 risk labels assigned). | Assumes candidates with zero matched rows in sessions.csv never initiated a monitored session and must receive NULL/unassigned risk. | Counting 'No Session' as zero-risk 'compliant' or assigning imputed risk would distort cohort failure and absentee rates. | Cross-check No Session candidate IDs with Team 1 exam registration/scheduling logs before concluding non-attendance. |
| 5. Technical Gaps & Telemetry Completeness | Mean monitoring coverage=100.00% across 150 sessions; camera gaps observed in 0 session(s) and network reconnects in 0 session(s). | Assumes 'camera_unavailable' and 'reconnection' reflect peripheral/connectivity disruptions rather than deliberate tampering, and missing integrity/end_time cells require non-punitive isolation. | Conflating technical webcam dropouts with behavioral 'face_absent' events would unfairly penalize students with unstable bandwidth/hardware. | Review Team 2 webcam permission logs and Team 3 event ingestion latencies whenever monitoring coverage falls below 95%. |
| 6. Event Frequency & Temporal Correlation | 3,747 events across 150 sessions; Pearson r(duration, total_events)=0.007 (p=0.9321). | Assumes event counts scale consistently across session durations and observed timestamp granularity represents true chronological cadence. | Correlation (or lack of correlation) with exam duration does not imply causal intent; repeated heartbeats inflate raw counts if unseparated. | Inspect raw vs. unique payload counts and per-session event timelines rather than total raw event counts alone. |

## 6. Dashboard Verification (Filters, Session Comparison, Timeline & Exports)

- **Interactive Filter Sync (`ECE` subset on External):** Filter narrowed view consistently to `35` sessions and `822` events.
- **Multi-Session Comparison (`92` vs `137`):** Verified distinct telemetry profiles side-by-side (`integrity_score`, `weighted_risk_score`, event counts).
- **Chronological Event Timeline (Session `92`):** Returned `37` events strictly monotonic in `event_time = True`.
- **PDF & CSV Exports:** External PDF bytes valid = `True` (`90,605` bytes); CSV exports verified (`csv_ok = True` and `prim_res csv_ok = True`).

## 7. Issues Observed & Remediation Summary

1. **`app.py` Missing Cohort Risk Visualizations (`factor_contribution` & `risk_trend`):** `rk_intel` was computed in `Risk Score Analysis` without rendering the cohort factor-contribution bar chart, timestamp trend plot, heatmap, or review-queue CSV export. Fixed cleanly in `app.py`.
2. **Cluster & Timeline CSV Downloads:** Added direct CSV export buttons in `app.py` (`Clustering Analysis` & `Analytics Interpretation`) for cluster assignments, cluster profiles, Isolation Forest flags, session comparison, timeline log, and risk queue.
3. **Explicit Observations vs. Assumptions Separation & Candidate-Level Drill-Down:** Added `build_candidate_analytics_summary` and `build_observations_vs_assumptions` in `src/sprint7_analytics.py` and wired them into `app.py` (and `src/ui.py`) while enforcing zero risk labels for all `No Session` candidates.
4. **Weighted Model Ceiling on External Dataset (Limitation Note):** Because `tab_switch` (`0.25`) and `session_data_quality` (`0.15`) have 0 incidents in `data/external/`, raw weighted behavioral scores top out at `38.57` (Session `92`), while `risk_data.csv` classifies High Risk via `< 65` integrity score. Preserved original weights without inventing new constants and documented this explicitly in the Observations vs. Assumptions matrix.

## 8. Original CSV SHA-256 Verification

| CSV File | SHA-256 Prefix Before | SHA-256 Prefix After | Unmodified |
| --- | --- | --- | --- |
| data/ai_report_metadata.csv | 0d7c3f970f5320f5 | 0d7c3f970f5320f5 | True |
| data/candidates.csv | 9e17bbf3fb4b96cc | 9e17bbf3fb4b96cc | True |
| data/events.csv | 5f805ba1627ceaa5 | 5f805ba1627ceaa5 | True |
| data/external/ai_reports.csv | b186092a167caee2 | b186092a167caee2 | True |
| data/external/candidates.csv | 2b92943409fb84ba | 2b92943409fb84ba | True |
| data/external/events.csv | 5151482b36756772 | 5151482b36756772 | True |
| data/external/risk_data.csv | 1e7a6a481d3e49d1 | 1e7a6a481d3e49d1 | True |
| data/external/scores.csv | 4fa640d3458a1803 | 4fa640d3458a1803 | True |
| data/external/sessions.csv | fa3ee852dae9cf0d | fa3ee852dae9cf0d | True |
| data/face_monitoring_ground_truth.csv | e738191370b54f75 | e738191370b54f75 | True |
| data/risk.csv | e617c0662f7ec8d2 | e617c0662f7ec8d2 | True |
| data/scores.csv | 4513a55baac6b65c | 4513a55baac6b65c | True |
| data/sessions.csv | de66a4423ffc5e7e | de66a4423ffc5e7e | True |
