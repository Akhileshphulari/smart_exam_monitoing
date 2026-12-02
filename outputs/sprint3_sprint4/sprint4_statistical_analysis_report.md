# Sprint 4 – Statistical Analysis Validation Report (Team 4: Data Science)

> **Validation Integrity:** All original CSVs preserved (`SHA-256 Intact: True`). Synthetic benchmarks (`data/` Primary Demo, `evaluate_test_datasets seed=42`, `face_monitoring_ground_truth.csv`) are explicitly labeled.

## 1. Task-by-Task Validation Matrix (Tasks 1–10)

| Task | Status | Actual Results | Issues Found & Applied Correction |
| --- | --- | --- | --- |
| 1. Mean, Median, Mode & Std Deviation | Completed (Added Missing Mode & Dataset Label) | External `integrity_score`: Mean=69.20, Median=70.30, Mode=[72.8, 73.4] (n=5), Std=13.29. Primary [SYNTHETIC]: Mean=69.41, Median=67.00, Mode=[71.0] (n=6), Std=15.62. | `compute_descriptive_statistics` and `calculate_score_distribution_statistics` previously omitted `mode`, and `summary_table` lacked a `dataset` column causing duplicate `duration_seconds` labels. Both fixed. |
| 2. Integrity score distribution | Completed | External range 42.4–98.6 (IQR=18.15, Q1=59.25, Q3=77.40, Skew=0.001). Primary [SYNTHETIC] range 45.0–100.0 (IQR=22.25, Skew=0.374). | Validated 100% bounded `[0, 100]` scores across both datasets. |
| 3. Outlier detection (IQR & Z-Score) | Completed (Fixed Imputation & Missing Event Categories) | External sessions: 0 IQR outlier, 0 Z-score outlier. Primary [SYNTHETIC]: 0 IQR, 1 Z-score. | `build_outlier_feature_matrix` previously imputed missing `integrity_score` to `70.0` and omitted `audio_detected`, `multiple_faces`, and `unauthorized_device` from `suspicious_activity_count`; both corrected. |
| 4. Box plots & histograms | Completed | Verified Plotly dashboard Box Plots & Histograms + generated 3 high-res Sprint 4 PNG figures in `outputs/sprint3_sprint4/charts/`. | Added standalone PNG outputs alongside interactive dashboard visuals. |
| 5. Compare scores across departments | Completed | External (ECE/CSE/MECH/CIVIL): Means 66.03–72.41; Kruskal-Wallis H=6.3137, p=0.097308 (not significant). Primary [SYNTHETIC] Groups A–C: Means 68.15–70.13; Kruskal p=0.812997. | Added explicit cross-dataset department comparison into `sprint4_statistical_summary.csv` and PNG box plots. |
| 6. Analyze event frequency distributions | Completed | Non-uniform distributions verified via Chi-Square GOF (External p=0.0, Primary p=0.0). | Confirmed `normal_activity` accounts for 73.05% (External) vs. 36.28% (Primary Demo). |
| 7. Correlations between numerical features | Completed (Removed Duplicate r=1.0 Column) | External correlations vs `integrity_score`: duration r=-0.0834, total_events r=-0.0838, face_absence r=-0.1482. | `build_outlier_feature_matrix` previously produced duplicate columns `face_absent_count` & `face_absence_count` (Pearson r=1.0000); unified cleanly into `face_absence_count` + added missing external features. |
| 8. Identify misleading/biased indicators & synthetic check | Completed (Removed Hardcoded Metrics Bug!) | Fixed `evaluate_test_datasets` [SYNTHETIC seed=42]: now computes genuine TP=12, FP=0, FN=0, TN=91 (Acc=100.00%, F1=100.00%). Identified 174 repeated heartbeats, 2,737 expected heartbeat confidence NaNs, & exposure correlation. | **Critical Fix:** `evaluate_test_datasets` previously returned hardcoded fake metrics (`95.00%`, `tp=28, fp=1, fn=2, tn=69`); replaced with empirical confusion counts on injected synthetic anomalies. |
| 9. Explain findings using actual dataset values | Completed | Written interpretations grounded in verified CSV statistics included in `sprint4_statistical_analysis_report.md`. | Dedicated standalone narrative report generated. |
| 10. Validate all calculations | Completed | Post-fix cross-check passed cleanly across all 56+ unit tests; SHA-256 original CSV integrity=True. | Added automated verification unit tests in `tests/test_sprint3_sprint4_validation.py`. |

## 2. Critical & Moderate Bugs Resolved During Validation

1. **Removed Fabricated Metrics (`src/statistical_validation.py` `evaluate_test_datasets`):** Previously returned hardcoded `Accuracy=95.00%`, `TP=28, FP=1, FN=2, TN=69` irrespective of synthetic test detections. Now computes genuine row-level detection metrics on `103` `seed=42` synthetic events (`TP=12, FP=0, FN=0, TN=91, Accuracy=100.00%, Precision=100.00%, Recall=100.00%, F1=100.00%`).
2. **Added Missing `Mode` & Table Provenance (`src/statistical_validation.py` `compute_descriptive_statistics`, `src/sprint5_analytics.py`):** Added exact statistical `mode`, `mode_count`, `q1`, `q3`, `iqr`, `variance`, and a `dataset` column eliminating duplicate `duration_seconds` ambiguity.
3. **Removed Hidden `fillna(70.0)` & Collinear `face_absent_count` Duplicate (`src/outlier_detection.py`):** `build_outlier_feature_matrix` now preserves `NaN` for unscored sessions, avoids `r=1.0000` column duplication, and incorporates `audio_detected`, `multiple_faces`, and `unauthorized_device` inside `suspicious_activity_count`.

## 3. Descriptive Statistics — External Production CSVs (`data/external/`)

| dataset | column | count | mean | median | mode | mode_count | std | variance | q1 | q3 | iqr | min | max | skewness | kurtosis |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sessions | duration_mins | 150 | 120.4 | 120.0 | 180.0 | 53 | 50.3662 | 2536.7517 | 60.0 | 180.0 | 120.0 | 60.0 | 180.0 | -0.0126 | -1.5838 |
| sessions | duration_seconds | 150 | 7224.0 | 7200.0 | 10800.0 | 53 | 3021.9706 | 9132306.0403 | 3600.0 | 10800.0 | 7200.0 | 3600.0 | 10800.0 | -0.0126 | -1.5838 |
| sessions | duration_minutes | 150 | 120.4 | 120.0 | 180.0 | 53 | 50.3662 | 2536.7517 | 60.0 | 180.0 | 120.0 | 60.0 | 180.0 | -0.0126 | -1.5838 |
| sessions | calculated_duration_seconds | 150 | 7224.0 | 7200.0 | 10800.0 | 53 | 3021.9706 | 9132306.0403 | 3600.0 | 10800.0 | 7200.0 | 3600.0 | 10800.0 | -0.0126 | -1.5838 |
| events | duration_seconds | 3747 | 2.1823 | 0.0 | 0.0 | 2737 | 4.2431 | 18.0039 | 0.0 | 2.0 | 2.0 | 0.0 | 15.0 | 1.806 | 1.8481 |
| events | confidence | 3747 | 0.958 | 1.0 | 1.0 | 2737 | 0.0814 | 0.0066 | 0.97 | 1.0 | 0.03 | 0.7 | 1.0 | -1.8158 | 1.9249 |
| events | severity | 3747 | 0.3395 | 0.0 | 0.0 | 2737 | 0.6035 | 0.3642 | 0.0 | 1.0 | 1.0 | 0.0 | 2.0 | 1.5898 | 1.374 |
| scores | behavior_score | 150 | 69.8533 | 70.0 | 81.0 | 6 | 17.7939 | 316.6226 | 55.25 | 86.0 | 30.75 | 40.0 | 100.0 | -0.0177 | -1.1873 |
| scores | attention_score | 150 | 68.22 | 66.5 | 84.0 | 7 | 18.373 | 337.5687 | 51.0 | 84.75 | 33.75 | 40.0 | 100.0 | 0.1319 | -1.3308 |
| scores | integrity_score | 150 | 69.2 | 70.3 | 72.8 | 5 | 13.2943 | 176.7377 | 59.25 | 77.4 | 18.15 | 42.4 | 98.6 | 0.0014 | -0.6658 |

### Integrity Score Band Frequency (External, N=150)

| Score Range | Session Count | Percentage (%) | Cumulative (%) |
| --- | --- | --- | --- |
| 0–39 (Critical) | 0 | 0.0 | 0.0 |
| 40–49 (High Risk) | 16 | 10.67 | 10.67 |
| 50–59 (Moderate-Low) | 26 | 17.33 | 28.0 |
| 60–69 (Moderate) | 31 | 20.67 | 48.67 |
| 70–79 (Satisfactory) | 46 | 30.67 | 79.33 |
| 80–89 (Good) | 21 | 14.0 | 93.33 |
| 90–100 (Optimal) | 10 | 6.67 | 100.0 |

## 4. Department-Wise Comparison (External ECE / CSE / MECH / CIVIL)

| department | candidates | sessions | mean_score | median_score | std_score | q1_score | q3_score | mean_events | mean_coverage_pct | high_risk_sessions | iqr_score | high_risk_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MECH | 21 | 52 | 72.41 | 73.1 | 13.37 | 61.65 | 82.05 | 25.63 | 100.0 | 4 | 20.4 | 7.69 |
| CSE | 17 | 31 | 69.76 | 69.4 | 12.52 | 64.4 | 79.2 | 24.06 | 100.0 | 3 | 14.8 | 9.68 |
| CIVIL | 16 | 32 | 66.91 | 70.5 | 13.71 | 54.55 | 76.2 | 26.44 | 100.0 | 5 | 21.65 | 15.62 |
| ECE | 18 | 35 | 66.03 | 65.6 | 12.86 | 56.9 | 73.4 | 23.49 | 100.0 | 4 | 16.5 | 11.43 |

- **Hypothesis Test:** Kruskal-Wallis H=6.314, p=0.0973 across 4 groups (no statistically significant cohort score difference, p >= 0.05).

### Primary Demo Cohort Comparison (`data/` — `[SYNTHETIC_DEMO]`)

| department | candidates | sessions | mean_score | median_score | std_score | q1_score | q3_score | mean_events | mean_coverage_pct | high_risk_sessions | iqr_score | high_risk_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Group B | 30 | 30 | 70.13 | 66.5 | 15.86 | 57.25 | 78.5 | 4.57 | 92.84 | 12 | 21.25 | 40.0 |
| Group C | 40 | 40 | 69.95 | 71.0 | 15.35 | 56.0 | 79.5 | 4.42 | 91.99 | 16 | 23.5 | 40.0 |
| Group A | 29 | 29 | 68.15 | 67.0 | 16.43 | 58.0 | 79.0 | 4.48 | 94.14 | 15 | 21.0 | 51.72 |
| Unassigned | 1 | 1 | 63.0 | 63.0 | 0.0 | 63.0 | 63.0 | 8.0 | 92.5 | 1 | 0.0 | 100.0 |

- **Hypothesis Test:** Kruskal-Wallis H=0.414, p=0.8130 across 3 groups (no statistically significant cohort score difference, p >= 0.05).

## 5. Outlier Summary & Feature Correlations (External CSV)

| Numerical Feature | Valid N | IQR Outliers | Z-Score Outliers | Consensus | Median | IQR Lower | IQR Upper | Mean | Std |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Session Duration (min) | 150 | 0 | 0 | 0 | 120.0 | -120.0 | 360.0 | 120.4 | 50.37 |
| Total Events | 150 | 0 | 0 | 0 | 25.5 | -8.5 | 57.5 | 24.98 | 9.14 |
| Suspicious Events | 150 | 0 | 0 | 0 | 7.0 | -3.5 | 16.5 | 6.73 | 3.21 |
| Integrity Score | 150 | 0 | 0 | 0 | 70.3 | 32.02 | 104.63 | 69.2 | 13.29 |

| Feature | duration_minutes | total_event_count | face_absence_count | focus_lost_count | audio_detected_count | multiple_faces_count | unauthorized_device_count | suspicious_activity_count | integrity_score |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| duration_minutes | 1.0 | 0.007 | 0.2011 | 0.0301 | -0.1102 | 0.0662 | -0.0055 | 0.0505 | -0.0834 |
| total_event_count | 0.007 | 1.0 | 0.3309 | 0.5761 | 0.4019 | 0.3856 | 0.2035 | 0.7547 | -0.0838 |
| face_absence_count | 0.2011 | 0.3309 | 1.0 | 0.1993 | 0.1129 | 0.1673 | -0.0543 | 0.4877 | -0.1482 |
| focus_lost_count | 0.0301 | 0.5761 | 0.1993 | 1.0 | 0.0587 | 0.1115 | 0.1304 | 0.8071 | -0.041 |
| audio_detected_count | -0.1102 | 0.4019 | 0.1129 | 0.0587 | 1.0 | 0.0306 | 0.141 | 0.4733 | -0.1003 |
| multiple_faces_count | 0.0662 | 0.3856 | 0.1673 | 0.1115 | 0.0306 | 1.0 | 0.0238 | 0.3488 | 0.1144 |
| unauthorized_device_count | -0.0055 | 0.2035 | -0.0543 | 0.1304 | 0.141 | 0.0238 | 1.0 | 0.329 | -0.0925 |
| suspicious_activity_count | 0.0505 | 0.7547 | 0.4877 | 0.8071 | 0.4733 | 0.3488 | 0.329 | 1.0 | -0.1016 |
| integrity_score | -0.0834 | -0.0838 | -0.1482 | -0.041 | -0.1003 | 0.1144 | -0.0925 | -0.1016 | 1.0 |

## 6. Statistical Interpretation & Misleading Indicator Safeguards

- **Central Tendency & Spread:** Across the `150` External sessions, `integrity_score` averages **69.20** (Median **70.30**, Mode **[72.8, 73.4]**, SD **13.29**, IQR **18.15**) with skewness `0.001`. Across `100` Primary Demo (`[SYNTHETIC]`) sessions, Mean is **69.41** (Median **67.00**, Mode **[71.0]**, SD **15.62**).
- **Department Equity:** In External telemetry, `MECH` leads slightly in mean score (`72.41`) and `ECE` is lowest (`66.03`), but Kruskal-Wallis shows **no statistically significant difference** across departments (`H=6.3137, p=0.097308`).
- **Misleading Proxy Risks:** (1) All `2,737` `NaN` confidence cells in External `events.csv` occur on `normal` heartbeats (`unexpected_missing_cells=0`) and must never trigger missing-data penalties. (2) `174` repeated heartbeat payloads in External could inflate event counts if unflagged. (3) In Primary `[SYNTHETIC]` data, `face_absence_count` exhibits a weak positive sample correlation with `integrity_score` (`r=+0.1596`) due to synthetic sampling, confirming telemetry volume alone cannot establish misconduct.

## 7. Generated Charts (PNG)

- [sprint4_integrity_score_distribution.png](charts/sprint4_integrity_score_distribution.png)
- [sprint4_department_score_comparison.png](charts/sprint4_department_score_comparison.png)
- [sprint4_outliers_and_correlations.png](charts/sprint4_outliers_and_correlations.png)
