# Sprint 5 – Explainable Rule-Based Integrity Scoring Validation Report (Team 4)

> **Validation Integrity:** Original CSVs in `data/` and `data/external/` untouched (`SHA-256 Originals Intact: True`). All weights and thresholds strictly follow existing project specifications (`src/risk_analysis.py` `_DEFAULT_WEIGHTS` / `_RISK_CATEGORIES`, `src/sprint5_analytics.py` `DEFAULT_EVENT_WEIGHTS` / `50-80`, and `data/risk.csv` `65-80`). Candidates without sessions (`No Session`: `28` in External) are never assigned risk.

## 1. Sprint 5 Task Validation Matrix (Tasks 1–10)

| Task | Status | Actual Results | Issues Found & Applied Correction |
| --- | --- | --- | --- |
| 1. Analyze integrity score distributions | Completed | External (N=150): Mean=69.2, Median=70.3, Mode=72.8 (n=5), SD=13.29, IQR=18.15, Range=42.4–98.6. Primary [SYNTHETIC] (N=100): Mean=69.41, Median=67.0, Mode=71.0 (n=6), SD=15.62. | Validated; no synthetic score distortion. |
| 2. Validate weighted risk score calculations | Completed (Fixed Tech-Failure Exclusion) | Exact dot-product formula verified (`max_err=0.0000` External, `0.0000` Primary). Weighted risk scores (`_DEFAULT_WEIGHTS` 0.25/0.20/0.20/0.20/0.15): External Mean=21.49, Max=50.57; Primary Mean=21.57, Max=60.00. Also verified `data/external/scores.csv` obeys `0.6*behavior + 0.4*attention` across 150/150 rows. | Technical camera gap types (`camera_missing`, `webcam_offline`, `camera_unavailable`, `detection_unavailable`) previously entered `raw_unusual_events` in `src/risk_analysis.py`; excluded alongside heartbeats/reconnects. |
| 3. Verify risk category classifications | Completed | Reference External (`data/external/risk_data.csv`): **150/150 exact match** to `<50 High / [50,80) Medium / >=80 Low` (Moderate->Medium). Primary (`data/risk.csv`): **99/100 match** to `<65 High / [65,80) Medium / >=80 Low` with exception `S010` (`score=69.4`, `status=interrupted`, manual/interrupted `High` escalation). Candidate `LEFT JOIN` verified `28` `No Session` External candidates have `NaN` risk (`0` assigned without sessions). | Observed 51/150 External & 24/100 Primary agreement between cohort-normalized `compute_risk_scores` (0–33/34–66/67–100) vs CSV risk labels because External/Primary CSV `integrity_score`s were derived independently of normalized raw event counts. |
| 4. Perform weight sensitivity analysis | Completed | Under `Tab & Focus Emphasized`, `6.0%` External / `8.0%` Primary shift tiers. Under `Face & Multi-Person Emphasized`, `15.33%` External / `4.0%` Primary shift tiers. | Kept `DEFAULT_EVENT_WEIGHTS` strictly unchanged per spec. |
| 5. Perform threshold sensitivity analysis | Completed (Fixed Candidate Merge Bug & Sweep Chart Bug) | External `<50 / >=80`: Sessions `31/103/16`, Active Candidates `8/52/12` (`72` active, `28` `No Session` excluded). External `<65 / >=80`: Sessions `31/65/54`, Active Candidates `8/24/40`. | **Bug Fixed:** `analyze_threshold_sensitivity` in `src/sprint5_analytics.py` previously collided `candidate_id_x`/`candidate_id_y` on External scores, silently outputting `{'Low': 0, 'Medium': 0, 'High': 0}` candidates; fixed. Also fixed `app.py` sweep chart column lookup (`High_Pct` / `High_Risk_Cutoff`). |
| 6. Compare multiple scoring scenarios | Completed (`SIMULATED_SCENARIO` Labeled) | Scenarios A–F (`40` sessions each): Scenario A Normal Mean `94.25` (100% Low Risk) vs Scenario D Missing Webcam Mean `88.72` (0% High Risk) vs Scenario F Network Interruption Mean `76.36` (0% High Risk) vs Scenario C Repeated Suspicious Mean `42.31` (77.5% High Risk). | Confirmed technical camera/network failure scenarios remain non-punitive (`0%` High Risk). |
| 7. Identify potentially biased or misleading indicators | Completed | External duration-volume correlation `r=0.007` (`p=0.9321`); `181` same-ts-type event repeats (`174` repeated heartbeats + `7` non-HB); `2,737` expected `NaN` confidence heartbeats. | All 6 bias safeguards & debiasing policies validated. |
| 8. Analyze how individual events contribute to score | Completed | External weighted risk shares: `unusual_event_count` `46.01%`, `focus_loss_freq` `35.70%`, `face_absence_duration` `16.95%`, `tab_switch_freq` `0.00%`, `session_data_quality` `0.00%`. Primary `[SYNTHETIC]`: `unusual_event_count` `31.99%`, `tab_switch_freq` `23.18%`, `focus_loss_freq` `20.71%`, `face_absence_duration` `16.13%`. | Zero sum of `session_data_quality` on External raw sessions confirms 0 missing session fields (`end_time` not in raw External schema, filled only from duration when ingested). |
| 9. Recommend calibration & validation metrics | Completed | Bootstrap 95% CI Stability Index: External `0.944` (Robust, 95% CI `67.13–71.02`), Primary `0.909` (Robust). Seed 42 CV Ground-Truth (`N=298`): Acc `92.62%`, Prec `77.46%`, Rec `90.16%`, F1 `83.33%`, FPR `6.75%`. | Added `detection_unavailable_count` tracking into `cv_metrics`; preserved all 5 institutional calibration methods. |
| 10. Generate statistical reports & charts | Completed | Generated `sprint5_scoring_validation_report.md`, `sprint5_score_distribution.csv`, `sprint5_sensitivity_analysis.csv`, and 4 dark-navy PNG charts under `outputs/sprint5/charts/`. | All Streamlit Sprint 5 modules and standalone exports verified. |

## 2. Issues Found During Sprint 5 Inspection & Fixes Applied

1. **Fixed Candidate-Level Threshold Bug (`src/sprint5_analytics.py` `analyze_threshold_sensitivity`):** Merging `scores_df` (which already contains `candidate_id` in `data/external/scores.csv`) with `sessions[['session_id', 'candidate_id']]` renamed columns to `candidate_id_x` / `candidate_id_y`, silently returning `{'Low': 0, 'Medium': 0, 'High': 0}` candidates on External data. **Fixed** so candidate counts reflect all `72` active External candidates (`{'Low': 8, 'Medium': 52, 'High': 12}`) while excluding `28` `No Session` candidates.
2. **Fixed Technical Camera Exclusion (`src/risk_analysis.py` `compute_risk_scores`):** Technical camera failure event types (`camera_missing`, `webcam_offline`, `camera_unavailable`, `detection_unavailable`) are now explicitly excluded from `raw_unusual_events` alongside baseline heartbeats and reconnects.
3. **Fixed Threshold Sweep Curve Columns (`app.py` Sensitivity Analysis):** Updated `fig_sw` column resolution to map `High_Risk_Cutoff`, `High_Pct`, and `Low_Risk_Cutoff` instead of falling back to `Low_Pct`.

## 3. Scoring Specification Reconciliation (`data/risk.csv` vs `data/external/risk_data.csv` vs `compute_risk_scores`)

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

- **S010 Interrupted Exception (`data/risk.csv`):** Candidate `C010`, `status=interrupted`, `integrity_score=69.4`, `weighted_risk_score=23.57` (`Low`), CSV `risk_level=High` vs `<65 / [65,80)` cutoff (`Medium`). Flagged for human review; not altered.

## 4. Integrity Score Distribution & Weighted Indicator Contributions

### External Score Band Distribution (`data/external/scores.csv`, N=150)

| Score Range | Session Count | Percentage (%) | Cumulative (%) |
| --- | --- | --- | --- |
| 0–39 (Critical) | 0 | 0.0 | 0.0 |
| 40–49 (High Risk) | 16 | 10.67 | 10.67 |
| 50–59 (Moderate-Low) | 26 | 17.33 | 28.0 |
| 60–69 (Moderate) | 31 | 20.67 | 48.67 |
| 70–79 (Satisfactory) | 46 | 30.67 | 79.33 |
| 80–89 (Good) | 21 | 14.0 | 93.33 |
| 90–100 (Optimal) | 10 | 6.67 | 100.0 |

### Mean Event Indicator Contributions to Weighted Risk (`src/risk_analysis.py`)

| indicator_name | mean_raw | max_raw | mean_norm | weight | mean_contribution_pct |
| --- | --- | --- | --- | --- | --- |
| unusual_event_count | 6.73 | 14.0 | 48.1 | 0.2 | 46.01 |
| focus_loss_freq | 3.79 | 10.0 | 37.87 | 0.2 | 35.7 |
| face_absence_duration | 0.86 | 4.0 | 21.5 | 0.2 | 16.95 |
| session_data_quality | 0.0 | 0.0 | 0.0 | 0.15 | 0.0 |
| tab_switch_freq | 0.0 | 0.0 | 0.0 | 0.25 | 0.0 |

## 5. Weight & Threshold Sensitivity Tables

| Weight Preset | External Shift % | External Mean Abs Δ | Primary [SYNTH] Shift % | Primary Mean Abs Δ |
| --- | --- | --- | --- | --- |
| Default Sprint 5 Weights | 0/150 (0.0%) | 0.0 | 0/100 (0.0%) | 0.0 |
| Tab & Focus Emphasized | 9/150 (6.0%) | 2.07 | 8/100 (8.0%) | 2.33 |
| Face & Multi-Person Emphasized | 23/150 (15.33%) | 3.08 | 4/100 (4.0%) | 2.72 |
| Equalized 5-Indicator Weights | 13/150 (8.67%) | 2.5 | 0/100 (0.0%) | 0.74 |

| Threshold Specification | External Sessions (L/M/H) | External Active Candidates (L/M/H) | Primary [SYNTH] Sessions (L/M/H) |
| --- | --- | --- | --- |
| Sprint 5 / External Spec (<50 High / [50,80) Med / >=80 Low) | 31 / 103 / 16 | 8 / 52 / 12 | 24 / 68 / 8 |
| Primary Baseline Spec (<65 High / [65,80) Med / >=80 Low) | 31 / 65 / 54 | 8 / 24 / 40 | 24 / 33 / 43 |
| Permissive Audit Spec (<45 High / [45,75) Med / >=75 Low) | 51 / 98 / 1 | 12 / 59 / 1 | 34 / 66 / 0 |
| Strict Review Spec (<60 High / [60,85) Med / >=85 Low) | 18 / 90 / 42 | 2 / 40 / 30 | 21 / 47 / 32 |

## 6. Standardized Scenario Benchmarks (A–F — `SIMULATED_SCENARIO`)

| Scenario | Sessions | Mean Score | Median Score | Std Dev | IQR | Min | Max | Low Risk (%) | Medium Risk (%) | High Risk (%) | Avg Event Count | Data Provenance |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Scenario A (Normal Activity) | 40 | 94.25 | 94.4 | 2.85 | 4.32 | 88.2 | 99.4 | 100.0 | 0.0 | 0.0 | 1.1 | SIMULATED_SCENARIO |
| Scenario D (Missing Webcam Data) | 40 | 88.72 | 88.55 | 5.07 | 7.15 | 77.5 | 97.6 | 92.5 | 7.5 | 0.0 | 2.4 | SIMULATED_SCENARIO |
| Scenario B (Minor Suspicious) | 40 | 78.96 | 79.1 | 4.48 | 5.77 | 66.5 | 87.7 | 47.5 | 52.5 | 0.0 | 3.8 | SIMULATED_SCENARIO |
| Scenario F (Network Interruption) | 40 | 76.36 | 76.7 | 5.49 | 6.03 | 63.8 | 87.1 | 22.5 | 77.5 | 0.0 | 8.3 | SIMULATED_SCENARIO |
| Scenario E (CV Detection Errors) | 40 | 69.78 | 70.2 | 8.14 | 9.45 | 53.6 | 85.6 | 15.0 | 85.0 | 0.0 | 6.7 | SIMULATED_SCENARIO |
| Scenario C (Repeated Suspicious) | 40 | 42.31 | 41.2 | 7.91 | 13.08 | 28.2 | 56.7 | 0.0 | 22.5 | 77.5 | 21.5 | SIMULATED_SCENARIO |

## 7. Calibration & Validation Protocols

| Calibration Approach | Core Methodology | Mathematical Basis | Why Useful in Exam Monitoring |
| --- | --- | --- | --- |
| 1. Weight Calibration | Empirical regression or Analytic Hierarchy Process (AHP) on human-verified ground-truth sample. Use L2 regularization to prevent single-feature dominance. | w* = argmin sum( (y_verified - f(x, w))^2 ) + lambda * \|\|w\|\|^2, s.t. sum(w) = 1, w >= 0. | Ensures event penalties mirror human proctor severity judgments rather than arbitrary engineering heuristics. Prevents low-severity events like focus blurs from overpowering critical multiple-person events. |
| 2. Threshold Calibration | ROC / Precision-Recall curve analysis anchored to Cost-Sensitive Utility Maximization (penalizing False Accusations 10x higher than Missed Warnings). | T* = argmax [ True_Positive_Utility - 10 * Cost(False_Positive) ] on verified validation audit sets. | In educational proctoring, false accusations cause severe student distress and legal liability. Threshold calibration ensures High-Risk alerts have near-zero false-positive rates. |
| 3. Score Distribution Analysis | Continuous monitoring of cohort score skewness, kurtosis, floor/ceiling effects, and Kolmogorov-Smirnov goodness-of-fit against expected baseline cohorts. | D_KS = sup \| F_observed(s) - F_reference(s) \|, with alerting threshold p < 0.01 for distribution drift. | Detects exam-wide anomalies, sensor calibration shifts, or proctor software bugs that cause cohort-wide score deflation or compression. |
| 4. Scenario-Based Calibration | Pre-deployment benchmarking against the 6 standardized synthetic exam scenarios (A–F). Enforce strict non-violation test bounds. | Enforce: Score(Scenario A) >= 90 (100% Low Risk), Score(Scenario C) <= 50 (>=95% High Risk), Score(Scenario D/F) >= 70 (No false high-risk). | Guarantees platform predictability under controlled edge cases (camera drops, network lag) before processing actual candidate sessions. |
| 5. Stability Testing | Bootstrap resampling (B = 1,000 iterations) and test-retest reliability across split session segments (odd vs even session halves). | Cronbach's Alpha (alpha >= 0.85) and Intraclass Correlation Coefficient ICC(3,1) >= 0.80. | Ensures integrity scoring is robust, deterministic, and not hypersensitive to minor temporal fluctuations or sampling jitter. |

## 8. Generated PNG Charts

- [sprint5_score_distribution_and_bands.png](charts/sprint5_score_distribution_and_bands.png)
- [sprint5_weighted_risk_and_contributions.png](charts/sprint5_weighted_risk_and_contributions.png)
- [sprint5_weight_and_threshold_sensitivity.png](charts/sprint5_weight_and_threshold_sensitivity.png)
- [sprint5_scenario_comparison_and_calibration.png](charts/sprint5_scenario_comparison_and_calibration.png)
