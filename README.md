# Smart Exam Monitoring & Integrity Analytics Platform
### Infosys Virtual Internship — Python & Data Science Track
**Team 4 Data Science Module (Sprint 2, Sprint 3, Sprint 4, Sprint 5 & Sprint 7)**

---

## 📌 1. Project Overview & Scope

The **Smart Exam Monitoring & Integrity Analytics Platform** is an independent, specialized Data Science application built exclusively for **Team 4**. It delivers CSV data validation, non-destructive event collision handling, statistical telemetry analysis, dual-method outlier detection (Tukey IQR + Z-Score), explainable rule-based risk scoring & sensitivity analysis, unsupervised K-Means + 2D PCA clustering, Isolation Forest anomaly cross-checks, structured Observations vs. Assumptions interpretation, and downloadable CSV/PDF executive reporting.

> [!IMPORTANT]
> **Independent Team 4 Scope & Ethical AI Principles:**
> - **Human Review Mandate:** Risk scores, cluster assignments, and statistical anomaly flags are transparent analytical indicators requiring human supervisory review — candidates are **never** automatically accused, penalized, or labeled as cheaters.
> - **Technical Isolation:** Missing webcam streams, permission gaps (`camera_unavailable`), and network reconnects (`reconnection`) are explicitly separated from behavioral `face_absent` events and **never treated as misconduct**.
> - **No-Session Candidate Safeguard:** Registered candidates without recorded exam sessions (`No Session`) are preserved via `LEFT JOIN` and receive **zero risk labels** (`No risk label assigned (No Session)`).
> - **Original CSV Preservation & Transparent Benchmarks:** Original CSVs in `data/` and `data/external/` are preserved byte-for-byte; synthetic benchmarks (`data/` demo bundle, `data/face_monitoring_ground_truth.csv` Seed 42 `N=298`, and `SIMULATED_SCENARIO` stress tests) are explicitly labeled.

---

## 🚀 2. Active Project Datasets (`data/external/` & `data/`)

Team 4 ingests and validates both the external telemetry export bundle (`data/external/`) and the baseline Sprint 1–4 CSV bundle (`data/`):

| Dataset Source | CSV File | Rows | Key Role & Harmonies |
| :--- | :--- | ---: | :--- |
| **`data/external/`** *(Primary Active Dashboard Source)* | `candidates.csv` | 100 | Registered candidates across `MECH`, `ECE`, `CSE`, `CIVIL` (`72` Active + `28` `No Session`). |
| **`data/external/`** | `sessions.csv` | 150 | Exam session metadata (`duration_mins` harmonized to `duration_seconds` & `duration_minutes`). |
| **`data/external/`** | `events.csv` | 3,747 | Raw telemetry normalized (`normal` &rarr; `normal_activity`, `looking_away` &rarr; `focus_lost`, `left_seat` &rarr; `face_absent`, `talking` &rarr; `audio_detected`, `multiple_persons` &rarr; `multiple_faces`, `phone_detected` &rarr; `unauthorized_device`); all `event_id`s kept with `174` repeated heartbeats flagged separately. |
| **`data/external/`** | `scores.csv` | 150 | Integrity, behavior, and attention scores (`0–100` scale). |
| **`data/external/`** | `risk_data.csv` | 150 | Reference risk tiers (`Moderate` &rarr; `Medium`, `Low`, `High`) under `<50 / [50,80) / >=80`. |
| **`data/external/`** | `ai_reports.csv` | 150 | Automated report summaries integrated for Team 4 review context. |
| **`data/`** *(Baseline & Fallback Source)* | `candidates.csv` | 100 | Baseline candidates grouped across `Group A/B/C` (`100` Active, `0` `No Session`). |
| **`data/`** | `sessions.csv` | 100 | Baseline sessions (`S005` missing raw `end_time` reconstructed deterministically). |
| **`data/`** | `events.csv` | 452 | Baseline event stream (`normal_activity`, `tab_switch`, `focus_lost`, `face_not_visible`, `reconnect`). |
| **`data/`** | `scores.csv` | 100 | Baseline integrity scores (`69.41` mean; contains single decimal score `S010 = 69.4`). |
| **`data/`** | `risk.csv` | 100 | Primary risk validation bundle (`<65 / [65,80) / >=80` match on `99/100` sessions; documents the `S010` interrupted escalation exception). |
| **`data/`** | `ai_report_metadata.csv` | 100 | Baseline AI report metadata. |
| **`data/`** | `face_monitoring_ground_truth.csv` | 298 | Seed 42 labeled face-detection benchmark for empirical precision/recall/F1 evaluation. |

### Ingestion Modes in `app.py`:
1. **External (`Exam-monitoring-main`):** Loads `data/external/` (`72` Active / `28` `No Session` candidates, `150` sessions, `3,747` events).
2. **Fallback (`Team 4 Demo Data`):** Loads baseline `data/` bundle (`100` candidates, `100` sessions, `452` events).
3. **Custom Directory Path / Upload CSV Files:** Point to a custom folder or upload live CSVs directly from the sidebar.

---

## 📊 3. Dashboard Modules (`app.py`) & Multi-Page Suite (`pages/`)

The main Stitch Dark Navy (`#051424` / `#0a0e27`) command center in `app.py` provides **10 interactive sidebar modules** with synchronized Candidate, Session, Event Type, and Risk Category filters:

1. **Dashboard Overview:** Executive KPIs (`Registered vs Active / No Session`), Risk Distribution Donut, Integrity Score Histogram, Hourly Activity Line, Department Box Plot, Session Duration vs. Event Scatter, Department Mean Bar Chart, and dedicated Active vs. `No Session` candidate tables.
2. **Dataset Analysis:** Schema harmonization grid across all loaded CSVs, raw table browser with column dtype/null profiler, and `LEFT JOIN` Active vs. `No Session` audit.
3. **Data Preprocessing:** Pre/post-cleaning health tables, missing-value breakdown, non-destructive event collision charts (`raw` vs. `unique payload` vs. `repeated heartbeats`), and 14-Point Systematic Quality Audit.
4. **Event Analysis:** Event Category Donut & Frequency Bar, Severity Tier Donut, Department × Event Category Intensity Heatmap, configurable vectorized suspicious pattern cards + forensics drawer, and Seed 42 CV Confusion Quadrants.
5. **Statistical Analysis:** Chi-Square Goodness-of-Fit charts, Mean/Median/Mode/SD/IQR/Skew/Kurtosis metrics, box plot, Pearson correlation heatmap, and dual-method IQR + Z-Score outlier workbench.
6. **Risk Score Analysis:** Interactive multi-factor weight calibration console (`w1–w5`), single-session indicator waterfall, Cohort Risk Factor Contribution chart, Timestamp-Supported Risk & Integrity Trend, Department × Risk Intensity Heatmap, Prioritized Review Queue + CSV download, Integrity vs. Weighted Risk scatter, Primary (`data/risk.csv`) vs. Reference (`data/external/risk_data.csv`) + `S010` audit, and Active vs. Excluded `No Session` candidate summaries.
7. **Sensitivity Analysis:** Behavioral weight elasticity curves, High/Low risk cutoff sweeps (`<50` vs. `<65` vs. custom thresholds), and `SIMULATED_SCENARIO` stress comparisons.
8. **Bias Analysis:** Demographic parity across departments, misleading proxy diagnostics (duration exposure correlation, technical dropouts), CV accuracy metrics, and formal validation roadmap.
9. **Clustering Analysis:** `SimpleImputer(median)` + `StandardScaler` + reproducible `KMeans(..., random_state=42)`, Elbow Method (inertia), Silhouette Score sweep, 2D PCA cluster scatter, cluster feature averages/profiles, Isolation Forest multivariate outlier overlay, and CSV exports for cluster assignments, profiles, and anomaly flags.
10. **Analytics Interpretation:** Automated Smart Insights cards, **Candidate-Level Analytics** tab (participation stacked bar, candidate risk vs. score scatter, single-candidate drill-down honoring `No Session` zero-risk rules), **Multi-Session Comparison & Chronological Event Timeline** (with CSV exports), **Observations vs. Modeling Assumptions** separation table, full CSV Export Center, and downloadable **Executive PDF Analytics Report**.

Additional standalone page wrappers are also maintained under `pages/` (`1_Overview.py`–`7_Data_Quality.py`, `9_Sprint5_Data_Science_Analytics.py`, and `10_Sprint7_Advanced_Dashboard.py`).

---

## 🛠️ 4. Tech Stack (`requirements.txt`)

| Library | Minimum Version | Usage |
| :--- | :--- | :--- |
| **pandas** | `>= 2.0.0` | CSV ingestion, vectorized aggregations, LEFT JOIN validation, feature matrices |
| **numpy** | `>= 1.24.0` | Vectorized calculations, IQR/Z-score numerical bounds, array indexing |
| **scipy** | `>= 1.10.0` | Chi-Square ($\chi^2$), Kruskal-Wallis H, Pearson $r$, skewness & kurtosis |
| **scikit-learn** | `>= 1.3.0` | `StandardScaler`, `SimpleImputer`, `KMeans`, `PCA`, `silhouette_score`, `IsolationForest`, confusion metrics |
| **plotly** | `>= 5.15.0` | Interactive charts (Donut, Box, Scatter, Histogram, Waterfall, Heatmap, PCA, Elbow/Silhouette) |
| **streamlit** | `>= 1.28.0` | Interactive Dark Navy web dashboard & caching (`http://localhost:8501`) |
| **matplotlib / seaborn** | `>= 3.7.0` / `>= 0.12.0` | Static export chart bundles for Sprint 3–7 validation reports & PDF charts |
| **reportlab** | `>= 4.0.0` | Downloadable Team 4 Executive PDF Analytics Report generation |

---

## 📂 5. Project Structure

```
Team4_smartexam_monitoring/
├── .gitignore
├── .streamlit/
│   └── config.toml                          # Dark theme & server port 8501 defaults
├── README.md
├── requirements.txt
├── app.py                                   # Main Streamlit dashboard (10 sidebar modules)
│
├── data/                                    # Baseline CSV bundle & external production exports
│   ├── ai_report_metadata.csv
│   ├── candidates.csv
│   ├── events.csv
│   ├── face_monitoring_ground_truth.csv     # Seed 42 labeled CV benchmark (298 rows)
│   ├── risk.csv                             # Primary risk dataset (100 rows, includes S010)
│   ├── scores.csv
│   ├── sessions.csv
│   └── external/                            # Primary Exam-monitoring-main telemetry exports
│       ├── ai_reports.csv                   # 150 rows
│       ├── candidates.csv                   # 100 rows (72 Active + 28 No Session)
│       ├── events.csv                       # 3,747 rows (174 repeated heartbeats preserved)
│       ├── risk_data.csv                    # 150 rows (Moderate normalized to Medium)
│       ├── scores.csv                       # 150 rows
│       └── sessions.csv                     # 150 rows
│
├── outputs/                                 # Reproducible Sprint validation deliverables
│   ├── validated_data/                      # preprocessing_report.md, audits & cleaned CSV exports
│   ├── sprint3_sprint4/                     # Sprint 3 & 4 markdown reports, CSVs & 6 PNG charts
│   ├── sprint5/                             # Sprint 5 scoring report, sensitivity CSVs & 4 PNG charts
│   └── sprint7/                             # Sprint 7 data science report, CSVs & 2 PNG charts
│
├── pages/                                   # Streamlit multi-page wrappers
│   ├── 1_Overview.py
│   ├── 2_Dataset_Explorer.py
│   ├── 3_Session_Analytics.py
│   ├── 4_Face_Analytics.py
│   ├── 5_Event_Analysis.py
│   ├── 6_Suspicious_Detection.py
│   ├── 7_Data_Quality.py
│   ├── 9_Sprint5_Data_Science_Analytics.py
│   └── 10_Sprint7_Advanced_Dashboard.py
│
├── src/                                     # Core Team 4 Data Science & Validation modules
│   ├── __init__.py
│   ├── chart_builders.py                    # Canonical Plotly chart builders & outlier bundle
│   ├── data_integration.py                  # External & baseline CSV ingestion + taxonomy normalization
│   ├── data_loader.py                       # Cached Streamlit session data loader & column profiling
│   ├── data_validation.py                   # Collision audits, LEFT JOIN, S010 investigation & CLI
│   ├── event_analysis.py                    # Event category distributions, severities & hourly patterns
│   ├── face_analysis.py                     # Face presence frequencies, durations & Seed 42 confusion matrix
│   ├── outlier_detection.py                 # Vectorized feature matrix, Tukey IQR & Z-Score outlier rules
│   ├── preprocessing.py                     # Pipeline cleaning, deduplication & 14-point audit scoring
│   ├── risk_analysis.py                     # Configurable multi-factor risk scoring & candidate summaries
│   ├── session_analysis.py                  # Session duration, event aggregation & missing-data metrics
│   ├── sprint3_sprint4_validation.py        # Sprint 3 & 4 report/PNG CLI generator
│   ├── sprint5_analytics.py                 # Score distribution, weight/threshold sensitivity & bias tests
│   ├── sprint5_validation.py                # Sprint 5 validation report/CSV/PNG CLI generator
│   ├── sprint7_analytics.py                 # KPIs, risk trends, K-Means/PCA, Isolation Forest, PDF & insights
│   ├── sprint7_validation.py                # Sprint 7 report/CSV/PNG CLI generator
│   ├── statistical_validation.py            # Chi-Square GOF, order audits, descriptive stats & correlations
│   ├── stitch_ui.py                         # Dark Navy + Cyan theme CSS, KPI cards & forensic drawers
│   ├── suspicious_detection.py              # Vectorized multi-indicator pattern flagging
│   └── ui.py                                # Shared Sprint 7 multipage Streamlit renderer
│
└── tests/                                   # Unit & integration test suite (67 tests)
    ├── test_chart_builders.py
    ├── test_data_integration.py
    ├── test_data_validation.py
    ├── test_event_analysis.py
    ├── test_preprocessing.py
    ├── test_sprint3_sprint4_validation.py
    ├── test_sprint5_analytics.py
    ├── test_sprint5_validation.py
    ├── test_sprint7_analytics.py
    ├── test_sprint7_validation.py
    └── test_suspicious_detection.py
```

---

## ⚡ 6. Terminal Commands & Quick Start

```powershell
# 1. Activate virtual environment (Windows PowerShell)
.\venv\Scripts\Activate.ps1

# 2. Install dependencies (if using a new environment)
pip install -r requirements.txt

# 3. Run all 67 unit & integration tests
python -m unittest discover tests -v

# 4. Run Sprint validation report generators (original CSVs remain untouched)
python -m src.data_validation
python -m src.sprint3_sprint4_validation
python -m src.sprint5_validation
python -m src.sprint7_validation

# 5. Launch the interactive Streamlit dashboard at http://localhost:8501/
streamlit run app.py
```
