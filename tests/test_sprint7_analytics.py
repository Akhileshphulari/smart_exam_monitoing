"""
Sprint 7 – Team 4: Unit & Integration Tests
Validates KPIs, multi-filters, session drill-down & comparison, event timeline,
risk intelligence, reproducible K-Means + Elbow + Silhouette + PCA clustering,
Isolation Forest anomaly detection, cohort analytics, monitoring coverage
separation (camera gaps vs face absence), data quality checks, smart insights,
CSV/PDF exports, empty dataset resilience, and live external/fallback compatibility.
"""

import sys
import unittest
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.data_integration import DataIntegrationPipeline
from src.preprocessing import run_pipeline
from src.sprint7_analytics import (
    analyze_monitoring_coverage,
    apply_dashboard_filters,
    build_data_quality_monitor,
    build_master_session_frame,
    build_risk_intelligence,
    build_sprint7_pdf_report,
    compare_sessions_detail,
    compute_cohort_analytics,
    compute_executive_kpis,
    export_dataframe_csv_bytes,
    generate_smart_insights,
    get_session_event_timeline,
    run_isolation_forest_anomaly_detection,
    run_kmeans_clustering,
)


def _make_sample_tables():
    candidates = pd.DataFrame({
        "candidate_id": ["C1", "C2", "C3", "C4", "C5", "C6"],
        "department": ["CSE", "CSE", "ECE", "ECE", "MECH", "MECH"],
        "candidate_group": ["CSE", "CSE", "ECE", "ECE", "MECH", "MECH"],
        "name": ["Alice", "Bob", "Cara", "Dev", "Eli", "Fay"],
    })
    sessions = pd.DataFrame({
        "session_id": ["S1", "S2", "S3", "S4", "S5", "S6"],
        "candidate_id": ["C1", "C2", "C3", "C4", "C5", "C6"],
        "exam_id": ["EX1"] * 6,
        "start_time": pd.to_datetime([
            "2026-10-01 09:00:00",
            "2026-10-01 10:00:00",
            "2026-10-02 09:00:00",
            "2026-10-02 11:00:00",
            "2026-10-03 09:00:00",
            "2026-10-03 10:00:00",
        ]),
        "end_time": pd.to_datetime([
            "2026-10-01 10:00:00",
            "2026-10-01 11:00:00",
            "2026-10-02 10:30:00",
            "2026-10-02 12:00:00",
            "2026-10-03 11:00:00",
            "2026-10-03 11:00:00",
        ]),
        "duration_seconds": [3600, 3600, 5400, 3600, 7200, 3600],
        "status": ["completed", "completed", "completed", "interrupted", "completed", "completed"],
    })
    events = pd.DataFrame({
        "event_id": [f"E{i}" for i in range(1, 20)],
        "session_id": [
            "S1", "S1",
            "S2", "S2", "S2",
            "S3", "S3", "S3", "S3", "S3", "S3", "S3", "S3",
            "S4", "S4",
            "S5", "S5",
            "S6", "S6",
        ],
        "candidate_id": [
            "C1", "C1",
            "C2", "C2", "C2",
            "C3", "C3", "C3", "C3", "C3", "C3", "C3", "C3",
            "C4", "C4",
            "C5", "C5",
            "C6", "C6",
        ],
        "event_type": [
            "normal_activity", "normal_activity",
            "normal_activity", "focus_lost", "tab_switch",
            "tab_switch", "tab_switch", "tab_switch", "tab_switch", "focus_lost", "focus_lost", "face_absent", "face_absent",
            "camera_unavailable", "reconnection",
            "normal_activity", "normal_activity",
            "normal_activity", "focus_lost",
        ],
        "event_time": pd.to_datetime([
            "2026-10-01 09:10:00", "2026-10-01 09:20:00",
            "2026-10-01 10:15:00", "2026-10-01 10:25:00", "2026-10-01 10:35:00",
            "2026-10-02 09:05:00", "2026-10-02 09:10:00", "2026-10-02 09:15:00", "2026-10-02 09:20:00",
            "2026-10-02 09:25:00", "2026-10-02 09:30:00", "2026-10-02 09:35:00", "2026-10-02 09:40:00",
            "2026-10-02 11:05:00", "2026-10-02 11:10:00",
            "2026-10-03 09:10:00", "2026-10-03 09:30:00",
            "2026-10-03 10:10:00", "2026-10-03 10:20:00",
        ]),
        "severity": [0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 0, 0, 0, 0, 0, 1],
        "confidence": [np.nan, np.nan, np.nan, 0.85, 0.90, 0.91, 0.88, 0.92, 0.87, 0.81, 0.80, 0.78, 0.77, np.nan, np.nan, 0.95, 0.96, 0.94, 0.60],
    })
    scores = pd.DataFrame({
        "session_id": ["S1", "S2", "S3", "S4", "S5"],
        "integrity_score": [95.0, 82.0, 38.0, 88.0, 91.0],
    })
    risk = pd.DataFrame({
        "session_id": ["S1", "S2", "S3", "S4", "S5", "S6"],
        "risk_level": ["Low", "Medium", "High", "Low", "Low", "Medium"],
    })
    return candidates, sessions, events, scores, risk


class TestSprint7Analytics(unittest.TestCase):

    def setUp(self):
        self.candidates, self.sessions, self.events, self.scores, self.risk = _make_sample_tables()
        self.master = build_master_session_frame(
            self.candidates,
            self.sessions,
            self.events,
            self.scores,
            self.risk,
            raw_events=self.events,
            raw_sessions=self.sessions,
        )

    def test_executive_kpis_and_master_frame(self):
        kpis = compute_executive_kpis(self.master, self.events)
        self.assertEqual(kpis["total_candidates"], 6)
        self.assertEqual(kpis["total_sessions"], 6)
        self.assertEqual(kpis["total_events"], 19)
        self.assertEqual(kpis["high_risk_sessions"], 1)
        self.assertEqual(kpis["medium_risk_sessions"], 2)
        self.assertEqual(kpis["low_risk_sessions"], 3)
        self.assertAlmostEqual(kpis["avg_integrity_score"], np.mean([95.0, 82.0, 38.0, 88.0, 91.0]), places=2)
        self.assertGreater(kpis["monitoring_coverage_pct"], 0.0)

    def test_multi_dimensional_filters(self):
        m_dept, e_dept = apply_dashboard_filters(self.master, self.events, departments=["CSE"])
        self.assertEqual(set(m_dept["session_id"]), {"S1", "S2"})
        self.assertEqual(set(e_dept["session_id"]), {"S1", "S2"})

        m_date, _ = apply_dashboard_filters(
            self.master,
            self.events,
            date_range=(date(2026, 10, 2), date(2026, 10, 2)),
        )
        self.assertEqual(set(m_date["session_id"]), {"S3", "S4"})

        m_ev, e_ev = apply_dashboard_filters(self.master, self.events, event_categories=["tab_switch"])
        self.assertEqual(set(m_ev["session_id"]), {"S2", "S3"})
        self.assertTrue((e_ev["event_type"] == "tab_switch").all())

        m_empty, e_empty = apply_dashboard_filters(self.master, self.events, departments=["NON_EXISTENT"])
        self.assertTrue(m_empty.empty)
        self.assertTrue(e_empty.empty)

    def test_risk_intelligence_and_ethical_guardrails(self):
        risk_res = build_risk_intelligence(self.master)
        self.assertEqual(int(risk_res["risk_distribution"]["count"].sum()), 6)
        self.assertFalse(risk_res["factor_contribution"].empty)
        self.assertAlmostEqual(risk_res["factor_contribution"]["Relative Share (%)"].sum(), 100.0, places=1)
        self.assertEqual(risk_res["review_queue"].iloc[0]["session_id"], "S3")
        self.assertIn("not proof of misconduct", risk_res["ethical_notice"].lower())
        for text in risk_res["review_queue"]["flag_explanation"]:
            self.assertNotIn("cheater", text.lower())
            self.assertNotIn("guilty", text.lower())

    def test_kmeans_clustering_reproducible_and_handles_missing(self):
        res1 = run_kmeans_clustering(self.master, n_clusters=3, random_state=42)
        res2 = run_kmeans_clustering(self.master, n_clusters=3, random_state=42)
        self.assertTrue(res1["feasible"])
        self.assertEqual(res1["k_used"], 3)
        self.assertEqual(len(res1["clustered_df"]), 6)
        self.assertIn("pca_1", res1["clustered_df"].columns)
        self.assertIn("pca_2", res1["clustered_df"].columns)
        self.assertFalse(res1["elbow_df"].empty)
        self.assertIsNotNone(res1["silhouette_score"])
        self.assertEqual(
            res1["clustered_df"]["cluster_id"].tolist(),
            res2["clustered_df"]["cluster_id"].tolist(),
        )
        for label in res1["cluster_descriptions_df"]["Behavioral Pattern"]:
            self.assertIn("Pattern", label)
            self.assertNotIn("Cheating", label)

        too_small = run_kmeans_clustering(self.master.head(2), n_clusters=3)
        self.assertFalse(too_small["feasible"])
        constant_df = pd.DataFrame({
            "session_id": ["A", "B", "C", "D"],
            "integrity_score": [80.0] * 4,
            "total_events": [5] * 4,
        })
        const_res = run_kmeans_clustering(constant_df, n_clusters=2, features=["integrity_score", "total_events"])
        self.assertFalse(const_res["feasible"])

    def test_isolation_forest_anomaly_detection(self):
        res = run_isolation_forest_anomaly_detection(self.master, contamination=0.20, random_state=42)
        self.assertTrue(res["feasible"])
        self.assertGreaterEqual(res["summary"]["anomalies_detected"], 1)
        self.assertIn("S3", res["flagged_df"]["session_id"].tolist())
        s3_expl = res["flagged_df"].loc[res["flagged_df"]["session_id"] == "S3", "contributing_features"].iloc[0]
        self.assertGreater(len(s3_expl), 0)
        self.assertFalse(res["feature_contributions_df"].empty)

    def test_monitoring_coverage_separates_camera_gaps_from_face_absence(self):
        cov = analyze_monitoring_coverage(self.master, self.events, raw_events=self.events)
        s = cov["summary"]
        self.assertEqual(s["face_not_visible_events"], 2)
        self.assertEqual(s["camera_gap_events"], 1)
        self.assertEqual(s["network_reconnect_events"], 1)
        s4_row = self.master[self.master["session_id"] == "S4"].iloc[0]
        self.assertTrue(bool(s4_row["has_camera_gap"]))
        self.assertTrue(bool(s4_row["has_network_gap"]))
        self.assertEqual(int(s4_row["face_absence_count"]), 0)
        self.assertLess(float(s4_row["monitoring_coverage_pct"]), 95.0)
        self.assertIn("not misconduct", s4_row["flag_explanation"].lower())

    def test_session_comparison_timeline_cohort_dq_insights_and_exports(self):
        cmp_res = compare_sessions_detail(self.master, self.events, ["S1", "S3"])
        self.assertEqual(len(cmp_res["comparison_df"]), 2)
        self.assertFalse(cmp_res["event_matrix_df"].empty)

        tl = get_session_event_timeline(self.events, self.sessions, ["S3"])
        self.assertEqual(len(tl), 8)
        self.assertTrue(tl["event_time"].is_monotonic_increasing)

        coh = compute_cohort_analytics(self.master, self.events)
        self.assertEqual(len(coh["cohort_summary_df"]), 3)
        self.assertTrue(coh["statistical_test"]["valid"])

        raw_dup_events = pd.concat([self.events, self.events.iloc[:1]], ignore_index=True)
        raw_dict = {"candidates": self.candidates, "sessions": self.sessions, "events": raw_dup_events, "scores": self.scores, "risk": self.risk}
        pipe_dict = run_pipeline(raw_dict)
        dq = build_data_quality_monitor(raw_dict, pipe_dict, {"orphan_audit": {"orphan_sessions": 0}})
        ev_health = dq["table_health_df"][dq["table_health_df"]["Dataset"] == "events"].iloc[0]
        self.assertEqual(int(ev_health["Raw Duplicate Rows"]), 1)
        self.assertEqual(int(ev_health["Clean Duplicate Rows"]), 0)

        anom = run_isolation_forest_anomaly_detection(self.master, contamination=0.20)
        ins = generate_smart_insights(self.master, self.events, cohort_res=coh, anomaly_res=anom)
        self.assertGreaterEqual(len(ins["insights_df"]), 5)

        csv_bytes = export_dataframe_csv_bytes(self.master)
        self.assertIn(b"session_id", csv_bytes)
        self.assertIn(b"No records", export_dataframe_csv_bytes(pd.DataFrame()))

        risk_res = build_risk_intelligence(self.master)
        clust_res = run_kmeans_clustering(self.master, n_clusters=3)
        cov_res = analyze_monitoring_coverage(self.master, self.events)
        pdf_bytes = build_sprint7_pdf_report(
            compute_executive_kpis(self.master, self.events),
            self.master,
            risk_res,
            clust_res,
            coh,
            cov_res,
            ins,
        )
        self.assertTrue(pdf_bytes.startswith(b"%PDF-"))
        self.assertGreater(len(pdf_bytes), 2000)

    def test_empty_dataset_resilience_and_external_dataset_integration(self):
        empty_master = build_master_session_frame(pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame())
        self.assertTrue(empty_master.empty)
        self.assertEqual(compute_executive_kpis(empty_master, pd.DataFrame())["total_sessions"], 0)
        self.assertTrue(build_risk_intelligence(empty_master)["review_queue"].empty)
        self.assertFalse(run_kmeans_clustering(empty_master)["feasible"])
        self.assertFalse(run_isolation_forest_anomaly_detection(empty_master)["feasible"])

        ext_dir = BASE_DIR / "data" / "external"
        if ext_dir.exists():
            raw, audit = DataIntegrationPipeline().load_from_directory(ext_dir)
            pipe = run_pipeline(raw)
            ext_master = build_master_session_frame(
                pipe["candidates"],
                pipe["sessions"],
                pipe["events"],
                pipe["scores"],
                pipe["risk"],
                face_ground_truth=pipe.get("face_ground_truth"),
                ai_reports=pipe.get("ai_reports"),
                raw_events=raw.get("events"),
                raw_sessions=raw.get("sessions"),
            )
            self.assertEqual(len(ext_master), 150)
            kpis = compute_executive_kpis(ext_master, pipe["events"])
            self.assertEqual(kpis["total_sessions"], 150)
            self.assertEqual(kpis["total_events"], 3747)
            clust = run_kmeans_clustering(ext_master, n_clusters=3)
            self.assertTrue(clust["feasible"])
            self.assertEqual(len(clust["clustered_df"]), 150)


if __name__ == "__main__":
    unittest.main()
