"""
Tests for Sprint 7 Team 4 validation helper functions, UI analytics tables,
and full reproducible validation pipeline without modifying original CSVs.
"""

import shutil
import sys
import tempfile
import unittest
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.data_integration import DataIntegrationPipeline
from src.data_validation import (
    build_candidate_session_left_join,
    validate_and_flag_events,
    validate_and_preprocess_sessions,
)
from src.preprocessing import run_pipeline
from src.sprint7_analytics import (
    build_candidate_analytics_summary,
    build_master_session_frame,
    build_observations_vs_assumptions,
    build_risk_intelligence,
    run_kmeans_clustering,
)
from src.sprint7_validation import run_sprint7_validation


class TestSprint7Validation(unittest.TestCase):

    def test_candidate_analytics_and_obs_vs_assumptions_external(self):
        ext_dir = BASE_DIR / "data" / "external"
        raw, _ = DataIntegrationPipeline().load_from_directory(ext_dir)
        pipe = run_pipeline(raw)
        val_sess, _ = validate_and_preprocess_sessions(raw["sessions"])
        ev_res = validate_and_flag_events(raw["events"], val_sess, "External")
        rel = build_candidate_session_left_join(
            raw["candidates"], val_sess, ev_res["session_event_features"], raw["scores"], raw["risk"]
        )
        master = build_master_session_frame(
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
        cand_sum = build_candidate_analytics_summary(rel["candidates_validated"], master)
        self.assertEqual(cand_sum["summary"]["total_candidates"], 100)
        self.assertEqual(cand_sum["summary"]["active_candidates"], 72)
        self.assertEqual(cand_sum["summary"]["no_session_candidates"], 28)
        self.assertEqual(int(cand_sum["no_session_df"]["highest_observed_session_risk"].notna().sum()), 0)

        rk = build_risk_intelligence(master)
        km = run_kmeans_clustering(master, n_clusters=3, random_state=42)
        obs = build_observations_vs_assumptions(
            master, pipe["events"], cluster_res=km, risk_res=rk, cand_validated_df=rel["candidates_validated"]
        )
        self.assertGreaterEqual(len(obs), 6)
        self.assertIn("Observed Telemetry Fact", obs.columns)
        self.assertIn("Statistical / Modeling Assumption", obs.columns)
        joined_text = " ".join(obs["Observed Telemetry Fact"].astype(str).tolist())
        self.assertIn("28", joined_text)
        self.assertIn("0.2258", joined_text)

    def test_sprint7_validation_pipeline_preserves_originals(self):
        tmp_dir = Path(tempfile.mkdtemp(prefix="s7_val_test_"))
        try:
            res = run_sprint7_validation(output_dir=tmp_dir)
            self.assertTrue(res["originals_preserved"])
            self.assertTrue((tmp_dir / "sprint7_data_science_report.md").exists())
            self.assertTrue((tmp_dir / "sprint7_cluster_profiles.csv").exists())
            self.assertTrue((tmp_dir / "sprint7_observations_vs_assumptions.csv").exists())
            self.assertTrue((tmp_dir / "charts" / "sprint7_risk_and_factors.png").exists())
            self.assertTrue((tmp_dir / "charts" / "sprint7_kmeans_pca_elbow.png").exists())
            self.assertTrue(res["external"]["pdf_ok"])
            self.assertTrue(res["fallback"]["pdf_ok"])
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
