"""
Unit Tests for Sprint 5 Validation Suite and Applied Bug Fixes.
Verifies:
1. Original CSV files remain completely unchanged (SHA-256 identical).
2. Existing scoring specs (_DEFAULT_WEIGHTS, DEFAULT_EVENT_WEIGHTS, _RISK_CATEGORIES) remain untouched.
3. Candidate-level threshold sensitivity no longer collides candidate_id columns on External scores.
4. Technical camera failures never enter weighted risk `raw_unusual_events`.
5. No-Session candidates receive zero risk assignments.
6. End-to-end Sprint 5 export bundle (`sprint5_scoring_validation_report.md`, CSVs, and 4 PNG charts).
"""

import tempfile
import unittest
from pathlib import Path
import pandas as pd

from src.data_integration import DEFAULT_EXTERNAL_DIR, get_integrated_datasets
from src.preprocessing import run_pipeline
from src.risk_analysis import _DEFAULT_WEIGHTS, _RISK_CATEGORIES, compute_risk_scores
from src.sprint5_analytics import DEFAULT_EVENT_WEIGHTS, analyze_threshold_sensitivity
from src.sprint5_validation import run_sprint5_validation


class TestSprint5ValidationAndFixes(unittest.TestCase):
    def test_existing_specs_not_mutated(self):
        self.assertEqual(
            _DEFAULT_WEIGHTS,
            {
                "tab_switch_freq": 0.25,
                "focus_loss_freq": 0.20,
                "face_absence_duration": 0.20,
                "unusual_event_count": 0.20,
                "session_data_quality": 0.15,
            },
        )
        self.assertEqual(_RISK_CATEGORIES, {"Low": (0, 33), "Medium": (34, 66), "High": (67, 100)})
        self.assertEqual(
            DEFAULT_EVENT_WEIGHTS,
            {
                "tab_switch": 0.25,
                "focus_lost": 0.20,
                "face_not_visible": 0.25,
                "multiple_faces": 0.20,
                "repeated_suspicious": 0.10,
            },
        )

    def test_external_candidate_threshold_sensitivity_not_zero_after_fix(self):
        raw_ext, _ = get_integrated_datasets(DEFAULT_EXTERNAL_DIR)
        pipe_ext = run_pipeline(raw_ext)
        th = analyze_threshold_sensitivity(
            pipe_ext["scores"],
            low_risk_threshold=80.0,
            high_risk_threshold=50.0,
            candidates_sessions=pipe_ext["sessions"],
        )
        # External has 72 active candidates (28 No Session candidates have no rows in scores.csv)
        self.assertEqual(sum(th["candidate_counts"].values()), 72)
        self.assertGreater(th["candidate_counts"]["High"], 0)
        self.assertEqual(th["session_counts"], {"Low": 31, "Medium": 103, "High": 16})

    def test_technical_camera_failures_excluded_from_weighted_unusual_events(self):
        sess = pd.DataFrame({"session_id": ["S1", "S2"], "candidate_id": ["C1", "C2"]})
        ev = pd.DataFrame({
            "event_id": ["E1", "E2", "E3"],
            "session_id": ["S1", "S2", "S2"],
            "event_type": ["camera_missing", "webcam_offline", "detection_unavailable"],
        })
        sc = pd.DataFrame({"session_id": ["S1", "S2"], "integrity_score": [100.0, 100.0]})
        rk = compute_risk_scores(sess, ev, sc)
        self.assertTrue((rk["raw_unusual_events"] == 0).all())
        self.assertTrue((rk["weighted_risk_score"] == 0.0).all())

    def test_sprint5_export_bundle_and_no_session_exclusion(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            res = run_sprint5_validation(Path(tmpdir))
            self.assertTrue(res["originals_intact"])
            self.assertEqual(len(res["files_written"]), 7)  # 1 md + 2 csv + 4 png
            for fp in res["files_written"]:
                p = Path(fp)
                self.assertTrue(p.exists(), f"Missing Sprint 5 output: {p}")
                self.assertGreater(p.stat().st_size, 0)
            # Confirm 28 External No Session candidates have unassigned NaN risk
            c_val = res["external"]["rel_res"]["candidates_validated"]
            no_sess = c_val[c_val["candidate_status"] == "No Session"]
            self.assertEqual(len(no_sess), 28)
            self.assertTrue(no_sess["highest_observed_session_risk"].isna().all())


if __name__ == "__main__":
    unittest.main()
