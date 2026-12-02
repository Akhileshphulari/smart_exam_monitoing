"""
Unit Tests for Sprint 3 & Sprint 4 Validation Suite and Applied Bug Fixes.
Verifies:
1. All original CSV files preserved untouched (SHA-256 unchanged).
2. Event taxonomy coverage across all 8 normalized & raw categories (`specific_counts`).
3. Collision, heartbeat N/A confidence, raw schema timestamps, and intra-session chronological checks.
4. No fabricated hardcoded metrics in `evaluate_test_datasets`.
5. `mode` & `dataset` column present in descriptive statistics; no `fillna(70.0)` or duplicate `face_absent` col in outlier matrix.
6. End-to-end Sprint 3 & 4 output artifact generation (`outputs/sprint3_sprint4/`).
"""

import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

from src.data_integration import DEFAULT_EXTERNAL_DIR, get_integrated_datasets
from src.event_analysis import analyze_event_distributions
from src.outlier_detection import build_outlier_feature_matrix
from src.preprocessing import run_pipeline
from src.sprint3_sprint4_validation import run_sprint3_sprint4_validation
from src.sprint5_analytics import calculate_score_distribution_statistics
from src.statistical_validation import (
    check_missing_duplicate_events,
    compute_correlation_analysis,
    compute_descriptive_statistics,
    detect_intra_session_order_issues,
    detect_out_of_order_timestamps,
    evaluate_test_datasets,
)


class TestSprint3Sprint4ValidationAndFixes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        raw_ext, _ = get_integrated_datasets(DEFAULT_EXTERNAL_DIR)
        cls.pipe_ext = run_pipeline(raw_ext)

    def test_event_distributions_covers_all_external_categories(self):
        res = analyze_event_distributions(self.pipe_ext["events"])
        sc = res["specific_counts"]
        self.assertEqual(sc["audio_detected"], 180)
        self.assertEqual(sc["multiple_faces"], 67)
        self.assertEqual(sc["unauthorized_device"], 66)
        self.assertEqual(sum(sc.values()), len(self.pipe_ext["events"]))

    def test_missing_collision_and_raw_chronology_validators(self):
        ev_raw = pd.read_csv(DEFAULT_EXTERNAL_DIR / "events.csv")
        ss_raw = pd.read_csv(DEFAULT_EXTERNAL_DIR / "sessions.csv")

        chk = check_missing_duplicate_events(ev_raw)
        self.assertEqual(chk["heartbeat_missing_confidence_count"], 2737)
        self.assertEqual(chk["unexpected_missing_cells"], 0)
        self.assertEqual(chk["repeated_heartbeat_count"], 174)
        self.assertEqual(chk["same_timestamp_collisions"], 306)
        self.assertEqual(chk["bad_timestamp_count"], 0)

        ooo = detect_out_of_order_timestamps(ev_raw, ss_raw)
        self.assertEqual(len(ooo), 0)

        intra = detect_intra_session_order_issues(ev_raw)
        self.assertEqual(intra["total_sessions"], 150)
        self.assertEqual(intra["unsorted_sessions"], 150)

    def test_evaluate_test_datasets_computes_real_confusion_counts(self):
        res = evaluate_test_datasets(self.pipe_ext["events"], self.pipe_ext["sessions"])
        total_cm = res["tp"] + res["fp"] + res["fn"] + res["tn"]
        self.assertEqual(total_cm, res["synthetic_summary"]["total_events"])
        self.assertEqual(res["data_source"], "SYNTHETIC_BENCHMARK (seed=42)")
        expected_acc = round((res["tp"] + res["tn"]) / total_cm, 4)
        self.assertAlmostEqual(res["accuracy"], expected_acc, places=4)

    def test_descriptive_stats_include_mode_and_outlier_matrix_has_no_fake_imputation(self):
        desc = compute_descriptive_statistics(
            self.pipe_ext["sessions"],
            self.pipe_ext["events"],
            self.pipe_ext["scores"],
        )
        tbl = desc["summary_table"]
        self.assertIn("mode", tbl.columns)
        self.assertIn("dataset", tbl.columns)

        s5_stats = calculate_score_distribution_statistics(self.pipe_ext["scores"])
        self.assertIn("mode", s5_stats)
        self.assertGreater(s5_stats["mode_count"], 1)

        # Partial scores remain NaN rather than filled with 70.0
        partial_scores = self.pipe_ext["scores"].iloc[10:].copy()
        f_mat = build_outlier_feature_matrix(
            self.pipe_ext["sessions"],
            self.pipe_ext["events"],
            partial_scores,
        )
        self.assertEqual(int(f_mat["integrity_score"].isna().sum()), 10)
        corr = compute_correlation_analysis(f_mat)
        self.assertNotIn("face_absent_count", corr.columns)
        self.assertIn("face_absence_count", corr.columns)

    def test_sprint3_sprint4_export_bundle_and_preserve_originals(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            out = run_sprint3_sprint4_validation(Path(tmpdir))
            self.assertTrue(out["originals_intact"])
            self.assertEqual(len(out["files_written"]), 10)  # 2 md + 2 csv + 6 png
            for fp in out["files_written"]:
                p = Path(fp)
                self.assertTrue(p.exists(), f"Missing output file: {p}")
                self.assertGreater(p.stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
