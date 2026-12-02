import tempfile
import unittest
from pathlib import Path

from src.data_validation import (
    DEFAULT_VALIDATED_OUTPUT_DIR,
    run_validation_and_preprocessing,
)


class TestDataValidation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = run_validation_and_preprocessing(write_outputs=False)

    def test_original_files_preserved(self):
        self.assertTrue(self.result["originals_intact"])
        self.assertEqual(len(self.result["dq_table"]), 13)

    def test_event_collisions_preserved_and_reported_separately(self):
        p_sum = self.result["primary_events_summary"]
        r_sum = self.result["reference_events_summary"]

        # Primary keeps all 452 events with 0 repeated heartbeats
        self.assertEqual(len(self.result["primary_events_validated"]), 452)
        self.assertEqual(p_sum["raw_event_count"], 452)
        self.assertEqual(p_sum["unique_payload_event_count"], 452)
        self.assertEqual(p_sum["repeated_heartbeat_count"], 0)

        # Reference preserves all 3,747 events (unique event_id) and flags 174 repeated heartbeats
        ref_ev = self.result["reference_events_validated"]
        self.assertEqual(len(ref_ev), 3747)
        self.assertEqual(ref_ev["event_id"].nunique(), 3747)
        self.assertEqual(r_sum["raw_event_count"], 3747)
        self.assertEqual(r_sum["unique_payload_event_count"], 3573)
        self.assertEqual(r_sum["unique_ts_type_event_count"], 3566)
        self.assertEqual(r_sum["raw_heartbeat_count"], 2737)
        self.assertEqual(r_sum["repeated_heartbeat_count"], 174)
        self.assertEqual(r_sum["unique_heartbeat_count"], 2563)
        self.assertEqual(int(ref_ev["is_repeated_heartbeat"].sum()), 174)

    def test_candidate_left_join_no_session_unassigned_risk(self):
        p_rel = self.result["primary_relationship_summary"]
        r_rel = self.result["reference_relationship_summary"]
        self.assertEqual(p_rel["total_registered_candidates"], 100)
        self.assertEqual(p_rel["active_candidates"], 100)
        self.assertEqual(p_rel["no_session_candidates"], 0)

        self.assertEqual(r_rel["total_registered_candidates"], 100)
        self.assertEqual(r_rel["active_candidates"], 72)
        self.assertEqual(r_rel["no_session_candidates"], 28)
        self.assertEqual(r_rel["unassigned_risk_rows_for_no_session"], 28)

        ref_cand = self.result["reference_candidates_validated"]
        self.assertEqual(len(ref_cand), 100)
        no_sess = ref_cand[ref_cand["candidate_status"] == "No Session"]
        self.assertEqual(len(no_sess), 28)
        self.assertTrue(no_sess["highest_observed_session_risk"].isna().all())
        self.assertTrue(no_sess["high_risk_sessions"].isna().all())
        self.assertTrue((no_sess["risk_assignment_note"] == "No risk label assigned (No Session)").all())

    def test_risk_validation_and_s010_investigation(self):
        rk_sum = self.result["risk_validation"]["summary"]
        self.assertEqual(rk_sum["primary_sessions"], 100)
        self.assertEqual(rk_sum["primary_baseline_spec_matches"], 99)
        self.assertEqual(rk_sum["primary_baseline_spec_mismatches"], ["S010"])
        self.assertEqual(rk_sum["primary_non_integer_score_sessions"], ["S010"])

        s010 = rk_sum["s010_record"]
        self.assertEqual(s010["status"], "interrupted")
        self.assertAlmostEqual(s010["integrity_score"], 69.4)
        self.assertEqual(s010["risk_level"], "High")
        self.assertEqual(s010["baseline_spec_65_80"], "Medium")

        self.assertEqual(rk_sum["reference_sessions"], 150)
        self.assertEqual(rk_sum["reference_sprint5_spec_matches"], 150)
        self.assertEqual(rk_sum["reference_escalated_under_65"], 38)
        self.assertEqual(rk_sum["primary_shifted_under_50"], 36)

    def test_separate_output_folder_export(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir) / "validated_data"
            exported = run_validation_and_preprocessing(output_dir=out_dir, write_outputs=True)
            self.assertTrue(exported["originals_intact"])
            self.assertTrue((out_dir / "preprocessing_report.md").exists())
            self.assertTrue((out_dir / "data_quality_audit.csv").exists())
            self.assertTrue((out_dir / "primary" / "candidates_validated.csv").exists())
            self.assertTrue((out_dir / "reference_external" / "candidates_validated.csv").exists())
            self.assertTrue((out_dir / "s010_and_interrupted_audit.csv").exists())


if __name__ == "__main__":
    unittest.main()
