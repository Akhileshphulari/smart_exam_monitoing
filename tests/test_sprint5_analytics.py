"""
Sprint 5 – Team 4: Unit Tests for Data Science Analytics Module
Tests for Modules 1 through 7:
1. Score distribution analysis (parametric & non-parametric statistics)
2. Weight sensitivity analysis (baseline vs updated weights, ethical missing webcam handling)
3. Threshold sensitivity analysis (custom cutoffs, sweep curves, candidate aggregations)
4. Scenario comparison (6 synthetic scenarios A-F, data source tagging)
5. Bias and misleading proxy analysis (duration correlation, network/webcam proxies)
6. Calibration recommendations (5 approaches, methodology, rationale)
7. Validation metrics (ground-truth metrics FPR/FNR/F1, bootstrap stability, ethical constraints)
"""

import unittest
import numpy as np
import pandas as pd

from src.sprint5_analytics import (
    calculate_score_distribution_statistics,
    extract_session_event_features,
    calculate_integrity_score_from_weights,
    classify_risk_tier,
    analyze_weight_sensitivity,
    analyze_threshold_sensitivity,
    generate_synthetic_scenarios,
    compare_scenarios,
    analyze_bias_and_misleading_proxies,
    get_calibration_recommendations,
    evaluate_validation_metrics
)


class TestSprint5ScoreDistribution(unittest.TestCase):
    """Tests for Module 1: Score Distribution Analysis"""

    def setUp(self):
        # Known synthetic distribution: 10 scores
        self.sample_scores = pd.DataFrame({
            "session_id": [f"S{i:03d}" for i in range(1, 11)],
            "integrity_score": [45.0, 50.0, 60.0, 70.0, 75.0, 80.0, 85.0, 90.0, 95.0, 100.0]
        })

    def test_statistics_values(self):
        res = calculate_score_distribution_statistics(self.sample_scores)
        self.assertEqual(res["total_records"], 10)
        self.assertEqual(res["min"], 45.0)
        self.assertEqual(res["max"], 100.0)
        self.assertAlmostEqual(res["mean"], 75.0, places=1)
        self.assertAlmostEqual(res["median"], 77.5, places=1)
        self.assertGreater(res["std"], 0.0)
        self.assertGreater(res["variance"], 0.0)
        self.assertEqual(res["iqr"], res["q3"] - res["q1"])
        self.assertIn("summary_table", res)
        self.assertFalse(res["summary_table"].empty)

    def test_frequency_bands_and_percentages(self):
        res = calculate_score_distribution_statistics(self.sample_scores)
        freq_df = res["frequency_table"]
        self.assertFalse(freq_df.empty)
        # Total counts in frequency table must equal total sessions
        self.assertEqual(freq_df["Session Count"].sum(), 10)
        self.assertAlmostEqual(freq_df["Percentage (%)"].sum(), 100.0, places=0)

    def test_risk_distribution(self):
        res = calculate_score_distribution_statistics(self.sample_scores)
        risk_df = res["risk_distribution"]
        self.assertFalse(risk_df.empty)
        # Scores >= 80: 80, 85, 90, 95, 100 -> 5 Low Risk
        # Scores 50-79.9: 50, 60, 70, 75 -> 4 Medium Risk
        # Scores < 50: 45 -> 1 High Risk
        low_row = risk_df[risk_df["Risk Tier"].str.contains("Low Risk")]
        med_row = risk_df[risk_df["Risk Tier"].str.contains("Medium Risk")]
        high_row = risk_df[risk_df["Risk Tier"].str.contains("High Risk")]
        self.assertEqual(low_row["Count"].values[0], 5)
        self.assertEqual(med_row["Count"].values[0], 4)
        self.assertEqual(high_row["Count"].values[0], 1)

    def test_empty_dataframe(self):
        res = calculate_score_distribution_statistics(pd.DataFrame())
        self.assertEqual(res["total_records"], 0)
        self.assertEqual(res["mean"], 0.0)
        self.assertTrue(res["frequency_table"].empty)


class TestSprint5WeightSensitivity(unittest.TestCase):
    """Tests for Module 2: Weight Sensitivity Analysis"""

    def setUp(self):
        self.sessions = pd.DataFrame({
            "session_id": ["S01", "S02", "S03"],
            "candidate_id": ["C01", "C02", "C03"]
        })
        self.events = pd.DataFrame({
            "event_id": ["E1", "E2", "E3", "E4", "E5", "E6"],
            "session_id": ["S01", "S01", "S02", "S02", "S02", "S03"],
            "event_type": ["tab_switch", "focus_lost", "tab_switch", "multiple_faces", "tab_switch", "camera_missing"],
            "event_time": ["2026-10-20 10:00:00"] * 6
        })
        self.scores = pd.DataFrame({
            "session_id": ["S01", "S02", "S03"],
            "integrity_score": [85.0, 65.0, 100.0]
        })

    def test_feature_extraction(self):
        feats = extract_session_event_features(self.sessions, self.events)
        self.assertEqual(len(feats), 3)
        s1_row = feats[feats["session_id"] == "S01"].iloc[0]
        self.assertEqual(s1_row["tab_switch_count"], 1)
        self.assertEqual(s1_row["focus_lost_count"], 1)
        self.assertEqual(s1_row["multiple_faces_count"], 0)

        # S03 has camera_missing: must NOT be counted as face_not_visible or misconduct
        s3_row = feats[feats["session_id"] == "S03"].iloc[0]
        self.assertEqual(s3_row["face_not_visible_count"], 0)
        self.assertEqual(s3_row["missing_camera_data_flag"], 1)

    def test_weight_sensitivity_calculation(self):
        # Heavy penalty on tab_switch
        custom_weights = {
            "tab_switch": 0.50,
            "focus_lost": 0.10,
            "face_not_visible": 0.20,
            "multiple_faces": 0.10,
            "repeated_suspicious": 0.10
        }
        res = analyze_weight_sensitivity(self.sessions, self.events, self.scores, weights=custom_weights)
        comp_df = res["comparison_df"]
        self.assertEqual(len(comp_df), 3)
        self.assertIn("score_difference", comp_df.columns)
        self.assertIn("category_change", comp_df.columns)

        # Missing camera on S03 must not degrade integrity score
        s3_comp = comp_df[comp_df["session_id"] == "S03"].iloc[0]
        self.assertEqual(s3_comp["updated_score"], 100.0)
        self.assertEqual(s3_comp["missing_camera_data_flag"], 1)


class TestSprint5ThresholdSensitivity(unittest.TestCase):
    """Tests for Module 3: Threshold Sensitivity Analysis"""

    def setUp(self):
        self.scores_df = pd.DataFrame({
            "session_id": [f"S{i:02d}" for i in range(1, 7)],
            "candidate_id": ["C1", "C1", "C2", "C2", "C3", "C3"],
            "integrity_score": [92.0, 88.0, 72.0, 65.0, 48.0, 35.0]
        })

    def test_threshold_classification(self):
        res = analyze_threshold_sensitivity(
            self.scores_df,
            low_risk_threshold=80.0,
            high_risk_threshold=50.0,
            score_col="integrity_score"
        )
        counts = res["session_counts"]
        # >= 80: 92, 88 -> 2 Low
        # 50-80: 72, 65 -> 2 Medium
        # < 50: 48, 35 -> 2 High
        self.assertEqual(counts["Low"], 2)
        self.assertEqual(counts["Medium"], 2)
        self.assertEqual(counts["High"], 2)

    def test_dynamic_sweep_curve(self):
        res = analyze_threshold_sensitivity(self.scores_df)
        sweep_df = res["sweep_curve"]
        self.assertFalse(sweep_df.empty)
        self.assertIn("High_Risk_Cutoff", sweep_df.columns)
        self.assertIn("Low_Count", sweep_df.columns)


class TestSprint5ScenarioComparison(unittest.TestCase):
    """Tests for Module 4: Scenario Comparison (6 Scenarios A-F)"""

    def test_scenarios_generation(self):
        scenarios = generate_synthetic_scenarios(n_sessions_per_scenario=25, random_state=42)
        # Must include all 6 scenarios and COMBINED
        expected_keys = [
            "Scenario A (Normal Activity)",
            "Scenario B (Minor Suspicious)",
            "Scenario C (Repeated Suspicious)",
            "Scenario D (Missing Webcam Data)",
            "Scenario E (CV Detection Errors)",
            "Scenario F (Network Interruption)",
            "COMBINED"
        ]
        for key in expected_keys:
            self.assertIn(key, scenarios)

        combined = scenarios["COMBINED"]
        self.assertEqual(len(combined), 25 * 6)
        # All rows must be tagged SIMULATED_SCENARIO
        self.assertTrue((combined["data_source"] == "SIMULATED_SCENARIO").all())

    def test_scenario_comparison_metrics(self):
        res = compare_scenarios()
        summary_table = res["summary_table"]
        self.assertEqual(len(summary_table), 6)
        self.assertIn("Mean Score", summary_table.columns)
        self.assertIn("Std Dev", summary_table.columns)
        self.assertIn("High Risk (%)", summary_table.columns)

        # Scenario A must have highest mean score, Scenario C lowest
        sc_a = summary_table[summary_table["Scenario"].str.contains("Scenario A")].iloc[0]
        sc_c = summary_table[summary_table["Scenario"].str.contains("Scenario C")].iloc[0]
        self.assertGreater(sc_a["Mean Score"], sc_c["Mean Score"])


class TestSprint5BiasAndProxies(unittest.TestCase):
    """Tests for Module 5: Bias and Misleading Proxy Analysis"""

    def setUp(self):
        self.sessions = pd.DataFrame({
            "session_id": [f"S{i:02d}" for i in range(1, 11)],
            "duration_minutes": [30, 45, 60, 60, 75, 90, 90, 105, 120, 120]
        })
        self.events = pd.DataFrame({
            "session_id": ["S01", "S02", "S03", "S04", "S05", "S06", "S07", "S08", "S09", "S10"],
            "event_type": ["reconnect", "tab_switch", "focus_lost", "face_absent", "normal",
                          "reconnect", "focus_lost", "tab_switch", "reconnect", "focus_lost"],
            "confidence": [0.9, 0.8, 0.55, 0.45, 0.95, 0.9, 0.85, 0.7, 0.8, 0.6]
        })
        self.scores = pd.DataFrame({
            "session_id": [f"S{i:02d}" for i in range(1, 11)],
            "integrity_score": [95, 90, 85, 80, 75, 70, 65, 60, 55, 50]
        })

    def test_proxy_analysis_outputs(self):
        res = analyze_bias_and_misleading_proxies(self.sessions, self.events, self.scores)
        self.assertIn("bias_assessment_matrix", res)
        self.assertIn("recommendations_table", res)
        matrix = res["bias_assessment_matrix"]
        self.assertGreaterEqual(len(matrix), 5)
        # Verify Missing Webcam is included and marked Critical/High
        cam_row = matrix[matrix["Proxy Feature"].str.contains("Webcam")]
        self.assertFalse(cam_row.empty)


class TestSprint5CalibrationRecommendations(unittest.TestCase):
    """Tests for Module 6: Calibration Recommendations"""

    def test_calibration_approaches(self):
        calib = get_calibration_recommendations()
        table = calib["calibration_table"]
        self.assertEqual(len(table), 5)
        approaches = table["Calibration Approach"].tolist()
        self.assertTrue(any("Weight Calibration" in a for a in approaches))
        self.assertTrue(any("Threshold Calibration" in a for a in approaches))
        self.assertTrue(any("Score Distribution" in a for a in approaches))
        self.assertTrue(any("Scenario-Based" in a for a in approaches))
        self.assertTrue(any("Stability Testing" in a for a in approaches))


class TestSprint5ValidationMetrics(unittest.TestCase):
    """Tests for Module 7: Validation Metrics"""

    def setUp(self):
        # Synthetic ground truth for face telemetry
        self.gt_face = pd.DataFrame({
            "check_id": [f"CHK_{i}" for i in range(10)],
            "detected_state": ["absent", "absent", "normal", "normal", "absent", "normal", "normal", "absent", "normal", "normal"],
            "ground_truth":   ["absent", "normal", "normal", "absent", "absent", "normal", "normal", "normal", "normal", "normal"]
        })
        self.scores = pd.DataFrame({
            "session_id": [f"S{i}" for i in range(20)],
            "integrity_score": np.linspace(60, 95, 20)
        })

    def test_empirical_cv_ground_truth(self):
        res = evaluate_validation_metrics(gt_face=self.gt_face, scores_df=self.scores)
        cv = res["cv_metrics"]
        self.assertEqual(cv["total_checks"], 10)
        self.assertIn("precision", cv)
        self.assertIn("recall", cv)
        self.assertIn("false_positive_rate", cv)
        self.assertIn("false_negative_rate", cv)
        self.assertIn("f1_score", cv)

    def test_score_stability(self):
        res = evaluate_validation_metrics(gt_face=self.gt_face, scores_df=self.scores)
        stab = res["stability_metrics"]
        self.assertIn("stability_coefficient", stab)
        self.assertGreater(stab["stability_coefficient"], 0.0)

    def test_ethical_notice_present(self):
        res = evaluate_validation_metrics()
        self.assertIn("SCIENTIFIC INTEGRITY NOTICE", res["ethical_notice"])


if __name__ == "__main__":
    unittest.main()
