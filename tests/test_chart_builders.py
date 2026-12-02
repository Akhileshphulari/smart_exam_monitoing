"""
Unit Tests for Team 4 Interactive Plotly Chart Builders & CSV Data Fidelity
Tests all 10 improved charts against real data/external/ and data/ CSV datasets,
filtered subsets, missing-value edge cases, and canonical styling/colors.
"""

import unittest
import numpy as np
import pandas as pd

from src.chart_builders import (
    CANONICAL_DEPT_ORDER,
    RISK_PALETTE,
    build_department_score_boxplot,
    build_elbow_line,
    build_event_category_donut,
    build_event_frequency_bar,
    build_event_intensity_heatmap,
    build_hourly_activity_line,
    build_integrity_histogram,
    build_kmeans_pca_scatter,
    build_risk_distribution_donut,
    build_session_activity_scatter,
    build_silhouette_bar,
    compute_outlier_analysis_bundle,
    order_departments,
    prepare_department_event_matrix,
)
from src.data_integration import DEFAULT_EXTERNAL_DIR, DEFAULT_FALLBACK_DIR, get_integrated_datasets
from src.event_analysis import analyze_event_distributions, analyze_hourly_patterns
from src.preprocessing import run_pipeline
from src.sprint7_analytics import build_master_session_frame, run_kmeans_clustering


class TestChartBuildersCSVFidelity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw_ext, _ = get_integrated_datasets(DEFAULT_EXTERNAL_DIR)
        cls.pipe_ext = run_pipeline(cls.raw_ext)
        cls.master_ext = build_master_session_frame(
            cls.pipe_ext["candidates"],
            cls.pipe_ext["sessions"],
            cls.pipe_ext["events"],
            cls.pipe_ext["scores"],
            cls.pipe_ext["risk"],
        )

        cls.raw_fb, _ = get_integrated_datasets(DEFAULT_FALLBACK_DIR)
        cls.pipe_fb = run_pipeline(cls.raw_fb)
        cls.master_fb = build_master_session_frame(
            cls.pipe_fb["candidates"],
            cls.pipe_fb["sessions"],
            cls.pipe_fb["events"],
            cls.pipe_fb["scores"],
            cls.pipe_fb["risk"],
        )

    def test_event_category_donut_and_frequency_bar_match_csv_totals(self):
        dist_ext = analyze_event_distributions(self.pipe_ext["events"])
        freq_tbl = dist_ext["frequency_table"]

        fig_donut = build_event_category_donut(freq_tbl)
        fig_bar = build_event_frequency_bar(freq_tbl)
        self.assertIsNotNone(fig_donut)
        self.assertIsNotNone(fig_bar)

        donut_sum = sum(int(v) for v in fig_donut.data[0].values)
        bar_sum = sum(int(y) for tr in fig_bar.data for y in tr.y)
        self.assertEqual(donut_sum, len(self.pipe_ext["events"]))
        self.assertEqual(bar_sum, len(self.pipe_ext["events"]))

        # Filtered single-category subset stays exact
        sub_events = self.pipe_ext["events"][self.pipe_ext["events"]["event_type"] == "focus_lost"].copy()
        sub_tbl = analyze_event_distributions(sub_events)["frequency_table"]
        sub_donut = build_event_category_donut(sub_tbl)
        self.assertEqual(sum(int(v) for v in sub_donut.data[0].values), len(sub_events))

        # Empty input returns None gracefully
        self.assertIsNone(build_event_category_donut(pd.DataFrame()))
        self.assertIsNone(build_event_frequency_bar(pd.DataFrame()))

    def test_department_score_boxplot_canonical_order_and_quartiles(self):
        fig_box, meta = build_department_score_boxplot(self.master_ext)
        self.assertIsNotNone(fig_box)
        self.assertTrue(meta["has_canonical_departments"])
        self.assertEqual(meta["departments"], CANONICAL_DEPT_ORDER)
        self.assertEqual(meta["n_valid"], 150)

        # Verify total points across the 4 department traces equal 150 and medians match direct CSV values
        trace_names = [tr.name for tr in fig_box.data]
        self.assertEqual(trace_names, CANONICAL_DEPT_ORDER)
        total_points = sum(len(tr.y) for tr in fig_box.data)
        self.assertEqual(total_points, 150)
        for tr in fig_box.data:
            dept_scores = self.master_ext.loc[self.master_ext["department"] == tr.name, "integrity_score"].dropna()
            self.assertAlmostEqual(float(pd.Series(tr.y).median()), float(dept_scores.median()), places=4)

        # Missing score rows are safely excluded without imputation
        noisy_df = self.master_ext.copy()
        noisy_df.loc[noisy_df.index[:3], "integrity_score"] = np.nan
        _, noisy_meta = build_department_score_boxplot(noisy_df)
        self.assertEqual(noisy_meta["n_excluded_missing"], 3)
        self.assertEqual(noisy_meta["n_valid"], 147)

        # Fallback dataset handles Group A/B/C/Unassigned cleanly
        fig_fb, meta_fb = build_department_score_boxplot(self.master_fb)
        self.assertIsNotNone(fig_fb)
        self.assertFalse(meta_fb["has_canonical_departments"])
        self.assertEqual(meta_fb["n_valid"], 100)

    def test_session_activity_scatter_and_consistent_risk_colors(self):
        fig_scat, meta = build_session_activity_scatter(self.master_ext)
        self.assertIsNotNone(fig_scat)
        self.assertEqual(meta["n_plotted"], 150)
        self.assertEqual(meta["n_dropped_missing"], 0)

        plotted_total = 0
        for tr in fig_scat.data:
            plotted_total += len(tr.x)
            if tr.name in RISK_PALETTE:
                self.assertEqual(tr.marker.color, RISK_PALETTE[tr.name])
        self.assertEqual(plotted_total, 150)

        # Missing duration safely dropped
        missing_dur = self.master_ext.copy()
        missing_dur.loc[missing_dur.index[:2], "duration_minutes"] = np.nan
        _, m2 = build_session_activity_scatter(missing_dur)
        self.assertEqual(m2["n_dropped_missing"], 2)
        self.assertEqual(m2["n_plotted"], 148)

    def test_hourly_event_activity_matches_csv_hourly_sums(self):
        hourly_ext = analyze_hourly_patterns(self.pipe_ext["events"])
        fig_hr = build_hourly_activity_line(hourly_ext)
        self.assertIsNotNone(fig_hr)
        self.assertEqual(sum(int(v) for v in fig_hr.data[0].y), len(self.pipe_ext["events"]))
        self.assertEqual(list(fig_hr.data[0].x), ["09:00", "10:00", "11:00", "12:00"])
        self.assertIsNone(build_hourly_activity_line(pd.DataFrame()))

    def test_event_intensity_heatmap_sums_match_csv_totals(self):
        mat_ext = prepare_department_event_matrix(
            self.pipe_ext["events"],
            self.pipe_ext["sessions"],
            self.pipe_ext["candidates"],
        )
        self.assertEqual(list(mat_ext.index), CANONICAL_DEPT_ORDER)
        self.assertEqual(int(mat_ext.values.sum()), len(self.pipe_ext["events"]))

        fig_hm = build_event_intensity_heatmap(
            self.pipe_ext["events"],
            self.pipe_ext["sessions"],
            self.pipe_ext["candidates"],
        )
        self.assertIsNotNone(fig_hm)
        self.assertEqual(int(np.sum(fig_hm.data[0].z)), 3747)

        mat_fb = prepare_department_event_matrix(
            self.pipe_fb["events"],
            self.pipe_fb["sessions"],
            self.pipe_fb["candidates"],
        )
        self.assertEqual(int(mat_fb.values.sum()), len(self.pipe_fb["events"]))
        self.assertIsNone(build_event_intensity_heatmap(pd.DataFrame(), pd.DataFrame(), pd.DataFrame()))

    def test_risk_donut_and_integrity_histogram(self):
        fig_rk = build_risk_distribution_donut(self.master_ext)
        self.assertIsNotNone(fig_rk)
        self.assertEqual(sum(int(v) for v in fig_rk.data[0].values), 150)

        fig_hist, h_meta = build_integrity_histogram(self.master_ext)
        self.assertIsNotNone(fig_hist)
        self.assertEqual(h_meta["n_valid"], 150)
        self.assertEqual(h_meta["n_missing"], 0)

        empty_scores = self.master_ext.copy()
        empty_scores["integrity_score"] = np.nan
        fig_empty, e_meta = build_integrity_histogram(empty_scores)
        self.assertIsNone(fig_empty)
        self.assertEqual(e_meta["n_missing"], 150)

    def test_kmeans_pca_elbow_and_silhouette_charts(self):
        km_res = run_kmeans_clustering(self.master_ext, n_clusters=3, random_state=42)
        self.assertTrue(km_res["feasible"])
        fig_pca = build_kmeans_pca_scatter(km_res)
        fig_el = build_elbow_line(km_res["elbow_df"], km_res["k_used"])
        fig_sil = build_silhouette_bar(km_res["elbow_df"], km_res["k_used"])
        self.assertIsNotNone(fig_pca)
        self.assertIsNotNone(fig_el)
        self.assertIsNotNone(fig_sil)
        self.assertIn("Silhouette =", fig_pca.layout.title.text)

        infeasible_km = run_kmeans_clustering(self.master_ext.head(2), n_clusters=3, random_state=42)
        self.assertFalse(infeasible_km["feasible"])
        self.assertIsNone(build_kmeans_pca_scatter(infeasible_km))

    def test_outlier_analysis_bundle_no_fake_imputation_and_native_boxplots(self):
        bundle = compute_outlier_analysis_bundle(
            self.pipe_ext["sessions"],
            self.pipe_ext["events"],
            self.pipe_ext["scores"],
        )
        self.assertIsNotNone(bundle["box_fig"])
        self.assertIsNotNone(bundle["count_fig"])
        self.assertEqual(len(bundle["box_fig"].data), 4)
        self.assertEqual(len(bundle["summary_df"]), 4)

        # Sessions missing integrity_score remain NaN (not imputed to 70.0)
        partial_scores = self.pipe_ext["scores"].iloc[5:].copy()
        bundle_partial = compute_outlier_analysis_bundle(
            self.pipe_ext["sessions"],
            self.pipe_ext["events"],
            partial_scores,
        )
        valid_score_row = bundle_partial["summary_df"][bundle_partial["summary_df"]["Numerical Feature"] == "Integrity Score"]
        self.assertEqual(int(valid_score_row["Valid N"].iloc[0]), len(self.pipe_ext["sessions"]) - 5)

        empty_bundle = compute_outlier_analysis_bundle(pd.DataFrame(), pd.DataFrame(), pd.DataFrame())
        self.assertIsNone(empty_bundle["box_fig"])
        self.assertIsNone(empty_bundle["count_fig"])

    def test_order_departments_helper(self):
        self.assertEqual(
            order_departments(["MECH", "CIVIL", "Group A", "ECE", "CSE", ""]),
            ["ECE", "CSE", "MECH", "CIVIL", "Group A", "Unassigned"],
        )


if __name__ == "__main__":
    unittest.main()
