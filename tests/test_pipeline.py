# -*- coding: utf-8 -*-
"""Kiểm thử đơn vị cho pipeline dữ liệu, chống rò rỉ, chọn lag và dự báo ML13."""

from __future__ import annotations

import math
import unittest

import numpy as np

from src.config import FORBIDDEN_FEATURE_COLS, LAG_CANDIDATES
from src.data_loader import build_supervised_and_split, load_bike_data
from src.models import (
    extract_linear_coefficients,
    train_linear_model,
    tune_lag_on_validation,
    verify_metrics_against_sklearn,
)
from src.preprocessing import compute_domain_bounds, extract_features_from_history


class TestBikeSharingML13Pipeline(unittest.TestCase):
    """Bộ kiểm thử toàn vẹn quy trình ML13 theo chuẩn bài mẫu."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.series_df, cls.context_df, cls.audit_meta = load_bike_data()
        cls.splits = build_supervised_and_split(cls.series_df, lag_candidates=LAG_CANDIDATES)
        cls.domain_bounds = compute_domain_bounds(cls.splits.train_df["cnt_lag_0"])

    def test_dataset_integrity_and_dropped_leak_cols(self) -> None:
        self.assertEqual(len(self.series_df), 731)
        self.assertEqual(list(self.series_df.columns), ["dteday", "cnt"])
        self.assertEqual(self.audit_meta["missing_values_total"], 0)
        self.assertEqual(self.audit_meta["duplicate_dates"], 0)
        self.assertTrue(self.audit_meta["is_continuous"])
        self.assertEqual(set(self.audit_meta["dropped_leakage_columns"]), {"casual", "registered"})

    def test_chronological_split_and_zero_temporal_leakage(self) -> None:
        self.assertEqual(self.splits.leakage_audit["status"], "PASS")
        overlaps = self.splits.split_info["date_target_overlaps"]
        self.assertEqual(overlaps["train_val"], 0)
        self.assertEqual(overlaps["train_test"], 0)
        self.assertEqual(overlaps["val_test"], 0)

        self.assertEqual(len(self.splits.train_df), 489)
        self.assertEqual(len(self.splits.val_df), 105)
        self.assertEqual(len(self.splits.test_df), 105)
        self.assertLess(self.splits.train_df["date_target"].max(), self.splits.val_df["date_t"].min())
        self.assertLess(self.splits.val_df["date_target"].max(), self.splits.test_df["date_t"].min())

    def test_custom_metrics_match_sklearn(self) -> None:
        verify = verify_metrics_against_sklearn()
        self.assertLess(verify["max_diff_mae"], 1e-9)
        self.assertLess(verify["max_diff_rmse"], 1e-9)
        self.assertLess(verify["max_diff_r2"], 1e-9)

    def test_validation_tuning_and_scaler_fit_only_on_train(self) -> None:
        tuning_df, best_overall, best_lag_only, _, _ = tune_lag_on_validation(
            self.splits.train_df, self.splits.val_df, lag_candidates=LAG_CANDIDATES
        )
        self.assertEqual(best_overall.model_name, "LR(L=5 + roll(7,14))")
        self.assertEqual(best_lag_only.model_name, "LR(L=28)")
        self.assertGreater(len(tuning_df), 20)

        feats = list(best_overall.feature_cols)
        for col in feats:
            self.assertNotIn(col, FORBIDDEN_FEATURE_COLS)

        pipe = train_linear_model(self.splits.train_df[feats], self.splits.train_df["y_target"])
        scaler = pipe.named_steps["scaler"]
        np.testing.assert_allclose(
            scaler.mean_,
            self.splits.train_df[feats].mean().to_numpy(),
            rtol=1e-6,
        )
        coef_info = extract_linear_coefficients(pipe, feats, X_verify=self.splits.test_df[feats])
        self.assertLess(coef_info["verification_max_abs_diff"], 1e-8)

    def test_history_validation_and_feature_extraction(self) -> None:
        feats = ["cnt_lag_0", "cnt_lag_1", "cnt_lag_2", "cnt_lag_3", "cnt_lag_4", "rolling_mean_7_t", "rolling_mean_14_t"]
        valid_hist = [4200.0 + 50.0 * i for i in range(14)]
        ok, errs, df_x, _ = extract_features_from_history(valid_hist, feats, required_history=14, domain_bounds=self.domain_bounds)
        self.assertTrue(ok, msg=str(errs))
        self.assertEqual(df_x.shape, (1, 7))
        self.assertTrue(math.isclose(float(df_x["cnt_lag_0"].iloc[0]), valid_hist[-1], abs_tol=1e-9))

        # Thiếu độ dài -> lỗi
        ok_short, errs_short, _, _ = extract_features_from_history([4000.0, 4100.0], feats, required_history=14)
        self.assertFalse(ok_short)
        self.assertTrue(len(errs_short) >= 1)

        # Số âm -> lỗi
        ok_neg, errs_neg, _, _ = extract_features_from_history([4000.0] * 13 + [-10.0], feats, required_history=14)
        self.assertFalse(ok_neg)
        self.assertTrue(len(errs_neg) >= 1)


if __name__ == "__main__":
    unittest.main()
