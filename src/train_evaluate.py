# -*- coding: utf-8 -*-
"""Điểm chạy thực nghiệm chính cho đề tài ML13: EDA, chia tập không rò rỉ, chọn lag, đánh giá và xuất 7 biểu đồ."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import joblib
import pandas as pd

from src.config import (
    FIGURES_DIR,
    LAG_CANDIDATES,
    METRICS_DIR,
    MODELS_DIR,
    PROJECT_META,
    SCOPE_NOTICE,
    setup_windows_utf8_console,
)
from src.data_loader import (
    build_supervised_and_split,
    compute_eda_summary,
    load_bike_data,
)
from src.models import (
    analyze_top_large_errors,
    build_worked_example,
    compute_regression_metrics,
    extract_linear_coefficients,
    predict_naive,
    predict_seasonal_naive_weekly,
    train_linear_model,
    tune_lag_on_validation,
    verify_metrics_against_sklearn,
)
from src.preprocessing import compute_domain_bounds, extract_features_from_history
from src.visualization import (
    plot_actual_vs_predicted_test,
    plot_cnt_time_series_eda,
    plot_coefficients_and_top_errors,
    plot_lag_tuning_validation,
    plot_residual_analysis,
    plot_train_val_test_split,
    plot_year_season_boxplots,
)


def _save_json(data: Dict[str, Any] | List[Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def run_pipeline() -> Dict[str, Any]:
    """Thực thi toàn bộ quy trình thực nghiệm ML13 từ day.csv tới mô hình, metrics và 7 biểu đồ."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Đọc day.csv, xóa ngay casual/registered, kiểm tra toàn vẹn & EDA
    series_df, context_df, audit_meta = load_bike_data()
    eda_summary = compute_eda_summary(series_df, context_df, audit_meta)

    # 2. Kiểm chứng hàm MAE/RMSE/R2 tự cài đặt khớp scikit-learn (< 1e-9)
    metric_verify = verify_metrics_against_sklearn()

    # 3. Tạo đặc trưng trễ + trung bình trượt có dịch, chia Train/Val/Test theo thời gian & kiểm chứng chống leakage
    splits = build_supervised_and_split(series_df, lag_candidates=LAG_CANDIDATES)
    eda_summary["split_info"] = splits.split_info
    eda_summary["leakage_audit"] = splits.leakage_audit

    train_val_df = pd.concat([splits.train_df, splits.val_df], axis=0, ignore_index=True)
    domain_bounds = compute_domain_bounds(train_val_df["cnt_lag_0"])
    eda_summary["train_val_cnt_bounds"] = domain_bounds
    _save_json(eda_summary, METRICS_DIR / "eda_summary.json")

    # Lưu bảng minh họa X(t) -> y(t+1) (L=7 + roll7, 8 dòng đầu + 3 dòng cuối)
    demo_cols = [
        "date_t", "date_target",
        "cnt_lag_0", "cnt_lag_1", "cnt_lag_2", "cnt_lag_3", "cnt_lag_4", "cnt_lag_5", "cnt_lag_6",
        "rolling_mean_7_t", "y_target",
    ]
    t1_df = pd.concat([splits.sup_df[demo_cols].head(8), splits.sup_df[demo_cols].tail(3)], ignore_index=True)
    t1_df["date_t"] = t1_df["date_t"].dt.strftime("%Y-%m-%d")
    t1_df["date_target"] = t1_df["date_target"].dt.strftime("%Y-%m-%d")
    t1_df.to_csv(METRICS_DIR / "table1_supervised_example.csv", index=False, encoding="utf-8-sig")

    # 4. Khảo sát chọn số lag L và trung bình trượt CHỈ trên tập Validation
    tuning_df, best_overall, best_lag_only, best_mae_cfg, val_baselines = tune_lag_on_validation(
        splits.train_df, splits.val_df, lag_candidates=LAG_CANDIDATES
    )
    tuning_df.to_csv(METRICS_DIR / "lag_tuning.csv", index=False, encoding="utf-8-sig")

    # 5. Huấn luyện & đánh giá cuối cùng trên tập Test (cả Train fit và Train+Val refit)
    y_test = splits.test_df["y_target"]
    pred_naive_test = predict_naive(splits.test_df["cnt_lag_0"])
    pred_snaive_test = predict_seasonal_naive_weekly(splits.test_df["cnt_lag_6"])

    m_naive_test = compute_regression_metrics(y_test, pred_naive_test)
    m_snaive_test = compute_regression_metrics(y_test, pred_snaive_test)

    def _imp(base: float, val: float) -> float:
        return round((base - val) / base * 100.0, 2) if base > 0 else 0.0

    # Fit trên Train & Refit trên Train+Val cho cả Best Lag-Only và Best Overall
    best_feats = list(best_overall.feature_cols)
    lag_only_feats = list(best_lag_only.feature_cols)

    pipe_lag_train = train_linear_model(splits.train_df[lag_only_feats], splits.train_df["y_target"])
    pipe_lag_refit = train_linear_model(train_val_df[lag_only_feats], train_val_df["y_target"])

    pipe_best_train = train_linear_model(splits.train_df[best_feats], splits.train_df["y_target"])
    pipe_best_refit = train_linear_model(train_val_df[best_feats], train_val_df["y_target"])

    pred_lag_tr_test = pipe_lag_train.predict(splits.test_df[lag_only_feats])
    pred_lag_refit_test = pipe_lag_refit.predict(splits.test_df[lag_only_feats])
    pred_best_tr_test = pipe_best_train.predict(splits.test_df[best_feats])
    pred_best_refit_test = pipe_best_refit.predict(splits.test_df[best_feats])

    m_lag_tr = compute_regression_metrics(y_test, pred_lag_tr_test)
    m_lag_refit = compute_regression_metrics(y_test, pred_lag_refit_test)
    m_best_tr = compute_regression_metrics(y_test, pred_best_tr_test)
    m_best_refit = compute_regression_metrics(y_test, pred_best_refit_test)

    test_comparison_rows = [
        {
            "mo_hinh": "Baseline Naive (cnt(t))",
            "tap_huan_luyen": "Không huấn luyện",
            "so_dac_trung": 1,
            "test_mae": round(m_naive_test["mae"], 4),
            "test_rmse": round(m_naive_test["rmse"], 4),
            "test_r2": round(m_naive_test["r2"], 4),
            "residual_mean": round(m_naive_test["residual_mean"], 4),
            "giam_mae_vs_naive_pct": 0.0,
            "giam_rmse_vs_naive_pct": 0.0,
        },
        {
            "mo_hinh": "Seasonal Naive tuần (cnt(t-6))",
            "tap_huan_luyen": "Không huấn luyện",
            "so_dac_trung": 1,
            "test_mae": round(m_snaive_test["mae"], 4),
            "test_rmse": round(m_snaive_test["rmse"], 4),
            "test_r2": round(m_snaive_test["r2"], 4),
            "residual_mean": round(m_snaive_test["residual_mean"], 4),
            "giam_mae_vs_naive_pct": _imp(m_naive_test["mae"], m_snaive_test["mae"]),
            "giam_rmse_vs_naive_pct": _imp(m_naive_test["rmse"], m_snaive_test["rmse"]),
        },
        {
            "mo_hinh": f"{best_lag_only.model_name} (chỉ lag)",
            "tap_huan_luyen": "Train",
            "so_dac_trung": len(lag_only_feats),
            "test_mae": round(m_lag_tr["mae"], 4),
            "test_rmse": round(m_lag_tr["rmse"], 4),
            "test_r2": round(m_lag_tr["r2"], 4),
            "residual_mean": round(m_lag_tr["residual_mean"], 4),
            "giam_mae_vs_naive_pct": _imp(m_naive_test["mae"], m_lag_tr["mae"]),
            "giam_rmse_vs_naive_pct": _imp(m_naive_test["rmse"], m_lag_tr["rmse"]),
        },
        {
            "mo_hinh": f"{best_lag_only.model_name} (chỉ lag)",
            "tap_huan_luyen": "Train + Val (Refit)",
            "so_dac_trung": len(lag_only_feats),
            "test_mae": round(m_lag_refit["mae"], 4),
            "test_rmse": round(m_lag_refit["rmse"], 4),
            "test_r2": round(m_lag_refit["r2"], 4),
            "residual_mean": round(m_lag_refit["residual_mean"], 4),
            "giam_mae_vs_naive_pct": _imp(m_naive_test["mae"], m_lag_refit["mae"]),
            "giam_rmse_vs_naive_pct": _imp(m_naive_test["rmse"], m_lag_refit["rmse"]),
        },
        {
            "mo_hinh": f"{best_overall.model_name}",
            "tap_huan_luyen": "Train",
            "so_dac_trung": len(best_feats),
            "test_mae": round(m_best_tr["mae"], 4),
            "test_rmse": round(m_best_tr["rmse"], 4),
            "test_r2": round(m_best_tr["r2"], 4),
            "residual_mean": round(m_best_tr["residual_mean"], 4),
            "giam_mae_vs_naive_pct": _imp(m_naive_test["mae"], m_best_tr["mae"]),
            "giam_rmse_vs_naive_pct": _imp(m_naive_test["rmse"], m_best_tr["rmse"]),
        },
        {
            "mo_hinh": f"{best_overall.model_name} [CHÍNH THỨC]",
            "tap_huan_luyen": "Train + Val (Refit)",
            "so_dac_trung": len(best_feats),
            "test_mae": round(m_best_refit["mae"], 4),
            "test_rmse": round(m_best_refit["rmse"], 4),
            "test_r2": round(m_best_refit["r2"], 4),
            "residual_mean": round(m_best_refit["residual_mean"], 4),
            "giam_mae_vs_naive_pct": _imp(m_naive_test["mae"], m_best_refit["mae"]),
            "giam_rmse_vs_naive_pct": _imp(m_naive_test["rmse"], m_best_refit["rmse"]),
        },
    ]
    pd.DataFrame(test_comparison_rows).to_csv(
        METRICS_DIR / "test_comparison.csv", index=False, encoding="utf-8-sig"
    )

    # 6. Trích xuất hệ số gốc & chuẩn hóa (kiểm chứng sai lệch < 1e-8)
    coef_info = extract_linear_coefficients(
        pipe_best_refit, best_feats, X_verify=splits.test_df[best_feats]
    )
    pd.DataFrame(coef_info["features"]).to_csv(
        METRICS_DIR / "coefficients.csv", index=False, encoding="utf-8-sig"
    )

    # 7. Minh họa tính tay trên 1 ngày Test tiêu biểu & Phân tích Top 10 ngày sai số lớn nhất
    worked_example = build_worked_example(splits.test_df, pipe_best_refit, best_feats, coef_info)
    top_errors_df = analyze_top_large_errors(
        splits.test_df, pred_best_refit_test, pred_naive_test, context_df, top_k=10
    )
    top_errors_df.to_csv(METRICS_DIR / "top10_large_errors.csv", index=False, encoding="utf-8-sig")

    # 8. Lưu mô hình joblib và metadata + domain bounds cho src.predict
    req_history = max(
        best_overall.lag_L,
        max(best_overall.rolling_windows) if best_overall.rolling_windows else 1,
    )
    joblib.dump(pipe_best_refit, MODELS_DIR / "linear_regression_best_pipeline.joblib")
    joblib.dump(pipe_lag_refit, MODELS_DIR / "linear_regression_lag_only.joblib")

    model_metadata: Dict[str, Any] = {
        "project": PROJECT_META,
        "best_model_name": best_overall.model_name,
        "lag_L": best_overall.lag_L,
        "rolling_windows": list(best_overall.rolling_windows),
        "feature_names": best_feats,
        "required_history": int(req_history),
        "lag_only_model_name": best_lag_only.model_name,
        "lag_only_feature_names": lag_only_feats,
        "test_mae": round(m_best_refit["mae"], 4),
        "test_rmse": round(m_best_refit["rmse"], 4),
        "test_r2": round(m_best_refit["r2"], 4),
        "domain_bounds": domain_bounds,
        "equation": coef_info["equation"],
    }
    _save_json(model_metadata, MODELS_DIR / "model_metadata.json")

    # 9. Sinh 3 tình huống demo tiêu biểu (bình thường, cú sốc bão Sandy, ngoài dữ liệu 2013-01-01)
    demo_specs = [
        ("Ngày bình thường trong tập Test (t = 2012-10-15 -> 2012-10-16)", "2012-10-15"),
        ("Ngày cú sốc siêu bão Sandy (t = 2012-10-28 -> 2012-10-29)", "2012-10-28"),
        ("Dự báo ngày ngoài tập dữ liệu (t = 2012-12-31 -> 2013-01-01)", "2012-12-31"),
    ]
    demo_results: List[Dict[str, Any]] = []
    for title, date_str in demo_specs:
        dt = pd.Timestamp(date_str)
        idx = int(series_df.index[series_df["dteday"] == dt][0])
        hist_vals = series_df.iloc[idx - req_history + 1 : idx + 1]["cnt"].tolist()
        ok, errs, df_x, _ = extract_features_from_history(hist_vals, best_feats, req_history)
        if not ok:
            raise ValueError(f"Mẫu demo lỗi: {errs}")
        pred_lr = float(pipe_best_refit.predict(df_x)[0])
        pred_nv = float(hist_vals[-1])
        actual_val = float(series_df.iloc[idx + 1]["cnt"]) if idx + 1 < len(series_df) else None
        demo_results.append(
            {
                "name": title,
                "date_t": date_str,
                "date_target": (dt + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
                "cnt_t": round(pred_nv, 1),
                "pred_linear_cnt": round(pred_lr, 2),
                "pred_naive_cnt": round(pred_nv, 2),
                "ci_rmse_low": round(max(0.0, pred_lr - m_best_refit["rmse"]), 1),
                "ci_rmse_high": round(pred_lr + m_best_refit["rmse"], 1),
                "actual_cnt": round(actual_val, 1) if actual_val is not None else None,
                "error_linear": round(actual_val - pred_lr, 2) if actual_val is not None else None,
            }
        )
    _save_json(demo_results, METRICS_DIR / "demo_predictions.json")

    # 10. Tổng hợp toàn bộ kết quả đánh giá
    eval_payload: Dict[str, Any] = {
        "project": PROJECT_META,
        "metric_verification_vs_sklearn": metric_verify,
        "leakage_audit": splits.leakage_audit,
        "validation_selection": {
            "best_overall": best_overall.model_name,
            "best_overall_val_mae": round(best_overall.val_mae, 4),
            "best_overall_val_rmse": round(best_overall.val_rmse, 4),
            "best_lag_only": best_lag_only.model_name,
            "best_mae_model": best_mae_cfg.model_name,
            "val_baselines": val_baselines,
        },
        "linear_coefficients": coef_info,
        "test_metrics": {
            "baseline_naive": m_naive_test,
            "seasonal_naive_weekly": m_snaive_test,
            "best_lag_only_refit": m_lag_refit,
            "best_overall_train_fit": m_best_tr,
            "best_overall_refit_official": m_best_refit,
        },
        "test_improvement_vs_naive": {
            "mae_reduction_cnt": round(m_naive_test["mae"] - m_best_refit["mae"], 4),
            "mae_reduction_pct": _imp(m_naive_test["mae"], m_best_refit["mae"]),
            "rmse_reduction_cnt": round(m_naive_test["rmse"] - m_best_refit["rmse"], 4),
            "rmse_reduction_pct": _imp(m_naive_test["rmse"], m_best_refit["rmse"]),
        },
        "worked_example": worked_example,
        "worst_test_day": top_errors_df.iloc[0].to_dict(),
    }
    _save_json(eval_payload, METRICS_DIR / "evaluation_results.json")

    # 11. Xuất đầy đủ 7 biểu đồ PNG 300 DPI (01..07)
    plot_cnt_time_series_eda(
        series_df, eda_summary["autocorrelation_lag1_to_14"], FIGURES_DIR / "01_cnt_time_series_eda.png"
    )
    plot_year_season_boxplots(context_df, FIGURES_DIR / "02_year_season_boxplots.png")
    plot_train_val_test_split(
        series_df, splits.train_df, splits.val_df, splits.test_df, FIGURES_DIR / "03_train_val_test_split.png"
    )
    plot_lag_tuning_validation(
        tuning_df,
        best_overall.model_name,
        best_overall.lag_L,
        best_overall.val_mae,
        best_overall.val_rmse,
        val_baselines,
        FIGURES_DIR / "04_lag_tuning_validation.png",
    )
    plot_actual_vs_predicted_test(
        splits.test_df,
        pred_best_refit_test,
        pred_naive_test,
        m_best_refit,
        m_naive_test,
        best_overall.model_name,
        top_errors_df,
        FIGURES_DIR / "05_actual_vs_predicted_test.png",
    )
    plot_residual_analysis(
        splits.test_df,
        pred_best_refit_test,
        pred_naive_test,
        best_overall.model_name,
        FIGURES_DIR / "06_residual_analysis.png",
    )
    plot_coefficients_and_top_errors(
        coef_info,
        top_errors_df,
        best_overall.model_name,
        FIGURES_DIR / "07_coefficients_and_top_errors.png",
    )

    return eval_payload


def main() -> None:
    setup_windows_utf8_console()
    payload = run_pipeline()
    nv = payload["test_metrics"]["baseline_naive"]
    sn = payload["test_metrics"]["seasonal_naive_weekly"]
    lo = payload["test_metrics"]["best_lag_only_refit"]
    lr = payload["test_metrics"]["best_overall_refit_official"]
    imp = payload["test_improvement_vs_naive"]
    sel = payload["validation_selection"]

    print("=" * 76)
    print(f"ĐỀ TÀI {PROJECT_META['code']}: {PROJECT_META['title'].upper()}")
    print(f"SVTH: {PROJECT_META['student']} | GVHD: {PROJECT_META['advisor']}")
    print("=" * 76)
    print(f"Anti-Leakage Audit  : {payload['leakage_audit']['status']}")
    print(f"Chọn trên Validation: {sel['best_overall']} (Val RMSE={sel['best_overall_val_rmse']:,.2f}, Val MAE={sel['best_overall_val_mae']:,.2f})")
    print("-" * 76)
    print(f"Baseline Naive (Test)       : MAE={nv['mae']:7.2f} | RMSE={nv['rmse']:8.2f} | R2={nv['r2']:+.4f}")
    print(f"Seasonal Naive (Test)       : MAE={sn['mae']:7.2f} | RMSE={sn['rmse']:8.2f} | R2={sn['r2']:+.4f}")
    print(f"{sel['best_lag_only']:27s}: MAE={lo['mae']:7.2f} | RMSE={lo['rmse']:8.2f} | R2={lo['r2']:+.4f}")
    print(f"{sel['best_overall']:27s}: MAE={lr['mae']:7.2f} | RMSE={lr['rmse']:8.2f} | R2={lr['r2']:+.4f}")
    print(f"Cải thiện so với Naive      : Giảm {imp['mae_reduction_pct']:+.2f}% MAE | Giảm {imp['rmse_reduction_pct']:+.2f}% RMSE")
    print("-" * 76)
    print(f"Phương trình chính thức:\n  {payload['linear_coefficients']['equation']}")
    print("-" * 76)
    print("Đã xuất đủ 7 biểu đồ (outputs/figures/01..07) và toàn bộ bảng/JSON (outputs/metrics/).")
    print(SCOPE_NOTICE)


if __name__ == "__main__":
    main()
