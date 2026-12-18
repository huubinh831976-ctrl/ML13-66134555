# -*- coding: utf-8 -*-
"""Tự cài đặt metric, huấn luyện, chọn số lag trên Validation, trích xuất hệ số và phân tích lỗi cho ML13."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline

from src.config import LAG_CANDIDATES, WEATHERSIT_MAP, describe_feature_name
from src.data_loader import get_feature_columns
from src.preprocessing import build_linear_pipeline


@dataclass
class CandidateModelResult:
    """Lưu kết quả đánh giá một cấu hình ứng viên trên tập Validation."""

    model_name: str
    family: str
    lag_L: int
    rolling_windows: Tuple[int, ...]
    feature_cols: Tuple[str, ...]
    n_features: int
    val_mae: float
    val_rmse: float
    val_r2: float
    mae_improve_pct: float
    rmse_improve_pct: float


def calc_mae(y_true: np.ndarray | pd.Series, y_pred: np.ndarray | pd.Series) -> float:
    """Tính MAE tự cài đặt bằng NumPy: mean(|y - y_hat|)."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    return float(np.mean(np.abs(yt - yp)))


def calc_rmse(y_true: np.ndarray | pd.Series, y_pred: np.ndarray | pd.Series) -> float:
    """Tính RMSE tự cài đặt bằng NumPy: sqrt(mean((y - y_hat)^2))."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    return float(np.sqrt(np.mean((yt - yp) ** 2)))


def calc_r2(y_true: np.ndarray | pd.Series, y_pred: np.ndarray | pd.Series) -> float:
    """Tính R^2 tự cài đặt bằng NumPy (chỉ số tham khảo phụ)."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    ss_res = float(np.sum((yt - yp) ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    return 0.0 if ss_tot == 0.0 else float(1.0 - ss_res / ss_tot)


def verify_metrics_against_sklearn() -> Dict[str, float]:
    """Kiểm chứng bằng assert rằng calc_mae, calc_rmse, calc_r2 khớp scikit-learn (< 1e-9)."""
    rng = np.random.default_rng(2026)
    cases = [
        (np.array([100.0, 200.0, 350.0, 420.0]), np.array([110.0, 190.0, 340.0, 400.0])),
        (rng.uniform(500.0, 8500.0, size=200), rng.uniform(500.0, 8500.0, size=200)),
    ]
    max_mae = max_rmse = max_r2 = 0.0
    for yt, yp in cases:
        d_mae = abs(calc_mae(yt, yp) - float(mean_absolute_error(yt, yp)))
        d_rmse = abs(calc_rmse(yt, yp) - float(np.sqrt(mean_squared_error(yt, yp))))
        d_r2 = abs(calc_r2(yt, yp) - float(r2_score(yt, yp)))
        assert d_mae < 1e-9 and d_rmse < 1e-9 and d_r2 < 1e-9
        max_mae = max(max_mae, d_mae)
        max_rmse = max(max_rmse, d_rmse)
        max_r2 = max(max_r2, d_r2)
    return {"max_diff_mae": max_mae, "max_diff_rmse": max_rmse, "max_diff_r2": max_r2}


def predict_naive(cnt_lag_0: np.ndarray | pd.Series) -> np.ndarray:
    """Baseline Naive một bước: y_hat(t+1) = cnt(t)."""
    return np.asarray(cnt_lag_0, dtype=np.float64).copy()


def predict_seasonal_naive_weekly(cnt_lag_6: np.ndarray | pd.Series) -> np.ndarray:
    """Baseline Seasonal Naive chu kỳ tuần: y_hat(t+1) = cnt(t-6) (cùng thứ tuần trước)."""
    return np.asarray(cnt_lag_6, dtype=np.float64).copy()


def compute_regression_metrics(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
) -> Dict[str, float]:
    """Tính MAE, RMSE, R² và thống kê phần dư e = y_true - y_pred."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    residuals = yt - yp
    return {
        "mae": calc_mae(yt, yp),
        "rmse": calc_rmse(yt, yp),
        "r2": calc_r2(yt, yp),
        "residual_mean": float(np.mean(residuals)),
        "residual_std": float(np.std(residuals, ddof=1)),
        "residual_min": float(np.min(residuals)),
        "residual_max": float(np.max(residuals)),
        "residual_abs_p95": float(np.percentile(np.abs(residuals), 95)),
    }


def train_linear_model(X_train: pd.DataFrame, y_train: pd.Series) -> Pipeline:
    """Huấn luyện Pipeline StandardScaler + LinearRegression CHỈ trên tập huấn luyện đầu vào."""
    pipeline = build_linear_pipeline()
    pipeline.fit(X_train, y_train)
    return pipeline


def extract_linear_coefficients(
    pipeline: Pipeline,
    feature_names: Sequence[str],
    X_verify: pd.DataFrame | None = None,
) -> Dict[str, Any]:
    """Trích xuất hệ số chuẩn hóa và quy đổi chính xác về đơn vị gốc (lượt thuê/ngày)."""
    scaler = pipeline.named_steps["scaler"]
    reg = pipeline.named_steps["regressor"]

    w_std = np.asarray(reg.coef_, dtype=np.float64)
    b_std = float(reg.intercept_)
    means = np.asarray(scaler.mean_, dtype=np.float64)
    scales = np.asarray(scaler.scale_, dtype=np.float64)

    w_orig = w_std / scales
    b_orig = float(b_std - np.sum(w_std * means / scales))

    max_diff = 0.0
    if X_verify is not None:
        manual_pred = X_verify[list(feature_names)].to_numpy(dtype=np.float64) @ w_orig + b_orig
        pipe_pred = pipeline.predict(X_verify[list(feature_names)])
        max_diff = float(np.max(np.abs(manual_pred - pipe_pred)))
        if max_diff > 1e-8:
            raise RuntimeError(f"Sai lệch giữa công thức quy đổi gốc và pipeline: {max_diff}")

    rows: List[Dict[str, Any]] = []
    for idx, col in enumerate(feature_names):
        short_lbl, desc_vn = describe_feature_name(col)
        rows.append(
            {
                "feature": col,
                "short_label": short_lbl,
                "vietnamese_name": desc_vn,
                "coef_original": float(w_orig[idx]),
                "coef_standardized": float(w_std[idx]),
                "abs_coef_standardized": float(abs(w_std[idx])),
                "train_mean": float(means[idx]),
                "train_std": float(scales[idx]),
            }
        )

    terms = [f"{b_orig:.4f}"]
    for r in rows:
        w = r["coef_original"]
        sign = "+" if w >= 0 else "-"
        terms.append(f"{sign} {abs(w):.4f}*{r['short_label']}")
    equation = "y_hat(t+1) = " + " ".join(terms)

    return {
        "intercept_original": b_orig,
        "intercept_standardized": b_std,
        "verification_max_abs_diff": max_diff,
        "equation": equation,
        "features": rows,
    }


def tune_lag_on_validation(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    lag_candidates: Sequence[int] = LAG_CANDIDATES,
) -> Tuple[
    pd.DataFrame,
    CandidateModelResult,
    CandidateModelResult,
    CandidateModelResult,
    Dict[str, float],
]:
    """
    Khảo sát số lag L và đặc trưng trung bình trượt có dịch CHỈ trên tập Validation.
    Chọn mô hình có Validation RMSE thấp nhất (khi hòa < 1e-6, ưu tiên ít đặc trưng hơn).
    """
    y_train = train_df["y_target"]
    y_val = val_df["y_target"]

    # Đánh giá Baseline Naive & Seasonal Naive trên Validation
    naive_m = compute_regression_metrics(y_val, predict_naive(val_df["cnt_lag_0"]))
    snaive_m = compute_regression_metrics(y_val, predict_seasonal_naive_weekly(val_df["cnt_lag_6"]))
    naive_mae, naive_rmse = naive_m["mae"], naive_m["rmse"]

    def _imp(base: float, val: float) -> float:
        return (base - val) / base * 100.0 if base > 0 else 0.0

    table_rows: List[Dict[str, Any]] = [
        {
            "model_name": "Baseline Naive (cnt(t))",
            "family": "Baseline Naive",
            "lag_L": 1,
            "rolling_windows": "Không",
            "n_features": 1,
            "train_mae": float("nan"),
            "train_rmse": float("nan"),
            "val_mae": naive_mae,
            "val_rmse": naive_rmse,
            "val_r2": naive_m["r2"],
            "val_mae_improve_pct": 0.0,
            "val_rmse_improve_pct": 0.0,
        },
        {
            "model_name": "Seasonal Naive tuần (cnt(t-6))",
            "family": "Seasonal Naive",
            "lag_L": 7,
            "rolling_windows": "Không",
            "n_features": 1,
            "train_mae": float("nan"),
            "train_rmse": float("nan"),
            "val_mae": snaive_m["mae"],
            "val_rmse": snaive_m["rmse"],
            "val_r2": snaive_m["r2"],
            "val_mae_improve_pct": _imp(naive_mae, snaive_m["mae"]),
            "val_rmse_improve_pct": _imp(naive_rmse, snaive_m["rmse"]),
        },
    ]

    families: List[Tuple[str, Tuple[int, ...]]] = [
        ("LR (chỉ lag)", ()),
        ("LR (lag + rolling_7)", (7,)),
        ("LR (lag + rolling_7 + rolling_14)", (7, 14)),
    ]

    candidates: List[CandidateModelResult] = []
    for fam_name, roll_wins in families:
        for L in lag_candidates:
            feat_cols = get_feature_columns(L, roll_wins)
            pipe = train_linear_model(train_df[feat_cols], y_train)
            tr_m = compute_regression_metrics(y_train, pipe.predict(train_df[feat_cols]))
            va_m = compute_regression_metrics(y_val, pipe.predict(val_df[feat_cols]))

            roll_str = ",".join(map(str, roll_wins)) if roll_wins else "Không"
            suffix = "" if not roll_wins else f" + roll({roll_str})"
            m_name = f"LR(L={L}{suffix})"
            mae_imp = _imp(naive_mae, va_m["mae"])
            rmse_imp = _imp(naive_rmse, va_m["rmse"])

            cand = CandidateModelResult(
                model_name=m_name,
                family=fam_name,
                lag_L=int(L),
                rolling_windows=tuple(roll_wins),
                feature_cols=tuple(feat_cols),
                n_features=len(feat_cols),
                val_mae=va_m["mae"],
                val_rmse=va_m["rmse"],
                val_r2=va_m["r2"],
                mae_improve_pct=mae_imp,
                rmse_improve_pct=rmse_imp,
            )
            candidates.append(cand)
            table_rows.append(
                {
                    "model_name": m_name,
                    "family": fam_name,
                    "lag_L": int(L),
                    "rolling_windows": roll_str,
                    "n_features": len(feat_cols),
                    "train_mae": tr_m["mae"],
                    "train_rmse": tr_m["rmse"],
                    "val_mae": va_m["mae"],
                    "val_rmse": va_m["rmse"],
                    "val_r2": va_m["r2"],
                    "val_mae_improve_pct": mae_imp,
                    "val_rmse_improve_pct": rmse_imp,
                }
            )

    best_overall = min(candidates, key=lambda c: (round(c.val_rmse, 6), c.n_features, c.lag_L))
    best_lag_only = min(
        [c for c in candidates if c.family == "LR (chỉ lag)"],
        key=lambda c: (round(c.val_rmse, 6), c.n_features, c.lag_L),
    )
    best_mae_cfg = min(candidates, key=lambda c: (round(c.val_mae, 6), c.n_features, c.lag_L))

    tuning_df = pd.DataFrame(table_rows)
    val_baselines = {
        "naive_mae": naive_mae,
        "naive_rmse": naive_rmse,
        "naive_r2": naive_m["r2"],
        "snaive_mae": snaive_m["mae"],
        "snaive_rmse": snaive_m["rmse"],
        "snaive_r2": snaive_m["r2"],
    }
    return tuning_df, best_overall, best_lag_only, best_mae_cfg, val_baselines


def build_worked_example(
    test_df: pd.DataFrame,
    best_pipeline: Pipeline,
    feature_names: Sequence[str],
    coef_info: Dict[str, Any],
) -> Dict[str, Any]:
    """Chọn 1 ngày điển hình trên tập Test để minh họa phép tính tay y_hat(t+1) và phần dư."""
    y_test = test_df["y_target"].to_numpy(dtype=np.float64)
    y_pred_lr = best_pipeline.predict(test_df[list(feature_names)])
    y_pred_naive = predict_naive(test_df["cnt_lag_0"])

    target_median = float(np.median(y_test))
    abs_err = np.abs(y_test - y_pred_lr)
    score = np.abs(y_test - target_median) + 0.5 * np.abs(abs_err - np.median(abs_err))
    idx = int(np.argmin(score))

    row = test_df.iloc[idx]
    y_actual = float(row["y_target"])
    b_orig = float(coef_info["intercept_original"])

    terms: List[Dict[str, Any]] = []
    running_sum = b_orig
    for feat_info in coef_info["features"]:
        col = feat_info["feature"]
        x_val = float(row[col])
        w_val = float(feat_info["coef_original"])
        contrib = w_val * x_val
        running_sum += contrib
        terms.append(
            {
                "feature": col,
                "short_label": feat_info["short_label"],
                "vietnamese_name": feat_info["vietnamese_name"],
                "x_value": round(x_val, 2),
                "coef_original": round(w_val, 6),
                "contribution": round(contrib, 2),
            }
        )

    res_lr = y_actual - running_sum
    pred_naive_val = float(y_pred_naive[idx])
    res_naive = y_actual - pred_naive_val

    return {
        "test_row_index": idx,
        "date_t": pd.Timestamp(row["date_t"]).strftime("%Y-%m-%d"),
        "date_target": pd.Timestamp(row["date_target"]).strftime("%Y-%m-%d"),
        "intercept_original": round(b_orig, 4),
        "terms": terms,
        "y_actual": round(y_actual, 2),
        "y_pred_linear": round(running_sum, 2),
        "residual_linear": round(res_lr, 2),
        "abs_error_linear": round(abs(res_lr), 2),
        "y_pred_naive": round(pred_naive_val, 2),
        "residual_naive": round(res_naive, 2),
        "abs_error_naive": round(abs(res_naive), 2),
    }


def _explain_large_error(row: pd.Series) -> str:
    """Sinh nhận xét hậu kiểm dựa trên ngữ cảnh thời tiết/lịch thực đo ngày t+1."""
    reasons: List[str] = []
    err = float(row["sai_so"])
    delta = float(row["bien_dong_vs_ngay_t"])
    ws = int(row["weathersit_t1"]) if pd.notna(row["weathersit_t1"]) else 1
    hum = float(row["hum_t1_pct"]) if pd.notna(row["hum_t1_pct"]) else 0.0
    wind = float(row["windspeed_t1_kmh"]) if pd.notna(row["windspeed_t1_kmh"]) else 0.0
    temp_c = float(row["temp_t1_c"]) if pd.notna(row["temp_t1_c"]) else 20.0
    hol = int(row["holiday_t1"]) if pd.notna(row["holiday_t1"]) else 0
    work = int(row["workingday_t1"]) if pd.notna(row["workingday_t1"]) else 1

    if err < 0:
        if delta <= 0:
            reasons.append(f"Sụt giảm đột ngột ({delta:+,.0f} so với ngày t)")
        else:
            reasons.append(f"Thấp hơn dự báo (hồi phục chậm sau cú sốc, {delta:+,.0f} so với ngày t)")
    else:
        reasons.append(f"Tăng bật mạnh ({delta:+,.0f} so với ngày t)")

    if ws >= 3:
        reasons.append("thời tiết rất xấu (mưa/tuyết/bão)")
    elif ws == 2 and hum >= 75.0:
        reasons.append(f"trời âm u ẩm cao ({hum:.0f}%)")
    if wind >= 22.0:
        reasons.append(f"gió mạnh ({wind:.1f} km/h)")
    if temp_c <= 10.0 and err < 0:
        reasons.append(f"trời lạnh ({temp_c:.1f}°C)")
    if hol == 1:
        reasons.append("trùng ngày lễ")
    elif work == 0:
        reasons.append("cuối tuần")
    return "; ".join(reasons)


def analyze_top_large_errors(
    test_df: pd.DataFrame,
    y_pred_lr: np.ndarray,
    y_pred_naive: np.ndarray,
    context_df: pd.DataFrame,
    top_k: int = 10,
) -> pd.DataFrame:
    """Ghép hậu kiểm ngữ cảnh ngày t+1 cho Top 10 ngày sai số lớn nhất trên Test."""
    df_eval = pd.DataFrame(
        {
            "date_t": test_df["date_t"],
            "date_target": test_df["date_target"],
            "cnt_t": test_df["cnt_lag_0"].to_numpy(dtype=np.float64),
            "cnt_thuc_te": test_df["y_target"].to_numpy(dtype=np.float64),
            "du_bao_lr": np.asarray(y_pred_lr, dtype=np.float64),
            "du_bao_naive": np.asarray(y_pred_naive, dtype=np.float64),
        }
    )
    df_eval["sai_so"] = df_eval["cnt_thuc_te"] - df_eval["du_bao_lr"]
    df_eval["abs_error"] = df_eval["sai_so"].abs()
    df_eval["bien_dong_vs_ngay_t"] = df_eval["cnt_thuc_te"] - df_eval["cnt_t"]

    ctx = context_df.rename(
        columns={
            "dteday": "date_target",
            "weathersit": "weathersit_t1",
            "temp": "temp_norm",
            "hum": "hum_norm",
            "windspeed": "wind_norm",
            "holiday": "holiday_t1",
            "workingday": "workingday_t1",
            "weekday_vn": "thu_t1",
        }
    )
    keep = [c for c in ("date_target", "thu_t1", "weathersit_t1", "temp_norm", "hum_norm", "wind_norm", "holiday_t1", "workingday_t1") if c in ctx.columns]
    merged = df_eval.merge(ctx[keep], on="date_target", how="left")
    merged["temp_t1_c"] = (merged["temp_norm"] * 41.0).round(2)
    merged["hum_t1_pct"] = (merged["hum_norm"] * 100.0).round(2)
    merged["windspeed_t1_kmh"] = (merged["wind_norm"] * 67.0).round(2)
    merged["thoi_tiet_t1"] = merged["weathersit_t1"].map(WEATHERSIT_MAP).fillna("Không rõ")

    top_df = merged.sort_values("abs_error", ascending=False).head(top_k).copy().reset_index(drop=True)
    top_df.insert(0, "hang", range(1, len(top_df) + 1))
    top_df["nhan_xet_ngan"] = top_df.apply(_explain_large_error, axis=1)
    top_df["date_target"] = pd.to_datetime(top_df["date_target"]).dt.strftime("%Y-%m-%d")

    cols = [
        "hang", "date_target", "thu_t1", "cnt_t", "cnt_thuc_te", "du_bao_lr",
        "sai_so", "abs_error", "bien_dong_vs_ngay_t", "weathersit_t1", "thoi_tiet_t1",
        "temp_t1_c", "hum_t1_pct", "windspeed_t1_kmh", "holiday_t1", "workingday_t1",
        "nhan_xet_ngan",
    ]
    out = top_df[cols].copy()
    for c in ("du_bao_lr", "sai_so", "abs_error"):
        out[c] = out[c].round(2)
    return out
