# -*- coding: utf-8 -*-
"""CLI demo dự báo số lượt thuê xe đạp ngày kế tiếp (t+1) từ lịch sử đến hết ngày t."""

from __future__ import annotations

import argparse
import json
from typing import Any, Dict, List, Sequence

import joblib
import pandas as pd

from src.config import (
    METRICS_DIR,
    MODELS_DIR,
    SCOPE_NOTICE,
    describe_feature_name,
    setup_windows_utf8_console,
)
from src.data_loader import load_bike_data
from src.preprocessing import extract_features_from_history


def load_artifacts() -> tuple[Any, Dict[str, Any]]:
    """Tải mô hình Linear Regression tốt nhất (.joblib) và metadata cấu hình."""
    model_path = MODELS_DIR / "linear_regression_best_pipeline.joblib"
    meta_path = MODELS_DIR / "model_metadata.json"

    if not (model_path.exists() and meta_path.exists()):
        raise FileNotFoundError(
            "Chưa có mô hình đã huấn luyện. Hãy chạy `python -m src.train_evaluate` trước."
        )

    pipeline = joblib.load(model_path)
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    return pipeline, meta


def predict_from_history(history_oldest_to_t: Sequence[float]) -> Dict[str, Any]:
    """Kiểm tra chuỗi lịch sử đầu vào và dự báo số lượt thuê ngày kế tiếp t+1."""
    pipeline, meta = load_artifacts()
    feat_names: List[str] = meta["feature_names"]
    req_hist = int(meta["required_history"])
    bounds = meta.get("domain_bounds")

    ok, errors, df_x, warnings = extract_features_from_history(
        history_oldest_to_t,
        feature_names=feat_names,
        required_history=req_hist,
        domain_bounds=bounds,
        strict_domain=False,
    )
    if not ok:
        raise ValueError("Đầu vào không hợp lệ:\n- " + "\n- ".join(errors))

    pred_lr = float(pipeline.predict(df_x)[0])
    pred_naive = float(history_oldest_to_t[-1])
    rmse_ref = float(meta["test_rmse"])

    return {
        "model_name": meta["best_model_name"],
        "features": df_x.iloc[0].to_dict(),
        "pred_linear_cnt": round(pred_lr, 2),
        "pred_naive_cnt": round(pred_naive, 2),
        "ci_rmse_low": round(max(0.0, pred_lr - rmse_ref), 1),
        "ci_rmse_high": round(pred_lr + rmse_ref, 1),
        "rmse_ref": round(rmse_ref, 2),
        "warnings": warnings,
    }


def predict_for_date(date_t_str: str) -> Dict[str, Any]:
    """Lấy lịch sử cnt CHỈ đến hết ngày date_t trong day.csv và dự báo ngày t+1."""
    _, meta = load_artifacts()
    series_df, _, _ = load_bike_data()
    req_hist = int(meta["required_history"])

    dt = pd.Timestamp(date_t_str.strip())
    matches = series_df.index[series_df["dteday"] == dt].tolist()
    if not matches:
        raise ValueError(
            f"Ngày {dt.strftime('%Y-%m-%d')} không tồn tại trong day.csv "
            f"({series_df['dteday'].min().strftime('%Y-%m-%d')} -> {series_df['dteday'].max().strftime('%Y-%m-%d')})."
        )

    idx = matches[0]
    if idx + 1 < req_hist:
        earliest = series_df.iloc[req_hist - 1]["dteday"].strftime("%Y-%m-%d")
        raise ValueError(f"Ngày {date_t_str} chưa đủ {req_hist} ngày lịch sử. Hãy chọn từ {earliest} trở đi.")

    hist_vals = series_df.iloc[idx - req_hist + 1 : idx + 1]["cnt"].tolist()
    res = predict_from_history(hist_vals)
    date_next = (dt + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    actual_next = float(series_df.iloc[idx + 1]["cnt"]) if idx + 1 < len(series_df) else None

    res["date_t"] = dt.strftime("%Y-%m-%d")
    res["date_target"] = date_next
    res["actual_cnt"] = round(actual_next, 1) if actual_next is not None else None
    res["error_linear"] = round(actual_next - res["pred_linear_cnt"], 2) if actual_next is not None else None
    res["error_naive"] = round(actual_next - res["pred_naive_cnt"], 2) if actual_next is not None else None
    return res


def _print_result(title: str, res: Dict[str, Any]) -> None:
    print(f"\n{title}")
    if "date_t" in res:
        print(f"  Ngày hiện tại t -> dự báo t+1 : {res['date_t']} -> {res['date_target']}")
    for fname, val in res["features"].items():
        short_lbl, desc_vn = describe_feature_name(fname)
        print(f"  - {short_lbl:10s} ({desc_vn:42s}): {val:9.2f}")
    print(f"  => Baseline Naive (cnt(t))    : {res['pred_naive_cnt']:9.2f} lượt")
    print(f"  => {res['model_name']:27s}: {res['pred_linear_cnt']:9.2f} lượt")
    print(f"  => Khoảng ±RMSE Test (±{res['rmse_ref']:,.1f}): [{res['ci_rmse_low']:,.1f} ; {res['ci_rmse_high']:,.1f}] lượt")
    if res.get("actual_cnt") is not None:
        print(f"  => Thực tế cnt(t+1)           : {res['actual_cnt']:9.1f} lượt (Sai số LR: {res['error_linear']:+,.2f} | Naive: {res['error_naive']:+,.2f})")
    else:
        print("  => Thực tế cnt(t+1)           : Ngoài tập dữ liệu (dự báo tương lai)")
    for w in res.get("warnings", []):
        print(f"  [Cảnh báo miền] {w}")


def run_demo() -> None:
    """Chạy minh họa 3 tình huống tiêu biểu (ngày thường, cú sốc bão Sandy, ngoài dữ liệu)."""
    demo_path = METRICS_DIR / "demo_predictions.json"
    print("=" * 76)
    print("DEMO DỰ BÁO SỐ LƯỢT THUÊ XE ĐẠP NGÀY KẾ TIẾP (ML13)")
    print("=" * 76)

    if demo_path.exists():
        with open(demo_path, "r", encoding="utf-8") as f:
            cases: List[Dict[str, Any]] = json.load(f)
        for idx, case in enumerate(cases, start=1):
            res = predict_for_date(case["date_t"])
            _print_result(f"[Mẫu #{idx}] {case['name']}", res)
    else:
        for idx, (label, d_str) in enumerate(
            [
                ("Ngày bình thường (Test)", "2012-10-15"),
                ("Ngày cú sốc siêu bão Sandy", "2012-10-28"),
                ("Ngày ngoài tập dữ liệu (2013-01-01)", "2012-12-31"),
            ],
            start=1,
        ):
            res = predict_for_date(d_str)
            _print_result(f"[Mẫu #{idx}] {label}", res)

    print("\n" + "-" * 76)
    print(SCOPE_NOTICE)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="CLI demo dự báo số lượt thuê xe đạp ngày kế tiếp (t+1) cho đề tài ML13."
    )
    parser.add_argument("--demo", action="store_true", help="Chạy 3 tình huống minh họa tiêu biểu.")
    parser.add_argument("--date", type=str, help="Dự báo ngày t+1 từ lịch sử đến hết ngày YYYY-MM-DD trong day.csv.")
    parser.add_argument("--next-day", action="store_true", help="Dự báo ngày ngoài tập dữ liệu (2013-01-01 từ 2012-12-31).")
    parser.add_argument(
        "--history",
        type=str,
        help="Tự nhập chuỗi lịch sử cnt gần nhất (cách nhau dấu phẩy, từ cũ nhất đến ngày t, tối thiểu 14 số).",
    )
    return parser.parse_args()


def main() -> None:
    setup_windows_utf8_console()
    args = parse_args()

    if args.next_day:
        res = predict_for_date("2012-12-31")
        _print_result("[Dự báo ngày kế tiếp ngoài tập dữ liệu]", res)
        print("\n" + SCOPE_NOTICE)
        return

    if args.date:
        res = predict_for_date(args.date)
        _print_result(f"[Dự báo theo ngày lịch sử t = {args.date}]", res)
        print("\n" + SCOPE_NOTICE)
        return

    if args.history:
        tokens = [t.strip() for t in args.history.split(",") if t.strip()]
        try:
            vals = [float(t) for t in tokens]
        except ValueError as exc:
            raise SystemExit(f"Chuỗi --history chứa giá trị không phải số: {exc}") from exc
        res = predict_from_history(vals)
        _print_result("[Dự báo từ chuỗi lịch sử nhập tay]", res)
        print("\n" + SCOPE_NOTICE)
        return

    run_demo()


if __name__ == "__main__":
    main()
