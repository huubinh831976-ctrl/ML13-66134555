# -*- coding: utf-8 -*-
"""Tải dữ liệu Bike Sharing (UCI day.csv), kiểm tra toàn vẹn, EDA và chia tập theo thời gian không rò rỉ."""

from __future__ import annotations

import io
import math
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

from src.config import (
    CLEAN_CSV_PATH,
    EMBARGO_DAYS,
    FORBIDDEN_FEATURE_COLS,
    LAG_CANDIDATES,
    LEAKAGE_DROP_COLS,
    RAW_DATA_PATH,
    ROLLING_WINDOWS_ALL,
    SEASON_VN_MAP,
    TEST_RATIO,
    TRAIN_RATIO,
    UCI_DATASET_PAGE,
    UCI_DOWNLOAD_URLS,
    VAL_RATIO,
    WEEKDAY_VN_MAP,
)


@dataclass
class TimeSeriesSplits:
    """Chứa dữ liệu học có giám sát đã chia Train / Validation / Test theo thời gian."""

    sup_df: pd.DataFrame
    train_df: pd.DataFrame
    val_df: pd.DataFrame
    test_df: pd.DataFrame
    warmup: int
    embargo_days: int
    split_info: Dict[str, Any]
    leakage_audit: Dict[str, Any]


def ensure_dataset(raw_path: Path = RAW_DATA_PATH) -> Path:
    """Đảm bảo tệp day.csv thật từ UCI tồn tại; tự tải nếu thiếu (tuyệt đối không tạo dữ liệu giả)."""
    if raw_path.is_file():
        return raw_path

    raw_path.parent.mkdir(parents=True, exist_ok=True)
    last_error: Exception | None = None
    for url in UCI_DOWNLOAD_URLS:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "ML13-Academic-Loader"})
            with urllib.request.urlopen(req, timeout=25) as resp:
                zip_bytes = resp.read()
            with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
                members = [
                    m for m in zf.namelist()
                    if m.lower().endswith("day.csv") and not m.startswith("__MACOSX")
                ]
                if not members:
                    raise RuntimeError("Tệp zip từ UCI không chứa day.csv.")
                with zf.open(members[0]) as src, open(raw_path, "wb") as dst:
                    dst.write(src.read())
            return raw_path
        except (urllib.error.URLError, TimeoutError, zipfile.BadZipFile, OSError, RuntimeError) as exc:
            last_error = exc

    raise FileNotFoundError(
        f"Không tìm thấy '{raw_path}' và không thể tải từ UCI ({last_error}). "
        f"Vui lòng tải thủ công day.csv tại {UCI_DATASET_PAGE} và đặt vào '{raw_path}'."
    )


def load_bike_data(
    raw_path: Path = RAW_DATA_PATH,
    clean_csv_path: Path = CLEAN_CSV_PATH,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """
    Đọc day.csv, kiểm tra toàn vẹn (731 ngày liên tục, 0 NaN, 0 trùng ngày)
    và LOẠI BỎ NGAY cột 'casual' và 'registered'.

    Trả về:
        - series_df  : DataFrame CHỈ gồm ['dteday', 'cnt'] cho mọi bước tạo đặc trưng & mô hình.
        - context_df : DataFrame ngữ cảnh CHỈ phục vụ EDA (Ch.1) và giải thích lỗi hậu kiểm (Ch.4).
        - audit_meta : Thông tin kiểm tra toàn vẹn dữ liệu.
    """
    ensure_dataset(raw_path)
    raw_df = pd.read_csv(raw_path)

    for col in ("dteday", "cnt"):
        if col not in raw_df.columns:
            raise ValueError(f"Thiếu cột bắt buộc '{col}' trong {raw_path}")

    # Xóa ngay 2 cột cấu thành trực tiếp biến mục tiêu cnt để chống rò rỉ tuyệt đối
    dropped_cols = [c for c in LEAKAGE_DROP_COLS if c in raw_df.columns]
    if dropped_cols:
        raw_df = raw_df.drop(columns=dropped_cols)

    raw_df["dteday"] = pd.to_datetime(raw_df["dteday"], format="%Y-%m-%d", errors="raise")
    raw_df = raw_df.sort_values("dteday", ascending=True).reset_index(drop=True)

    n_rows = int(len(raw_df))
    if n_rows != 731:
        raise ValueError(f"Số ngày không khớp UCI day.csv (kỳ vọng 731, nhận {n_rows}).")

    total_missing = int(raw_df.isna().sum().sum())
    cnt_missing = int(raw_df["cnt"].isna().sum())
    duplicate_dates = int(raw_df["dteday"].duplicated().sum())

    expected_range = pd.date_range(start=raw_df["dteday"].min(), end=raw_df["dteday"].max(), freq="D")
    missing_dates = sorted(set(expected_range) - set(raw_df["dteday"]))
    is_continuous = len(missing_dates) == 0 and duplicate_dates == 0

    if cnt_missing > 0 or duplicate_dates > 0 or not is_continuous:
        raise ValueError("Dữ liệu day.csv bị thiếu ngày, trùng ngày hoặc chứa NaN.")

    series_df = raw_df[["dteday", "cnt"]].copy()
    series_df["cnt"] = series_df["cnt"].astype(float)

    # Lưu bản CSV sạch (chỉ dteday & cnt) phục vụ minh bạch tái lập
    clean_csv_path.parent.mkdir(parents=True, exist_ok=True)
    clean_export = series_df.copy()
    clean_export["dteday"] = clean_export["dteday"].dt.strftime("%Y-%m-%d")
    clean_export["cnt"] = clean_export["cnt"].astype(int)
    clean_export.to_csv(clean_csv_path, index=False, encoding="utf-8")

    context_cols = [
        c for c in (
            "dteday", "cnt", "season", "yr", "mnth", "holiday",
            "weekday", "workingday", "weathersit", "temp", "atemp", "hum", "windspeed",
        )
        if c in raw_df.columns
    ]
    context_df = raw_df[context_cols].copy()
    context_df["year"] = context_df["dteday"].dt.year
    context_df["weekday_vn"] = context_df["dteday"].dt.weekday.map(WEEKDAY_VN_MAP)

    audit_meta: Dict[str, Any] = {
        "n_rows": n_rows,
        "date_min": series_df["dteday"].min().strftime("%Y-%m-%d"),
        "date_max": series_df["dteday"].max().strftime("%Y-%m-%d"),
        "missing_values_total": total_missing,
        "cnt_missing": cnt_missing,
        "duplicate_dates": duplicate_dates,
        "missing_dates_count": len(missing_dates),
        "is_continuous": is_continuous,
        "dropped_leakage_columns": dropped_cols,
    }
    return series_df, context_df, audit_meta


def compute_eda_summary(
    series_df: pd.DataFrame,
    context_df: pd.DataFrame,
    audit_meta: Dict[str, Any],
) -> Dict[str, Any]:
    """Tính thống kê mô tả chuỗi cnt cho toàn kỳ 2011–2012, theo năm và theo 4 mùa."""
    def _desc(s: pd.Series) -> Dict[str, float]:
        return {
            "count": int(s.count()),
            "mean": float(s.mean()),
            "std": float(s.std(ddof=1)),
            "min": float(s.min()),
            "q25": float(s.quantile(0.25)),
            "median": float(s.median()),
            "q75": float(s.quantile(0.75)),
            "max": float(s.max()),
            "iqr": float(s.quantile(0.75) - s.quantile(0.25)),
            "skew": float(s.skew()),
        }

    s_all = series_df["cnt"]
    s_2011 = series_df.loc[series_df["dteday"].dt.year == 2011, "cnt"]
    s_2012 = series_df.loc[series_df["dteday"].dt.year == 2012, "cnt"]

    d_all = _desc(s_all)
    d_2011 = _desc(s_2011)
    d_2012 = _desc(s_2012)
    growth_mean_pct = (d_2012["mean"] - d_2011["mean"]) / d_2011["mean"] * 100.0
    growth_median_pct = (d_2012["median"] - d_2011["median"]) / d_2011["median"] * 100.0

    season_stats: Dict[str, Dict[str, float]] = {}
    if "season" in context_df.columns:
        for s_id in (1, 2, 3, 4):
            sub = context_df.loc[context_df["season"] == s_id, "cnt"]
            if not sub.empty:
                season_stats[SEASON_VN_MAP[s_id]] = _desc(sub)

    # Tự tương quan lag 1..14 (ACF) phục vụ phân tích chọn lag ở Chương 1 & 3
    autocorr = {f"lag_{k}": round(float(s_all.autocorr(lag=k)), 4) for k in range(1, 15)}

    return {
        **audit_meta,
        "descriptive_stats": {
            "all_2011_2012": d_all,
            "year_2011": d_2011,
            "year_2012": d_2012,
        },
        "growth_2012_vs_2011": {
            "mean_pct": round(growth_mean_pct, 2),
            "median_pct": round(growth_median_pct, 2),
        },
        "season_stats": season_stats,
        "autocorrelation_lag1_to_14": autocorr,
    }


def get_feature_columns(lag_L: int, rolling_windows: Sequence[int] = ()) -> List[str]:
    """Trả về danh sách tên cột đặc trưng cho cấu hình (lag_L, rolling_windows)."""
    cols = [f"cnt_lag_{k}" for k in range(int(lag_L))]
    for w in sorted(set(int(x) for x in rolling_windows)):
        cols.append(f"rolling_mean_{w}_t")
    return cols


def build_supervised_and_split(
    series_df: pd.DataFrame,
    lag_candidates: Sequence[int] = LAG_CANDIDATES,
    rolling_windows: Sequence[int] = ROLLING_WINDOWS_ALL,
    train_ratio: float = TRAIN_RATIO,
    val_ratio: float = VAL_RATIO,
    test_ratio: float = TEST_RATIO,
    embargo_days: int = EMBARGO_DAYS,
) -> TimeSeriesSplits:
    """
    Tạo bảng X(t) -> y(t+1) với mốc warmup công bằng, chia Train/Val/Test theo thứ tự
    thời gian (không shuffle) và chạy bộ kiểm chứng tự động chống rò rỉ dữ liệu.
    """
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError("Tổng tỷ lệ train + val + test phải bằng 1.0")

    df = series_df[["dteday", "cnt"]].copy().sort_values("dteday").reset_index(drop=True)
    max_lag = max(max(int(x) for x in lag_candidates), 7)
    max_win = max(int(w) for w in rolling_windows) if rolling_windows else 1
    warmup = max(max_lag, max_win)

    data: Dict[str, Any] = {
        "date_t": df["dteday"],
        "date_target": df["dteday"].shift(-1),
    }
    for k in range(max_lag):
        data[f"cnt_lag_{k}"] = df["cnt"].shift(k)
    for w in sorted(set(int(x) for x in rolling_windows)):
        data[f"rolling_mean_{w}_t"] = df["cnt"].rolling(window=w, min_periods=w).mean()
    data["y_target"] = df["cnt"].shift(-1)

    sup_df = pd.DataFrame(data).iloc[warmup - 1 : len(df) - 1].reset_index(drop=True)
    if sup_df.isna().any().any():
        raise RuntimeError("Bảng học có giám sát còn chứa NaN sau khi cắt warmup.")

    # Chia theo thứ tự thời gian kèm khoảng đệm ranh giới (embargo_days = 1)
    n_total = len(sup_df)
    gap = max(0, int(embargo_days))
    n_usable = n_total - 2 * gap
    n_train = int(round(n_usable * train_ratio))
    n_val = int(round(n_usable * val_ratio))

    train_end = n_train
    val_start = train_end + gap
    val_end = val_start + n_val
    test_start = val_end + gap

    train_df = sup_df.iloc[:train_end].copy().reset_index(drop=True)
    val_df = sup_df.iloc[val_start:val_end].copy().reset_index(drop=True)
    test_df = sup_df.iloc[test_start:].copy().reset_index(drop=True)

    # Bộ kiểm chứng chống rò rỉ dữ liệu (assert tự động)
    all_feat_cols = get_feature_columns(max_lag, rolling_windows)
    leakage_audit = verify_no_data_leakage(
        series_df=df,
        sup_df=sup_df,
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        all_feature_cols=all_feat_cols,
        rolling_windows=rolling_windows,
    )

    def _range_info(part: pd.DataFrame) -> Dict[str, Any]:
        return {
            "count": int(len(part)),
            "ratio": round(len(part) / n_usable, 4),
            "date_t_min": part["date_t"].min().strftime("%Y-%m-%d"),
            "date_t_max": part["date_t"].max().strftime("%Y-%m-%d"),
            "date_target_min": part["date_target"].min().strftime("%Y-%m-%d"),
            "date_target_max": part["date_target"].max().strftime("%Y-%m-%d"),
        }

    split_info: Dict[str, Any] = {
        "strategy": "Chia tuần tự theo thời gian (Chronological Split) + Temporal Embargo 1 ngày",
        "warmup_days": int(warmup),
        "embargo_days": gap,
        "supervised_total": int(n_total),
        "target_ratios": {"train": train_ratio, "validation": val_ratio, "test": test_ratio},
        "train": _range_info(train_df),
        "validation": _range_info(val_df),
        "test": _range_info(test_df),
        "date_target_overlaps": {
            "train_val": len(set(train_df["date_target"]) & set(val_df["date_target"])),
            "train_test": len(set(train_df["date_target"]) & set(test_df["date_target"])),
            "val_test": len(set(val_df["date_target"]) & set(test_df["date_target"])),
        },
    }

    return TimeSeriesSplits(
        sup_df=sup_df,
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        warmup=warmup,
        embargo_days=gap,
        split_info=split_info,
        leakage_audit=leakage_audit,
    )


def verify_no_data_leakage(
    series_df: pd.DataFrame,
    sup_df: pd.DataFrame,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    all_feature_cols: Sequence[str],
    rolling_windows: Sequence[int],
) -> Dict[str, Any]:
    """Kiểm chứng tự động 4 tiêu chí chống rò rỉ dữ liệu chuỗi thời gian."""
    # 1. Không tồn tại bất kỳ cột cấm nào trong X
    leaked = [c for c in all_feature_cols if c in FORBIDDEN_FEATURE_COLS]
    assert not leaked, f"Phát hiện cột cấm trong X: {leaked}"
    for c in all_feature_cols:
        assert c.startswith("cnt_lag_") or c.startswith("rolling_mean_"), f"Cột X không hợp lệ: {c}"

    # 2. Mọi dòng đều thỏa mãn date_target == date_t + 1 ngày
    assert ((sup_df["date_target"] - sup_df["date_t"]) == pd.Timedelta(days=1)).all(), (
        "Vi phạm khoảng cách 1 ngày giữa date_t và date_target!"
    )

    # 3. Đối chiếu tính tay trên dòng biên và 25 dòng ngẫu nhiên
    cnt_map = dict(zip(series_df["dteday"], series_df["cnt"]))
    rng = np.random.default_rng(42)
    idxs = sorted(
        {0, len(sup_df) - 1} | set(rng.choice(len(sup_df), size=min(25, len(sup_df)), replace=False).tolist())
    )
    lag_cols = [c for c in all_feature_cols if c.startswith("cnt_lag_")]

    for idx in idxs:
        row = sup_df.iloc[idx]
        dt = pd.Timestamp(row["date_t"])
        dt_next = pd.Timestamp(row["date_target"])
        assert math.isclose(float(row["y_target"]), cnt_map[dt_next], abs_tol=1e-9)
        for col in lag_cols:
            k = int(col.split("_")[-1])
            assert math.isclose(float(row[col]), cnt_map[dt - timedelta(days=k)], abs_tol=1e-9)
        for w in rolling_windows:
            col = f"rolling_mean_{w}_t"
            if col in sup_df.columns:
                manual_mean = float(np.mean([cnt_map[dt - timedelta(days=k)] for k in range(w)]))
                assert math.isclose(float(row[col]), manual_mean, abs_tol=1e-9)

    # 4. Ranh giới thời gian nghiêm ngặt, không trùng ngày mục tiêu
    assert train_df["date_t"].is_monotonic_increasing
    assert val_df["date_t"].is_monotonic_increasing
    assert test_df["date_t"].is_monotonic_increasing
    assert train_df["date_target"].max() < val_df["date_t"].min()
    assert val_df["date_target"].max() < test_df["date_t"].min()
    assert set(train_df["date_target"]).isdisjoint(val_df["date_target"])
    assert set(train_df["date_target"]).isdisjoint(test_df["date_target"])
    assert set(val_df["date_target"]).isdisjoint(test_df["date_target"])

    return {
        "status": "PASS",
        "checked_sample_rows": len(idxs),
        "checked_lag_columns": len(lag_cols),
        "checked_rolling_windows": list(rolling_windows),
        "train_max_date_target": train_df["date_target"].max().strftime("%Y-%m-%d"),
        "val_min_date_t": val_df["date_t"].min().strftime("%Y-%m-%d"),
        "val_max_date_target": val_df["date_target"].max().strftime("%Y-%m-%d"),
        "test_min_date_t": test_df["date_t"].min().strftime("%Y-%m-%d"),
    }
