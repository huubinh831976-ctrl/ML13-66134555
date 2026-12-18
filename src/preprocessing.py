# -*- coding: utf-8 -*-
"""Pipeline tiền xử lý không rò rỉ dữ liệu, trích xuất đặc trưng từ chuỗi lịch sử và kiểm tra miền đầu vào."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_linear_pipeline() -> Pipeline:
    """Tạo Pipeline StandardScaler + LinearRegression (scaler CHỈ fit trên tập huấn luyện)."""
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("regressor", LinearRegression()),
        ]
    )


def compute_domain_bounds(cnt_series: pd.Series) -> Dict[str, float]:
    """Tính cận dưới/trên, trung bình và trung vị của chuỗi cnt trên tập huấn luyện."""
    return {
        "min": float(cnt_series.min()),
        "max": float(cnt_series.max()),
        "mean": float(cnt_series.mean()),
        "median": float(cnt_series.median()),
        "q25": float(cnt_series.quantile(0.25)),
        "q75": float(cnt_series.quantile(0.75)),
    }


def extract_features_from_history(
    history_oldest_to_t: Sequence[float],
    feature_names: Sequence[str],
    required_history: int,
    domain_bounds: Dict[str, float] | None = None,
    strict_domain: bool = False,
) -> Tuple[bool, List[str], pd.DataFrame, List[str]]:
    """
    Kiểm tra chuỗi lịch sử cnt đầu vào (hữu hạn, không âm, đủ độ dài)
    và trích xuất đúng 1 dòng DataFrame đặc trưng X(t) khớp schema mô hình.

    Trả về:
        - is_valid : True nếu không có lỗi nghiêm trọng.
        - errors   : Danh sách lỗi chặn dự báo.
        - df_x     : DataFrame 1 dòng chứa đúng feature_names.
        - warnings : Cảnh báo mềm nếu giá trị vượt cận [min, max] tập huấn luyện.
    """
    errors: List[str] = []
    warnings: List[str] = []
    cleaned: List[float] = []

    if len(history_oldest_to_t) < required_history:
        errors.append(
            f"Cần ít nhất {required_history} giá trị cnt liên tiếp đến hết ngày t "
            f"(hiện chỉ có {len(history_oldest_to_t)})."
        )
        return False, errors, pd.DataFrame(columns=list(feature_names)), warnings

    for idx, raw_val in enumerate(history_oldest_to_t, start=1):
        try:
            v = float(raw_val)
        except (TypeError, ValueError):
            errors.append(f"Giá trị thứ {idx} ({raw_val!r}) không phải số hợp lệ.")
            continue
        if not math.isfinite(v):
            errors.append(f"Giá trị thứ {idx} phải là số hữu hạn (không NaN/Inf).")
            continue
        if v < 0.0:
            errors.append(f"Giá trị thứ {idx} ({v}) không được nhỏ hơn 0.")
            continue

        if domain_bounds is not None:
            min_v = domain_bounds["min"]
            max_v = domain_bounds["max"]
            if v < min_v or v > max_v:
                msg = (
                    f"Giá trị thứ {idx} (cnt={v:.1f}) nằm ngoài miền tập huấn luyện "
                    f"[{min_v:.1f}, {max_v:.1f}]."
                )
                if strict_domain:
                    errors.append(msg)
                else:
                    warnings.append(msg)
        cleaned.append(v)

    if errors:
        return False, errors, pd.DataFrame(columns=list(feature_names)), warnings

    row_dict: Dict[str, float] = {}
    for fname in feature_names:
        if fname.startswith("cnt_lag_"):
            k = int(fname.split("_")[-1])
            row_dict[fname] = cleaned[-1 - k]
        elif fname.startswith("rolling_mean_"):
            w = int(fname.split("_")[2])
            row_dict[fname] = float(np.mean(cleaned[-w:]))
        else:
            errors.append(f"Không nhận diện được tên đặc trưng: {fname}")

    if errors:
        return False, errors, pd.DataFrame(columns=list(feature_names)), warnings

    df_x = pd.DataFrame([row_dict], columns=list(feature_names))
    return True, errors, df_x, warnings
