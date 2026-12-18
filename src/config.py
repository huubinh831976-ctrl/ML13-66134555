# -*- coding: utf-8 -*-
"""Cấu hình trung tâm cho đề tài ML13: Dự báo số lượt thuê xe đạp ngày kế tiếp."""

from __future__ import annotations

import ctypes
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_PATH: Path = DATA_DIR / "raw" / "day.csv"
CLEAN_CSV_PATH: Path = DATA_DIR / "bike_day_clean.csv"

MODELS_DIR: Path = PROJECT_ROOT / "models"
OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"
FIGURES_DIR: Path = OUTPUTS_DIR / "figures"
METRICS_DIR: Path = OUTPUTS_DIR / "metrics"

UCI_DATASET_PAGE: str = "https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset"
UCI_DOWNLOAD_URLS: Tuple[str, ...] = (
    "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip",
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00275/Bike-Sharing-Dataset.zip",
)

# Thông tin hành chính đề tài
PROJECT_META: Dict[str, str] = {
    "school": "Trường Đại học Nha Trang – Khoa Công nghệ Thông tin",
    "course": "Đồ án Cơ sở ngành – Ngành Khoa học Máy tính",
    "advisor": "Thầy Mai Cường Thọ",
    "student": "Nguyễn Nhất Vũ — MSSV: 66134555 — Lớp: 66 KHMT",
    "code": "ML13",
    "group": "Chuỗi thời gian",
    "title": "Dự báo số lượt thuê xe đạp ngày kế tiếp bằng hồi quy tuyến tính với đặc trưng trễ",
}

# Tỷ lệ chia theo thứ tự thời gian & khoảng đệm chống rò rỉ
TRAIN_RATIO: float = 0.70
VAL_RATIO: float = 0.15
TEST_RATIO: float = 0.15
EMBARGO_DAYS: int = 1

# Không gian tìm kiếm siêu tham số trên tập Validation
LAG_CANDIDATES: List[int] = [1, 2, 3, 5, 7, 14, 21, 28, 30]
ROLLING_WINDOWS_ALL: Tuple[int, ...] = (7, 14)

# Các cột tuyệt đối không được phép xuất hiện trong ma trận đặc trưng X(t)
LEAKAGE_DROP_COLS: Tuple[str, ...] = ("casual", "registered")
FORBIDDEN_FEATURE_COLS: Tuple[str, ...] = (
    "casual",
    "registered",
    "cnt_future",
    "y_target",
    "temp",
    "atemp",
    "hum",
    "windspeed",
    "weathersit",
    "holiday",
    "workingday",
    "weekday",
    "season",
    "yr",
    "mnth",
    "instant",
    "dteday",
    "date_t",
    "date_target",
)

WEATHERSIT_MAP: Dict[int, str] = {
    1: "1 - Quang / Ít mây",
    2: "2 - Sương mù / Nhiều mây",
    3: "3 - Mưa / Tuyết nhẹ",
    4: "4 - Mưa bão lớn",
}

WEEKDAY_VN_MAP: Dict[int, str] = {
    0: "Thứ 2",
    1: "Thứ 3",
    2: "Thứ 4",
    3: "Thứ 5",
    4: "Thứ 6",
    5: "Thứ 7",
    6: "Chủ nhật",
}

SEASON_VN_MAP: Dict[int, str] = {
    1: "Mùa 1 (Xuân/UCI)",
    2: "Mùa 2 (Hè/UCI)",
    3: "Mùa 3 (Thu/UCI)",
    4: "Mùa 4 (Đông/UCI)",
}


@dataclass(frozen=True)
class FeatureMeta:
    """Thông tin mô tả biến dữ liệu dùng trong bảng & báo cáo."""

    code: str
    vietnamese_name: str
    unit: str
    role: str


BASE_COLUMN_METADATA: Dict[str, FeatureMeta] = {
    "dteday": FeatureMeta("dteday", "Ngày quan trắc", "YYYY-MM-DD", "Trục thời gian sắp xếp tăng dần"),
    "cnt": FeatureMeta("cnt", "Tổng lượt thuê xe", "lượt/ngày", "Chuỗi mục tiêu duy nhất dùng tạo đặc trưng trễ"),
    "temp": FeatureMeta("temp", "Nhiệt độ chuẩn hóa", "°C (×41)", "Ngữ cảnh hậu kiểm (KHÔNG dùng cho X)"),
    "hum": FeatureMeta("hum", "Độ ẩm chuẩn hóa", "% (×100)", "Ngữ cảnh hậu kiểm (KHÔNG dùng cho X)"),
    "windspeed": FeatureMeta("windspeed", "Tốc độ gió chuẩn hóa", "km/h (×67)", "Ngữ cảnh hậu kiểm (KHÔNG dùng cho X)"),
    "weathersit": FeatureMeta("weathersit", "Tình trạng thời tiết", "mã 1–4", "Ngữ cảnh hậu kiểm (KHÔNG dùng cho X)"),
    "holiday": FeatureMeta("holiday", "Ngày lễ", "0 / 1", "Ngữ cảnh hậu kiểm (KHÔNG dùng cho X)"),
    "workingday": FeatureMeta("workingday", "Ngày làm việc", "0 / 1", "Ngữ cảnh hậu kiểm (KHÔNG dùng cho X)"),
}

SCOPE_NOTICE: str = (
    "LƯU Ý PHẠM VI: Kết quả dự báo lượt thuê xe ngày kế tiếp (cnt) CHỈ sử dụng lịch sử cnt "
    "đã biết đến hết ngày t (không dùng casual/registered hay thời tiết thực đo của ngày t+1); "
    "mô hình phù hợp dự báo ngắn hạn trong điều kiện bình thường và không thể biết trước các cú sốc "
    "thời tiết cực đoan (như siêu bão) hay sự kiện bất thường."
)


def describe_feature_name(name: str) -> Tuple[str, str]:
    """Trả về (nhãn ngắn, ý nghĩa tiếng Việt) cho một tên đặc trưng trễ/trượt."""
    if name.startswith("cnt_lag_"):
        k = int(name.split("_")[-1])
        if k == 0:
            return "cnt(t)", "Số lượt thuê ngày hiện tại t (đã biết)"
        return f"cnt(t-{k})", f"Số lượt thuê ngày t-{k}"
    if name.startswith("rolling_mean_"):
        w = int(name.split("_")[2])
        return f"roll{w}(t)", f"Trung bình trượt {w} ngày kết thúc tại ngày t"
    return name, name


def setup_windows_utf8_console() -> None:
    """Thiết lập UTF-8 an toàn cho Windows terminal (CMD/PowerShell)."""
    if os.name == "nt":
        try:
            ctypes.windll.kernel32.SetConsoleOutputCP(65001)
            ctypes.windll.kernel32.SetConsoleCP(65001)
        except Exception:
            pass
    for stream in (sys.stdout, sys.stderr):
        if stream is not None and hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass
