# -*- coding: utf-8 -*-
"""Trực quan hóa 7 biểu đồ PNG 300 DPI chuẩn báo cáo cho đề tài ML13."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import SEASON_VN_MAP

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Segoe UI", "DejaVu Sans", "Arial", "Tahoma"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.dpi"] = 300


def _save_fig(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_cnt_time_series_eda(
    series_df: pd.DataFrame,
    autocorr: Dict[str, float],
    output_path: Path,
) -> None:
    """Hình 1: Chuỗi cnt 2011–2012 (kèm MA7/MA30 minh họa EDA) và tự tương quan ACF lag 1..14."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13.5, 8.2), gridspec_kw={"height_ratios": [1.65, 1.0]})

    dates = series_df["dteday"]
    cnt = series_df["cnt"]
    ax1.plot(dates, cnt, color="#90CDF4", lw=1.0, alpha=0.9, label="cnt thực tế theo ngày")
    ax1.plot(dates, cnt.rolling(7).mean(), color="#2B6CB0", lw=1.7, label="Trung bình trượt 7 ngày (EDA)")
    ax1.plot(dates, cnt.rolling(30).mean(), color="#C53030", lw=2.2, label="Trung bình trượt 30 ngày (EDA)")
    ax1.axvline(pd.Timestamp("2012-01-01"), color="#4A5568", linestyle=":", lw=1.4)
    ax1.text(pd.Timestamp("2012-01-06"), float(cnt.max()) * 0.96, "Năm 2012 (+64.43% TB)", fontsize=9, fontweight="bold", color="#2D3748", va="top")
    ax1.set_title("(a) Chuỗi số lượt thuê xe đạp theo ngày (cnt) giai đoạn 2011–2012 (n = 731 ngày)", fontsize=11.5, fontweight="bold")
    ax1.set_ylabel("Số lượt thuê xe (cnt)", fontsize=10)
    ax1.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax1.grid(alpha=0.28, linestyle=":")
    ax1.legend(loc="upper left", fontsize=9, frameon=True)

    lags = list(range(1, len(autocorr) + 1))
    vals = [autocorr[f"lag_{k}"] for k in lags]
    bars = ax2.bar(lags, vals, color="#2B6CB0", alpha=0.82, edgecolor="white")
    for b, v in zip(bars, vals):
        ax2.text(b.get_x() + b.get_width() / 2.0, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=8.2)
    ax2.set_ylim(0, 1.05)
    ax2.set_xticks(lags)
    ax2.set_title("(b) Hệ số tự tương quan (ACF) của chuỗi cnt từ độ trễ lag 1 đến lag 14", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Độ trễ k (ngày)", fontsize=10)
    ax2.set_ylabel("Tự tương quan r(k)", fontsize=10)
    ax2.grid(axis="y", alpha=0.28, linestyle=":")

    fig.suptitle("ML13 – Khám phá dữ liệu chuỗi thời gian Bike Sharing (UCI day.csv)", fontsize=13, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    _save_fig(fig, output_path)


def plot_year_season_boxplots(context_df: pd.DataFrame, output_path: Path) -> None:
    """Hình 2: Boxplot so sánh phân bố cnt giữa năm 2011 vs 2012 và theo 4 mùa."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2))

    y2011 = context_df.loc[context_df["year"] == 2011, "cnt"].to_numpy()
    y2012 = context_df.loc[context_df["year"] == 2012, "cnt"].to_numpy()
    bp1 = ax1.boxplot(
        [y2011, y2012],
        tick_labels=["Năm 2011\n(365 ngày)", "Năm 2012\n(366 ngày)"],
        patch_artist=True,
        widths=0.48,
        medianprops=dict(color="#1A202C", linewidth=1.8),
        flierprops=dict(marker="o", markersize=4.5, markerfacecolor="#DD6B20", alpha=0.75),
    )
    for patch, color in zip(bp1["boxes"], ["#63B3ED", "#F6AD55"]):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)
    ax1.set_title("(a) Phân bố cnt năm 2011 vs 2012", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Số lượt thuê xe (cnt)", fontsize=10)
    ax1.grid(axis="y", alpha=0.28, linestyle=":")

    season_arrays = [context_df.loc[context_df["season"] == s, "cnt"].to_numpy() for s in (1, 2, 3, 4)]
    season_labels = [SEASON_VN_MAP[s].replace(" (", "\n(") for s in (1, 2, 3, 4)]
    bp2 = ax2.boxplot(
        season_arrays,
        tick_labels=season_labels,
        patch_artist=True,
        widths=0.52,
        medianprops=dict(color="#1A202C", linewidth=1.8),
        flierprops=dict(marker="o", markersize=4.5, markerfacecolor="#DD6B20", alpha=0.75),
    )
    for patch, color in zip(bp2["boxes"], ["#68D391", "#FBD38D", "#FC8181", "#B794F4"]):
        patch.set_facecolor(color)
        patch.set_alpha(0.78)
    ax2.set_title("(b) Phân bố cnt theo 4 mùa (2011–2012)", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Số lượt thuê xe (cnt)", fontsize=10)
    ax2.grid(axis="y", alpha=0.28, linestyle=":")

    fig.suptitle("Biểu đồ hộp (Boxplot) đánh giá độ phân tán & xu hướng mùa vụ của cnt", fontsize=12.5, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    _save_fig(fig, output_path)


def plot_train_val_test_split(
    series_df: pd.DataFrame,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    output_path: Path,
) -> None:
    """Hình 3: Trực quan hóa phân chia Train / Validation / Test theo thứ tự thời gian."""
    fig, ax = plt.subplots(figsize=(13.2, 5.2))
    warmup_part = series_df[series_df["dteday"] < train_df["date_target"].min()]

    ax.plot(warmup_part["dteday"], warmup_part["cnt"], color="#A0AEC0", lw=1.3, linestyle="--", label=f"Warmup lịch sử ({len(warmup_part)} ngày)")
    ax.plot(train_df["date_target"], train_df["y_target"], color="#2B6CB0", lw=1.5, label=f"Train ({len(train_df)} mẫu: {train_df['date_target'].min().strftime('%Y-%m-%d')} → {train_df['date_target'].max().strftime('%Y-%m-%d')})")
    ax.plot(val_df["date_target"], val_df["y_target"], color="#DD6B20", lw=1.6, label=f"Validation ({len(val_df)} mẫu: {val_df['date_target'].min().strftime('%Y-%m-%d')} → {val_df['date_target'].max().strftime('%Y-%m-%d')})")
    ax.plot(test_df["date_target"], test_df["y_target"], color="#2F855A", lw=1.7, label=f"Test ({len(test_df)} mẫu: {test_df['date_target'].min().strftime('%Y-%m-%d')} → {test_df['date_target'].max().strftime('%Y-%m-%d')})")

    ax.axvspan(train_df["date_target"].min(), train_df["date_target"].max(), color="#2B6CB0", alpha=0.07)
    ax.axvspan(val_df["date_target"].min(), val_df["date_target"].max(), color="#DD6B20", alpha=0.10)
    ax.axvspan(test_df["date_target"].min(), test_df["date_target"].max(), color="#2F855A", alpha=0.10)
    ax.axvline(val_df["date_target"].min(), color="#DD6B20", linestyle="--", lw=1.3)
    ax.axvline(test_df["date_target"].min(), color="#2F855A", linestyle="--", lw=1.3)

    ax.set_title("Phân chia chuỗi cnt (2011–2012) theo thứ tự thời gian (không shuffle, khoảng đệm 1 ngày)", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Ngày mục tiêu (date_target = t + 1)", fontsize=10)
    ax.set_ylabel("Số lượt thuê xe (cnt)", fontsize=10)
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.grid(alpha=0.28, linestyle=":")
    ax.legend(loc="upper left", fontsize=8.8, frameon=True)
    _save_fig(fig, output_path)


def plot_lag_tuning_validation(
    tuning_df: pd.DataFrame,
    best_model_name: str,
    best_lag: int,
    best_val_mae: float,
    best_val_rmse: float,
    val_baselines: Dict[str, float],
    output_path: Path,
) -> None:
    """Hình 4: Đường cong khảo sát số lag L trên tập Validation (MAE & RMSE)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.2), sharex=True)

    styles = [
        ("LR (chỉ lag)", "#2B6CB0", "o", "-"),
        ("LR (lag + rolling_7)", "#DD6B20", "s", "--"),
        ("LR (lag + rolling_7 + rolling_14)", "#2F855A", "^", "-."),
    ]
    for ax, col, ylabel, naive_v, best_v, title in [
        (ax1, "val_mae", "Validation MAE (lượt/ngày)", val_baselines["naive_mae"], best_val_mae, "(a) Validation MAE theo số lag L"),
        (ax2, "val_rmse", "Validation RMSE (lượt/ngày)", val_baselines["naive_rmse"], best_val_rmse, "(b) Validation RMSE theo số lag L (Tiêu chí chọn)"),
    ]:
        for fam, color, marker, ls in styles:
            sub = tuning_df[tuning_df["family"] == fam].sort_values("lag_L")
            ax.plot(sub["lag_L"], sub[col], color=color, marker=marker, linestyle=ls, lw=1.9, ms=5.5, label=fam)
        ax.axhline(naive_v, color="#C53030", linestyle=":", lw=1.8, label=f"Baseline Naive ({naive_v:,.1f})")
        ax.scatter([best_lag], [best_v], color="#1A202C", s=125, marker="*", zorder=6, label=f"Tối ưu: {best_model_name}")
        ax.annotate(
            f"Best L={best_lag}\n({best_v:,.1f})",
            xy=(best_lag, best_v),
            xytext=(24, 34),
            textcoords="offset points",
            fontsize=8.5,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.25", fc="#FEFCBF", ec="#718096", alpha=0.95),
            arrowprops=dict(arrowstyle="->", color="#2D3748"),
        )
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Số đặc trưng trễ L (ngày)", fontsize=10)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.grid(alpha=0.28, linestyle=":")
        ax.legend(fontsize=8.3, loc="best")

    fig.suptitle("Lựa chọn số lag L và trung bình trượt trên tập Validation (không sử dụng tập Test)", fontsize=12.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    _save_fig(fig, output_path)


def plot_actual_vs_predicted_test(
    test_df: pd.DataFrame,
    y_pred_lr: np.ndarray,
    y_pred_naive: np.ndarray,
    metrics_lr: Dict[str, float],
    metrics_naive: Dict[str, float],
    best_model_name: str,
    top_errors_df: pd.DataFrame,
    output_path: Path,
) -> None:
    """Hình 5: So sánh Thực tế vs Dự báo trên tập Test (chuỗi thời gian + Scatter y = ŷ)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.6), gridspec_kw={"width_ratios": [1.55, 1.0]})

    dates = test_df["date_target"]
    y_true = test_df["y_target"].to_numpy(dtype=np.float64)

    ax1.plot(dates, y_true, color="#1A202C", lw=2.0, label="Thực tế cnt(t+1)")
    ax1.plot(dates, y_pred_naive, color="#A0AEC0", lw=1.2, linestyle="--", label=f"Baseline Naive (RMSE={metrics_naive['rmse']:,.1f})")
    ax1.plot(dates, y_pred_lr, color="#2B6CB0", lw=1.9, label=f"{best_model_name} (RMSE={metrics_lr['rmse']:,.1f})")

    offsets = [(14, 6), (6, -26), (-72, 24), (12, -24), (-52, -26)]
    for i, (_, r) in enumerate(top_errors_df.head(5).iterrows()):
        dt_e = pd.Timestamp(r["date_target"])
        ax1.scatter([dt_e], [float(r["cnt_thuc_te"])], color="#C53030", s=58, zorder=6, label="Top 5 ngày sai số lớn" if i == 0 else None)
        ox, oy = offsets[i % len(offsets)]
        ax1.annotate(
            f"#{int(r['hang'])} {r['date_target']}",
            xy=(dt_e, float(r["cnt_thuc_te"])),
            xytext=(ox, oy),
            textcoords="offset points",
            fontsize=7.8,
            fontweight="bold",
            color="#9B2C2C",
            bbox=dict(boxstyle="round,pad=0.2", fc="#FFF5F5", ec="#E53E3E", alpha=0.9),
            arrowprops=dict(arrowstyle="->", color="#E53E3E", lw=0.8),
        )
    ax1.set_title("(a) Chuỗi Thực tế vs Dự báo theo ngày trên tập Test", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Ngày mục tiêu (dteday)", fontsize=9.5)
    ax1.set_ylabel("Số lượt thuê xe (cnt)", fontsize=9.5)
    ax1.xaxis.set_major_locator(mdates.DayLocator(interval=14))
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    ax1.grid(alpha=0.28, linestyle=":")
    ax1.legend(loc="lower left", fontsize=8.3)

    v_min = float(min(y_true.min(), y_pred_lr.min())) - 350.0
    v_max = float(max(y_true.max(), y_pred_lr.max())) + 350.0
    ax2.scatter(y_true, y_pred_lr, s=30, alpha=0.72, color="#2B6CB0", edgecolors="white", linewidth=0.4)
    ax2.plot([v_min, v_max], [v_min, v_max], color="#C53030", linestyle="--", lw=1.7, label="Đường lý tưởng y = ŷ")
    ax2.set_xlim(v_min, v_max)
    ax2.set_ylim(v_min, v_max)
    ax2.set_title("(b) Thực tế vs Dự báo (Scatter trên Test)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Thực tế y (lượt/ngày)", fontsize=9.5)
    ax2.set_ylabel("Dự báo ŷ (lượt/ngày)", fontsize=9.5)
    ax2.grid(alpha=0.28, linestyle=":")
    info_txt = f"MAE  = {metrics_lr['mae']:,.2f}\nRMSE = {metrics_lr['rmse']:,.2f}\nR²   = {metrics_lr['r2']:.4f}"
    ax2.text(0.05, 0.95, info_txt, transform=ax2.transAxes, va="top", fontsize=9, family="monospace", bbox=dict(boxstyle="round,pad=0.4", fc="#F7FAFC", ec="#CBD5E0"))
    ax2.legend(loc="lower right", fontsize=8.5)

    fig.suptitle(f"Đánh giá hiệu năng trên tập Test (n = {len(y_true)}) — {best_model_name}", fontsize=13, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    _save_fig(fig, output_path)


def plot_residual_analysis(
    test_df: pd.DataFrame,
    y_pred_lr: np.ndarray,
    y_pred_naive: np.ndarray,
    best_model_name: str,
    output_path: Path,
) -> None:
    """Hình 6: Phân tích phần dư 2x2 trên tập Test (LR chính thức so với Baseline Naive)."""
    dates = test_df["date_target"]
    y_true = test_df["y_target"].to_numpy(dtype=np.float64)
    res_lr = y_true - y_pred_lr
    res_naive = y_true - y_pred_naive

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.8))

    # (0,0) Residuals over time
    ax = axes[0, 0]
    ax.plot(dates, res_lr, color="#2B6CB0", marker="o", ms=3, lw=1.2)
    ax.axhline(0.0, color="#C53030", linestyle="--", lw=1.5)
    rmse_lr = float(np.sqrt(np.mean(res_lr ** 2)))
    ax.axhline(rmse_lr, color="#DD6B20", linestyle=":", lw=1.2, label=f"±RMSE ({rmse_lr:,.0f})")
    ax.axhline(-rmse_lr, color="#DD6B20", linestyle=":", lw=1.2)
    ax.set_title(f"(1) Phần dư theo thời gian — {best_model_name}", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Phần dư e = y - ŷ", fontsize=9.5)
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=20))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    ax.grid(alpha=0.28, linestyle=":")
    ax.legend(fontsize=8.5)

    # (0,1) Residuals vs Predicted
    ax = axes[0, 1]
    ax.scatter(y_pred_lr, res_lr, s=26, alpha=0.68, color="#2B6CB0", edgecolors="white", lw=0.3)
    ax.axhline(0.0, color="#C53030", linestyle="--", lw=1.5, label="Đường chuẩn e = 0")
    order = np.argsort(y_pred_lr)
    z2 = np.polyfit(y_pred_lr, res_lr, 2)
    ax.plot(y_pred_lr[order], np.polyval(z2, y_pred_lr[order]), color="#D69E2E", lw=2.0, label="Xu hướng bậc 2")
    ax.set_title("(2) Phần dư vs Giá trị dự báo — Linear Regression", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Giá trị dự báo ŷ (lượt/ngày)", fontsize=9.5)
    ax.set_ylabel("Phần dư e = y - ŷ", fontsize=9.5)
    ax.grid(alpha=0.28, linestyle=":")
    ax.legend(fontsize=8.5)

    # (1,0) Histogram LR
    ax = axes[1, 0]
    ax.hist(res_lr, bins=18, color="#2B6CB0", alpha=0.78, edgecolor="white")
    ax.axvline(0.0, color="#C53030", linestyle="--", lw=1.5, label="e = 0")
    ax.axvline(float(np.mean(res_lr)), color="#1A202C", lw=1.4, label=f"TB = {np.mean(res_lr):+.1f}")
    ax.set_title(f"(3) Phân phối phần dư — {best_model_name}", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Phần dư e (lượt/ngày)", fontsize=9.5)
    ax.set_ylabel("Số ngày Test", fontsize=9.5)
    ax.grid(axis="y", alpha=0.28, linestyle=":")
    ax.legend(fontsize=8.5)

    # (1,1) Histogram Naive
    ax = axes[1, 1]
    ax.hist(res_naive, bins=18, color="#718096", alpha=0.78, edgecolor="white")
    ax.axvline(0.0, color="#C53030", linestyle="--", lw=1.5, label="e = 0")
    ax.axvline(float(np.mean(res_naive)), color="#1A202C", lw=1.4, label=f"TB = {np.mean(res_naive):+.1f}")
    ax.set_title("(4) Phân phối phần dư — Baseline Naive (cnt(t))", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Phần dư e (lượt/ngày)", fontsize=9.5)
    ax.set_ylabel("Số ngày Test", fontsize=9.5)
    ax.grid(axis="y", alpha=0.28, linestyle=":")
    ax.legend(fontsize=8.5)

    fig.suptitle("Phân tích phần dư (Residual Analysis) trên tập Test", fontsize=13, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    _save_fig(fig, output_path)


def plot_coefficients_and_top_errors(
    coef_info: Dict[str, Any],
    top_errors_df: pd.DataFrame,
    best_model_name: str,
    output_path: Path,
) -> None:
    """Hình 7: Hệ số hồi quy w_i của mô hình tối ưu & Top 10 ngày sai số lớn nhất trên Test."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.4))

    feats: List[Dict[str, Any]] = coef_info["features"]
    labels = [f["short_label"] for f in feats]
    coefs = [f["coef_original"] for f in feats]
    colors = ["#2B6CB0" if w >= 0 else "#C53030" for w in coefs]

    y_pos = np.arange(len(labels))
    bars1 = ax1.barh(y_pos, coefs, color=colors, alpha=0.85, edgecolor="#2D3748", lw=0.6)
    ax1.axvline(0.0, color="#1A202C", lw=1.1)
    for b, w in zip(bars1, coefs):
        offset = 0.015 if w >= 0 else -0.015
        ha = "left" if w >= 0 else "right"
        ax1.text(w + offset, b.get_y() + b.get_height() / 2.0, f"{w:+.3f}", va="center", ha=ha, fontsize=8.5, fontweight="bold")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=9.5)
    ax1.set_xlim(min(coefs) - 0.14, max(coefs) + 0.16)
    ax1.set_title(f"(a) Hệ số hồi quy gốc w_i — {best_model_name}\n(w_0 = {coef_info['intercept_original']:+.2f})", fontsize=10.5, fontweight="bold")
    ax1.set_xlabel("Giá trị hệ số w_i", fontsize=9.5)
    ax1.grid(axis="x", alpha=0.28, linestyle=":")

    top_rev = top_errors_df.iloc[::-1]
    e_labels = [f"#{int(r['hang'])} {r['date_target']}" for _, r in top_rev.iterrows()]
    e_vals = top_rev["abs_error"].to_numpy(dtype=np.float64)
    y_e = np.arange(len(e_labels))
    bars2 = ax2.barh(y_e, e_vals, color="#E53E3E", alpha=0.82, edgecolor="white")
    for b, v in zip(bars2, e_vals):
        ax2.text(v + 70, b.get_y() + b.get_height() / 2.0, f"{v:,.0f}", va="center", fontsize=8.3, fontweight="bold")
    ax2.set_yticks(y_e)
    ax2.set_yticklabels(e_labels, fontsize=9)
    ax2.set_xlim(0, float(e_vals.max()) * 1.18)
    ax2.set_title("(b) Top 10 ngày có |sai số| lớn nhất trên tập Test", fontsize=10.5, fontweight="bold")
    ax2.set_xlabel("|Thực tế - Dự báo| (lượt/ngày)", fontsize=9.5)
    ax2.grid(axis="x", alpha=0.28, linestyle=":")

    fig.suptitle("Giải thích trọng số mô hình hồi quy và các ngày sai số đột biến (Test)", fontsize=12.5, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    _save_fig(fig, output_path)
