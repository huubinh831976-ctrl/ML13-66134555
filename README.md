# Đề tài ML13 — Dự báo số lượt thuê xe đạp ngày kế tiếp bằng hồi quy tuyến tính với đặc trưng trễ

**Học phần:** Đồ án Cơ sở ngành — Ngành Khoa học Máy tính (Khoa Công nghệ Thông tin, Trường Đại học Nha Trang)  
**Giảng viên hướng dẫn:** Thầy Mai Cường Thọ  
**Sinh viên thực hiện:** Nguyễn Nhất Vũ — MSSV: `66134555` — Lớp: `66 KHMT`  
**Mã đề tài:** `ML13` (Nhóm: Chuỗi thời gian)

---

## 1. Giới thiệu bài toán và nguồn dữ liệu

- **Mục tiêu:** Dự báo số lượt thuê xe đạp ngày kế tiếp (`cnt(t+1)`, đơn vị `lượt/ngày`) **CHỈ từ dữ liệu lịch sử `cnt` đã biết đến hết ngày `t`** bằng mô hình **Hồi quy tuyến tính (Linear Regression – OLS)** kết hợp đặc trưng trễ (`cnt_lag_0 .. cnt_lag_{L-1}`) và trung bình trượt có dịch thời gian (`rolling_mean_7_t`, `rolling_mean_14_t`), so sánh trực tiếp với **Baseline Naive** (`cnt(t)`) và **Seasonal Naive tuần** (`cnt(t-6)`).
- **Nguồn dữ liệu:** [Bike Sharing Dataset — UCI Machine Learning Repository (tệp `day.csv`)](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset)
  - Tổng số bản ghi: **731** ngày liên tục (`2011-01-01` đến `2012-12-31`), **0** giá trị khuyết (`NaN`), **0** ngày trùng lặp.
  - Trung bình toàn kỳ: **4,504.35** lượt/ngày (`min = 22`, `max = 8,714`); năm 2012 tăng trưởng **+64.43%** so với năm 2011.
- **Lưu ý phạm vi:** Mô hình dự báo ngắn hạn thuần đặc trưng trễ `cnt` đến hết ngày `t`, **tuyệt đối không sử dụng** `casual`, `registered`, `cnt` tương lai hay thời tiết thực đo ngày `t+1`; do đó không thể lường trước các cú sốc thời tiết cực đoan đột ngột (như siêu bão Sandy ngày `2012-10-29`).

---

## 2. Cấu trúc repository

```text
ML13-66134555/
├── data/
│   ├── raw/day.csv                             # Dữ liệu gốc tải từ UCI (731 ngày)
│   └── bike_day_clean.csv                      # Chuỗi sạch gồm dteday & cnt (đã xóa casual/registered)
├── models/
│   ├── linear_regression_best_pipeline.joblib  # Mô hình chính thức LR(L=5 + roll(7,14)) (Refit Train+Val)
│   ├── linear_regression_lag_only.joblib       # Mô hình đối chứng LR chỉ lag (L=28)
│   └── model_metadata.json                     # Tham số, phương trình & cận miền [min, max]
├── outputs/
│   ├── figures/                                # 7 biểu đồ PNG 300 DPI phục vụ phân tích & báo cáo
│   └── metrics/                                # Toàn bộ JSON/CSV kết quả EDA, X->y, tuning, test, lỗi lớn
├── src/
│   ├── __init__.py
│   ├── config.py                               # Đường dẫn, metadata biến, tỷ lệ chia & SCOPE_NOTICE
│   ├── data_loader.py                          # Đọc/tải UCI day.csv, EDA, chia thời gian & assert chống rò rỉ
│   ├── preprocessing.py                        # Pipeline StandardScaler + OLS không rò rỉ, kiểm tra đầu vào
│   ├── models.py                               # Tự cài MAE/RMSE/R², chọn lag trên Val, trích hệ số & hậu kiểm lỗi
│   ├── visualization.py                        # Sinh đầy đủ 7 biểu đồ trực quan 300 DPI (01..07)
│   ├── train_evaluate.py                       # Script chạy toàn bộ quy trình thực nghiệm
│   └── predict.py                              # CLI demo dự báo 1 ngày từ lịch sử (3 mẫu / --date / --history)
├── tests/
│   └── test_pipeline.py                        # Unit test kiểm tra schema, chống rò rỉ, metric & dự báo
├── requirements.txt
└── README.md
```

---

## 3. Quy trình chống rò rỉ dữ liệu (Anti-Data Leakage)

1. **Loại bỏ tuyệt đối biến rò rỉ ngay khi đọc dữ liệu:** Xóa ngay cột `casual` và `registered`; tách riêng `context_df` (thời tiết, ngày lễ, thứ trong tuần) **chỉ dùng cho EDA và giải thích hậu kiểm Top 10 sai số lớn**, tuyệt đối không đưa vào ma trận đầu vào `X(t)`.
2. **Chia dữ liệu tuần tự theo thời gian (`Chronological Split`) kèm khoảng đệm 1 ngày & `warmup = 30 ngày`:** Mọi cấu hình mô hình và baseline đều được chấm điểm trên **cùng tập ngày mục tiêu `date_target`**, thu được:
   - `Train`: **489** mẫu (`2011-01-31` → `2012-06-02`)
   - `Validation`: **105** mẫu (`2012-06-04` → `2012-09-16`)
   - `Test`: **105** mẫu (`2012-09-18` → `2012-12-31`)
   - Giao ngày mục tiêu giữa `Train–Val`, `Train–Test`, `Val–Test` đều bằng **0**, thỏa mãn nghiêm ngặt `max(Train.date_target) < min(Val.date_t)` và `max(Val.date_target) < min(Test.date_t)`.
3. **Chọn siêu tham số độc lập trên Validation & chuẩn hóa không rò rỉ:** Khảo sát `L ∈ {1,2,3,5,7,14,21,28,30}` cùng trung bình trượt dịch thời gian `[t-w+1..t]` chỉ trên `Validation`, chọn được **`LR(L=5 + roll(7,14))`** (`Val RMSE = 803.07`, giảm **16.24%** so với Baseline Naive `958.72`). `StandardScaler` trong `Pipeline` chỉ `fit` trên tập huấn luyện, không bao giờ chạm tập `Test`.

---

## 4. Hướng dẫn cài đặt và chạy tái lập

```powershell
# 1. Cài đặt thư viện phụ thuộc
pip install -r requirements.txt

# 2. Chạy toàn bộ quy trình EDA, kiểm chứng chống rò rỉ, chọn lag, đánh giá Test và sinh 7 biểu đồ
python -m src.train_evaluate

# 3. Chạy demo dự báo 3 tình huống tiêu biểu (ngày thường, bão Sandy 2012-10-29, ngoài tập 2013-01-01)
python -m src.predict --demo

# 4. Dự báo cho một ngày cụ thể trong day.csv hoặc tự nhập chuỗi 14 ngày lịch sử gần nhất
python -m src.predict --date 2012-10-15
python -m src.predict --next-day
python -m src.predict --history "4200,4300,4400,4500,4600,4700,4800,4900,5000,5100,5200,5300,5400,5500"

# 5. Chạy bộ kiểm thử đơn vị (Unit Tests)
python -m unittest discover -s tests -v
```

---

## 5. Kết quả thực nghiệm trên tập Test (`n = 105`, `2012-09-18` → `2012-12-31`)

| Mô hình | Chế độ huấn luyện | Test MAE | Test RMSE | Test R² | Giảm MAE / Naive | Giảm RMSE / Naive |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline Naive (`cnt(t)`)** | Không huấn luyện | `943.83` | `1,381.54` | `0.5148` | `0.00%` | `0.00%` |
| **Seasonal Naive tuần (`cnt(t-6)`)** | Không huấn luyện | `1,387.02` | `1,985.26` | `-0.0020` | `-46.96%` | `-43.70%` |
| **LR chỉ lag (`LR(L=28)`)** | Train + Val (Refit) | `915.65` | `1,357.93` | `0.5312` | `+2.99%` | `+1.71%` |
| **`LR(L=5 + roll(7,14))` [Chính thức]** | **Train + Val (Refit)** | **`893.31`** | **`1,345.91`** | **`0.5395`** | **`+5.35%`** | **`+2.58%`** |

- **Phương trình hồi quy chính thức:**
  ```text
  y_hat(t+1) = 187.9152 + 0.2887*cnt(t) - 0.0320*cnt(t-1) - 0.0606*cnt(t-2) - 0.0843*cnt(t-3) - 0.0340*cnt(t-4) + 0.3284*roll7(t) + 0.5641*roll14(t)
  ```
- **Nhận xét chính:** Mô hình **`LR(L=5 + roll(7,14))`** chỉ dùng **7 đặc trưng gọn nhẹ** nhưng vượt trội cả Baseline Naive (`-5.35% MAE`, `-2.58% RMSE`) lẫn mô hình chỉ dùng lag (`LR(L=28)`). Phân tích hậu kiểm cho thấy sai số lớn nhất tập trung vào các cú sốc thời tiết cực đoan mà lịch sử `cnt` không thể biết trước — điển hình là siêu bão Sandy ngày **`2012-10-29`** (`cnt` thực tế tụt xuống `22`, dự báo `6,156.07`, sai số `-6,134.07`).

---

## 6. Biểu đồ trực quan tiêu biểu

| Khảo sát số lag `L` trên Validation | Thực tế vs Dự báo trên Test | Phân tích phần dư |
| :---: | :---: | :---: |
| ![Lag Tuning](outputs/figures/04_lag_tuning_validation.png) | ![Actual vs Predicted](outputs/figures/05_actual_vs_predicted_test.png) | ![Residual Analysis](outputs/figures/06_residual_analysis.png) |
