# Ứng dụng thuật toán học máy trong dự báo độ trễ giao hàng

Ứng dụng web **Streamlit** phục vụ đồ án mini ngành Khoa học dữ liệu, phân tích dữ liệu đơn hàng thương mại điện tử Olist (Brazil) và triển khai dự báo thời gian giao hàng trễ (`delay_days`) bằng 3 mô hình học máy đã huấn luyện: **Linear Regression**, **Decision Tree Regressor**, và **Random Forest Regressor**.

## Cấu trúc thư mục

```text
DuBaoDoTreGiaoHang/
├── data/
│   ├── raw/                        # Dữ liệu Olist gốc (được .gitignore bỏ qua khi đẩy GitHub)
│   └── processed/
│       └── delivery_clean.csv      # Tập dữ liệu sạch (96,470 đơn hàng, 11 cột)
├── models/
│   ├── linear_regression.pkl       # Mô hình Linear Regression đã huấn luyện
│   ├── decision_tree.pkl           # Mô hình Decision Tree Regressor đã huấn luyện
│   └── random_forest.pkl           # Mô hình Random Forest Regressor đã huấn luyện
├── notebooks/                      # Notebook tiền xử lý, huấn luyện và đánh giá
├── streamlit_app/                  # Thư mục riêng chứa toàn bộ ứng dụng Streamlit
│   ├── .streamlit/
│   │   └── config.toml             # Giao diện sáng tông xanh dương - trắng - xám
│   ├── app.py                      # Điểm chạy chính của ứng dụng Streamlit
│   ├── requirements.txt            # Danh sách thư viện cần thiết
│   ├── pages_ui/                   # 5 trang giao diện tách module
│   │   ├── page_dashboard.py       # Trang 1: Dashboard tổng quan
│   │   ├── page_exploration.py     # Trang 2: Khám phá dữ liệu (EDA)
│   │   ├── page_models.py          # Trang 3: So sánh mô hình & Feature Importance
│   │   ├── page_prediction.py      # Trang 4: Dự đoán độ trễ cho đơn hàng mới
│   │   └── page_about.py           # Trang 5: Thông tin đề tài & thành viên
│   ├── src/                        # Logic dữ liệu, tiền xử lý, nạp mô hình & biểu đồ
│   └── tests/
│       └── test_pipeline.py        # Kiểm thử tự động pipeline dữ liệu, mô hình và giao diện
├── .gitignore
└── README.md
```

## Cài đặt và chạy ứng dụng

1. Cài thư viện (từ thư mục gốc `DuBaoDoTreGiaoHang`):
   ```bash
   pip install -r streamlit_app/requirements.txt
   ```
2. Chạy ứng dụng từ thư mục gốc `DuBaoDoTreGiaoHang`:
   ```bash
   streamlit run streamlit_app/app.py
   ```
   *(Hoặc vào thư mục `streamlit_app` rồi chạy `streamlit run app.py`)*
3. Khi deploy trên **Streamlit Community Cloud**, điền **Main file path** là:
   ```text
   streamlit_app/app.py
   ```
4. (Tùy chọn) Cập nhật tên thành viên nhóm, MSSV và giảng viên hướng dẫn trong `streamlit_app/src/config.py` (`PROJECT_INFO`).
