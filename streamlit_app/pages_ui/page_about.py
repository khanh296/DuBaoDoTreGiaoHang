"""Trang 5: About — Thông tin đề tài, lý do chọn đề tài, mục tiêu, công nghệ và thành viên."""

import pandas as pd
import streamlit as st

from src.config import PROJECT_INFO
from src.styles import render_page_header, render_section_title


def render_about_page() -> None:
    """Hiển thị Trang 5: Giới thiệu tổng thể đồ án mini và thông tin nhóm thực hiện."""
    render_page_header(
        "Giới thiệu đồ án",
        PROJECT_INFO["subtitle"],
    )

    c1, c2 = st.columns(2)
    with c1:
        render_section_title("1. Thông tin chung & Lý do lựa chọn đề tài")
        st.markdown(
            f"""
            <div class="info-box">
                <p><strong>Tên đề tài:</strong> {PROJECT_INFO['title']}</p>
                <p><strong>Quy mô:</strong> {PROJECT_INFO['course']}</p>
                <p><strong>Lý do lựa chọn đề tài:</strong></p>
                <ul style="margin-bottom: 0; padding-left: 1.2rem;">
                    <li>Trong thương mại điện tử, giao hàng trễ làm giảm mức độ hài lòng, tăng chi phí hỗ trợ khách hàng và ảnh hưởng trực tiếp tới tỷ lệ quay lại mua hàng.</li>
                    <li>Dữ liệu thực tế từ hệ thống <strong>Olist (Brazil)</strong> có đầy đủ mốc thời gian đặt hàng, dự kiến giao, giao thực tế, chi phí và khu vực địa lý, rất phù hợp để thực hành trọn vẹn quy trình Khoa học dữ liệu.</li>
                    <li>Việc chuyển mô hình học máy thành ứng dụng web trực quan giúp kết nối giữa phân tích định lượng và khả năng hỗ trợ ra quyết định thực tiễn.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c2:
        render_section_title("2. Mục tiêu nghiên cứu")
        st.markdown(
            """
            <div class="info-box">
                <ol style="margin-bottom: 0; padding-left: 1.2rem;">
                    <li><strong>Phân tích dữ liệu đơn hàng:</strong> Tiền xử lý, làm sạch từ 3 bảng gốc Olist và khám phá các yếu tố mùa vụ, địa lý, chi phí ảnh hưởng đến giao hàng.</li>
                    <li><strong>Xây dựng mô hình dự báo:</strong> Huấn luyện 3 thuật toán hồi quy (Linear Regression, Decision Tree Regressor, Random Forest Regressor) dự báo <code>delay_days</code>.</li>
                    <li><strong>So sánh hiệu quả thuật toán:</strong> Đánh giá khách quan qua các thước đo MAE, MSE, RMSE, R² và đối chiếu với mô hình cơ sở (Baseline).</li>
                    <li><strong>Giải thích mô hình:</strong> Phân tích Feature Importance và hệ số hồi quy chuẩn hóa để xác định mức độ đóng góp của từng trường dữ liệu.</li>
                    <li><strong>Triển khai ứng dụng web:</strong> Xây dựng Dashboard tương tác bằng Streamlit phục vụ trình bày và dự đoán trực tiếp.</li>
                </ol>
            </div>
            """,
            unsafe_allow_html=True,
        )

    render_section_title("3. Công nghệ và thư viện sử dụng")
    tech_df = pd.DataFrame(
        [
            {"Nhóm công nghệ": "Ngôn ngữ & Giao diện Web", "Công cụ": "Python, Streamlit", "Vai trò": "Xây dựng ứng dụng web 5 trang, biểu mẫu dự đoán và Dashboard tương tác"},
            {"Nhóm công nghệ": "Xử lý & Phân tích dữ liệu", "Công cụ": "Pandas, NumPy", "Vai trò": "Làm sạch, tổng hợp đơn hàng, chia Train/Test theo thời gian và tính KPI"},
            {"Nhóm công nghệ": "Học máy & Tiền xử lý", "Công cụ": "Scikit-learn, Joblib", "Vai trò": "Pipeline ColumnTransformer, Linear Regression, Decision Tree, Random Forest, lưu/nạp .pkl"},
            {"Nhóm công nghệ": "Trực quan hóa", "Công cụ": "Matplotlib, Seaborn", "Vai trò": "Vẽ biểu đồ phân phối, tương quan, so sánh hiệu năng và Feature Importance"},
        ]
    )
    st.dataframe(tech_df, width="stretch", hide_index=True)

    render_section_title("4. Thành viên thực hiện")
    st.info(
        "Thông tin tên thành viên, MSSV và giảng viên hướng dẫn hiện chưa được cung cấp trong các file tài nguyên đồ án. "
        "Bạn có thể cập nhật trực tiếp tại biến `PROJECT_INFO` trong file `streamlit_app/src/config.py`."
    )
    members_df = pd.DataFrame(
        [
            {
                "Họ và tên": m["name"],
                "Mã số sinh viên": m["student_id"],
                "Vai trò trong đồ án": m["role"],
            }
            for m in PROJECT_INFO["team_members"]
        ]
    )
    st.dataframe(members_df, width="stretch", hide_index=True)
    st.caption(f"Giảng viên hướng dẫn: {PROJECT_INFO['instructor']}")

    render_section_title("5. Ghi chú kỹ thuật về tài nguyên hiện tại")
    st.markdown(
        """
        - **Tính toàn vẹn mô hình:** Các file `.pkl` trong `models/` được giữ nguyên từ quá trình huấn luyện trong `du_bao_do_tre.ipynb` và không huấn luyện lại khi chạy ứng dụng.
        - **Khôi phục bước tiền xử lý:** Vì 3 file `.pkl` chỉ lưu bộ ước lượng lõi (34 đặc trưng sau One-Hot) mà chưa kèm `ColumnTransformer`, ứng dụng tái dựng lại chính xác hàm `make_preprocess()` fit trên 80% tập Train từ `delivery_clean.csv` để đảm bảo kết quả dự đoán khớp hoàn toàn với notebook gốc.
        """
    )
