"""Ứng dụng Streamlit: Ứng dụng thuật toán học máy trong dự báo độ trễ giao hàng."""

import streamlit as st

from pages_ui.page_about import render_about_page
from pages_ui.page_dashboard import render_dashboard_page
from pages_ui.page_exploration import render_exploration_page
from pages_ui.page_models import render_models_page
from pages_ui.page_prediction import render_prediction_page
from src.config import PROJECT_INFO
from src.data_loader import DatasetLoadError, load_delivery_data
from src.styles import inject_custom_css

PAGES = [
    "Dashboard (Tổng quan)",
    "Data Exploration (Khám phá dữ liệu)",
    "Machine Learning Models (Mô hình học máy)",
    "Delivery Prediction (Dự đoán độ trễ)",
    "About (Giới thiệu)",
]


def main() -> None:
    """Khởi tạo cấu hình trang, Sidebar điều hướng 5 trang và xử lý lỗi tải tài nguyên."""
    st.set_page_config(
        page_title="Dự báo độ trễ giao hàng",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_custom_css()

    with st.sidebar:
        st.markdown(
            f"""
            <div class="sidebar-brand">
                <div class="sidebar-brand-title">Dự báo độ trễ giao hàng</div>
                <div class="sidebar-brand-sub">{PROJECT_INFO['course']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        selected_page = st.radio(
            "Điều hướng trang",
            options=PAGES,
            index=0,
        )
        st.markdown("---")
        st.caption(
            "Dữ liệu: Olist Brazil (96,470 đơn)\n\n"
            "Mô hình: Linear Regression, Decision Tree, Random Forest"
        )

    if selected_page == "About (Giới thiệu)":
        render_about_page()
        return

    try:
        df = load_delivery_data()
    except DatasetLoadError as exc:
        st.error(f"Không thể khởi chạy dữ liệu ứng dụng: {exc}")
        st.info(
            "Hãy đảm bảo file `data/processed/delivery_clean.csv` tồn tại và chứa đầy đủ 11 cột hợp lệ."
        )
        return

    if selected_page == "Dashboard (Tổng quan)":
        render_dashboard_page(df)
    elif selected_page == "Data Exploration (Khám phá dữ liệu)":
        render_exploration_page(df)
    elif selected_page == "Machine Learning Models (Mô hình học máy)":
        render_models_page(df)
    elif selected_page == "Delivery Prediction (Dự đoán độ trễ)":
        render_prediction_page(df)


if __name__ == "__main__":
    main()
