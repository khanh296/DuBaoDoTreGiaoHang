"""Ứng dụng Streamlit: Ứng dụng thuật toán học máy trong dự báo độ trễ giao hàng."""

import streamlit as st

from pages_ui.page_about import render_about_page
from pages_ui.page_dashboard import render_dashboard_page
from pages_ui.page_exploration import render_exploration_page
from pages_ui.page_models import render_models_page
from pages_ui.page_prediction import render_prediction_page
from src.data_loader import DatasetLoadError, load_delivery_data
from src.styles import inject_custom_css, inject_dom_translate_guard

MAIN_PAGES = [
    ("Dashboard (Tổng quan)", "📊  Dashboard (Tổng quan)"),
    ("Data Exploration (Khám phá dữ liệu)", "🔎  Data Exploration (Khám phá dữ liệu)"),
    ("Machine Learning Models (Mô hình học máy)", "🤖  Machine Learning Models (Mô hình học máy)"),
    ("Delivery Prediction (Dự đoán độ trễ)", "🚚  Delivery Prediction (Dự đoán độ trễ)"),
]

ABOUT_PAGE = "About (Giới thiệu)"
ABOUT_LABEL = "ℹ️  About (Giới thiệu)"


def _set_active_page(page_name: str) -> None:
    """Cập nhật trang đang hiển thị trong st.session_state để chuyển trang tức thì."""
    st.session_state["active_page"] = page_name


def _render_sidebar_navigation() -> str:
    """Hiển thị Sidebar tối giản: mục thu gọn Điều hướng trang (4 trang chính) + nút About độc lập."""
    if "active_page" not in st.session_state:
        st.session_state["active_page"] = MAIN_PAGES[0][0]

    active_page = st.session_state["active_page"]

    with st.sidebar:
        with st.expander("Điều hướng trang", expanded=True):
            for page_id, page_label in MAIN_PAGES:
                is_active = active_page == page_id
                st.button(
                    page_label,
                    key=f"nav_btn_{page_id}",
                    type="primary" if is_active else "secondary",
                    on_click=_set_active_page,
                    args=(page_id,),
                    width="stretch",
                )

        st.markdown('<div class="sidebar-about-divider"></div>', unsafe_allow_html=True)
        st.markdown('<div class="sidebar-section-label">Thông tin</div>', unsafe_allow_html=True)

        st.button(
            ABOUT_LABEL,
            key="nav_btn_about",
            type="primary" if active_page == ABOUT_PAGE else "secondary",
            on_click=_set_active_page,
            args=(ABOUT_PAGE,),
            width="stretch",
        )

    return st.session_state["active_page"]


def main() -> None:
    """Khởi tạo cấu hình trang, Sidebar điều hướng hiện đại và định tuyến 5 trang."""
    st.set_page_config(
        page_title="Dự báo độ trễ giao hàng",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_custom_css()
    inject_dom_translate_guard()

    selected_page = _render_sidebar_navigation()

    if selected_page == ABOUT_PAGE:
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
