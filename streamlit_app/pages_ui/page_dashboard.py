"""Trang 1: Dashboard — Tổng quan đề tài và các chỉ số thống kê quan trọng."""

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.charts import (
    plot_monthly_delay,
    plot_ontime_vs_late,
    plot_top_states_delay,
)
from src.data_loader import compute_kpis
from src.styles import (
    render_metric_card,
    render_page_header,
    render_section_title,
)


def render_dashboard_page(df: pd.DataFrame) -> None:
    """Hiển thị Trang 1: Tổng quan đề tài, 4 thẻ KPI hiện đại có icon và biểu đồ thống kê thoáng mắt."""
    render_page_header(
        "Tổng quan dự báo độ trễ giao hàng",
        "Đề tài: Ứng dụng thuật toán học máy trong dự báo độ trễ giao hàng (Bộ dữ liệu Olist Brazil)",
    )

    st.markdown(
        """
        <div class="info-box">
            <strong>Giới thiệu đề tài:</strong> Giao hàng đúng hẹn là yếu tố then chốt quyết định trải nghiệm khách hàng
            và hiệu quả vận hành trong thương mại điện tử. Đồ án sử dụng tập dữ liệu thực tế từ sàn thương mại điện tử
            <strong>Olist (Brazil)</strong> giai đoạn <strong>09/2016 – 08/2018</strong> gồm <strong>96,470 đơn hàng</strong> đã giao thành công,
            qua đó phân tích các yếu tố ảnh hưởng đến độ trễ và xây dựng 3 mô hình hồi quy (Linear Regression, Decision Tree,
            Random Forest) để dự báo số ngày giao trễ (<code>delay_days</code>).
        </div>
        """,
        unsafe_allow_html=True,
    )

    kpis = compute_kpis(df)
    col1, col2, col3, col4 = st.columns(4, gap="medium")
    with col1:
        render_metric_card(
            "Tổng số đơn hàng",
            f"{kpis['total_orders']:,}",
            f"Đúng hạn: {kpis['ontime_orders']:,} | Trễ: {kpis['late_orders']:,}",
            accent="accent-dark",
            icon="orders",
        )
    with col2:
        render_metric_card(
            "Tỷ lệ đơn giao trễ",
            f"{kpis['late_rate_pct']:.2f}%",
            f"Tỷ lệ đúng hạn đạt {100 - kpis['late_rate_pct']:.2f}%",
            accent="accent-amber",
            icon="late_rate",
        )
    with col3:
        render_metric_card(
            "Độ trễ TB (toàn tập)",
            f"{kpis['mean_delay_all']:.2f} ngày",
            f"Dự kiến TB: {kpis['mean_estimated_days']:.2f} ngày",
            accent="accent-teal",
            icon="avg_all",
        )
    with col4:
        render_metric_card(
            "Độ trễ TB (nhóm đơn trễ)",
            f"{kpis['mean_delay_late']:.2f} ngày",
            f"Trung vị: {kpis['median_delay_late']:.0f} ngày | Tối đa: {kpis['max_delay']:.0f} ngày",
            accent="accent-slate",
            icon="avg_late",
        )

    st.markdown('<div class="chart-spacer"></div>', unsafe_allow_html=True)
    render_section_title("Biểu đồ thống kê tổng quan")

    chart_col1, chart_col2 = st.columns(2, gap="large")
    with chart_col1:
        with st.container(border=True):
            fig1 = plot_ontime_vs_late(df)
            st.pyplot(fig1, width="stretch")
            plt.close(fig1)

    with chart_col2:
        with st.container(border=True):
            fig2 = plot_monthly_delay(df)
            st.pyplot(fig2, width="stretch")
            plt.close(fig2)

    st.markdown('<div class="chart-spacer"></div>', unsafe_allow_html=True)

    chart_col3, info_col = st.columns([1.35, 1.0], gap="large")
    with chart_col3:
        with st.container(border=True):
            fig3 = plot_top_states_delay(df, min_orders=100, top_n=10)
            st.pyplot(fig3, width="stretch")
            plt.close(fig3)

    with info_col:
        st.markdown(
            """
            <div class="info-box" style="margin-bottom: 0; padding: 1.35rem 1.5rem;">
                <strong>Điểm nhấn nổi bật từ dữ liệu thực tế:</strong>
                <ul style="margin-top: 0.6rem; margin-bottom: 1rem; padding-left: 1.25rem; line-height: 1.65;">
                    <li style="margin-bottom: 0.45rem;"><strong>Mất cân bằng dữ liệu:</strong> 93.23% đơn giao đúng hạn (<code>delay_days = 0</code>), chỉ 6.77% đơn giao trễ.</li>
                    <li style="margin-bottom: 0.45rem;"><strong>Tính mùa vụ rõ rệt:</strong> Độ trễ tăng vọt vào tháng 2 (1.54 ngày), tháng 3 (1.70 ngày) và tháng 11 Black Friday (1.39 ngày).</li>
                    <li><strong>Chênh lệch khu vực:</strong> Các bang xa trung tâm Đông Nam như AL, MA, SE, CE hoặc bang có lượng đơn lớn như RJ ghi nhận độ trễ trung bình cao hơn hẳn mức toàn quốc.</li>
                </ul>
                <strong>Quy trình thực hiện đồ án:</strong>
                <ol style="margin-top: 0.55rem; margin-bottom: 0; padding-left: 1.25rem; line-height: 1.65;">
                    <li style="margin-bottom: 0.3rem;">Làm sạch &amp; tổng hợp dữ liệu Olist (<code>delivery_clean.csv</code>).</li>
                    <li style="margin-bottom: 0.3rem;">Phân tích khám phá (EDA) tìm các yếu tố ảnh hưởng.</li>
                    <li style="margin-bottom: 0.3rem;">Chia Train/Test 80/20 theo thời gian và huấn luyện 3 mô hình.</li>
                    <li>Đánh giá, giải thích đặc trưng và triển khai dự đoán trên Streamlit.</li>
                </ol>
            </div>
            """,
            unsafe_allow_html=True,
        )
