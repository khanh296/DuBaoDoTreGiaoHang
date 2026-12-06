"""Trang 2: Data Exploration — Bảng dữ liệu, thống kê, phân phối và tương quan."""

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.charts import (
    plot_correlation_heatmap,
    plot_delay_distribution,
    plot_monthly_delay,
    plot_scatter_relationship,
    plot_time_patterns,
    plot_top_states_delay,
)
from src.config import COLUMN_DESCRIPTIONS, FEATURE_DESCRIPTIONS, NUMERIC_FEATURES
from src.data_loader import compute_kpis
from src.styles import (
    render_metric_card,
    render_page_header,
    render_section_title,
)


def render_exploration_page(df: pd.DataFrame) -> None:
    """Hiển thị Trang 2: Khám phá dữ liệu với bộ lọc, bảng, thống kê và biểu đồ."""
    render_page_header(
        "Khám phá và phân tích dữ liệu (EDA)",
        "Trực quan hóa bảng dữ liệu sạch, thống kê mô tả, phân phối độ trễ và mối quan hệ giữa các trường",
    )

    with st.expander("Bộ lọc dữ liệu khám phá", expanded=True):
        fcol1, fcol2, fcol3, fcol4 = st.columns(4)
        with fcol1:
            status_filter = st.selectbox(
                "Trạng thái giao hàng",
                ["Tất cả đơn hàng", "Chỉ đơn giao trễ (> 0 ngày)", "Chỉ đơn đúng hạn (0 ngày)"],
            )
        with fcol2:
            all_months = sorted(df["purchase_month"].unique().tolist())
            selected_months = st.multiselect(
                "Tháng đặt hàng",
                options=all_months,
                default=[],
                placeholder="Tất cả các tháng (1–12)",
            )
        with fcol3:
            all_states = sorted(df["customer_state"].unique().tolist())
            selected_states = st.multiselect(
                "Bang khách hàng",
                options=all_states,
                default=[],
                placeholder="Tất cả 27 bang",
            )
        with fcol4:
            min_est = int(df["estimated_days"].min())
            max_est = int(df["estimated_days"].max())
            est_range = st.slider(
                "Thời gian dự kiến giao (ngày)",
                min_value=min_est,
                max_value=max_est,
                value=(min_est, max_est),
            )

    filtered_df = df[
        (df["estimated_days"] >= est_range[0]) & (df["estimated_days"] <= est_range[1])
    ]
    if status_filter == "Chỉ đơn giao trễ (> 0 ngày)":
        filtered_df = filtered_df[filtered_df["delay_days"] > 0]
    elif status_filter == "Chỉ đơn đúng hạn (0 ngày)":
        filtered_df = filtered_df[filtered_df["delay_days"] == 0]

    if selected_months:
        filtered_df = filtered_df[filtered_df["purchase_month"].isin(selected_months)]
    if selected_states:
        filtered_df = filtered_df[filtered_df["customer_state"].isin(selected_states)]

    if filtered_df.empty:
        st.warning("Không có đơn hàng nào thỏa mãn điều kiện lọc hiện tại. Vui lòng nới lỏng bộ lọc.")
        return

    kpis = compute_kpis(filtered_df)
    m1, m2, m3, m4 = st.columns(4, gap="medium")
    with m1:
        render_metric_card("Số đơn theo bộ lọc", f"{kpis['total_orders']:,}", "Bản ghi phù hợp", "accent-dark", icon="filter")
    with m2:
        render_metric_card("Tỷ lệ giao trễ", f"{kpis['late_rate_pct']:.2f}%", f"{kpis['late_orders']:,} đơn trễ", "accent-amber", icon="late_rate")
    with m3:
        render_metric_card("Độ trễ trung bình", f"{kpis['mean_delay_all']:.2f} ngày", "Tính trên tập đang lọc", "accent-teal", icon="avg_all")
    with m4:
        render_metric_card(
            "Độ trễ TB (nhóm trễ)",
            f"{kpis['mean_delay_late']:.2f} ngày",
            f"Trung vị: {kpis['median_delay_late']:.0f} ngày",
            "accent-slate",
            icon="avg_late",
        )

    st.markdown("<div style='height: 0.7rem;'></div>", unsafe_allow_html=True)

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "Bảng dữ liệu",
            "Thống kê các trường",
            "Phân phối độ trễ",
            "Mối quan hệ giữa các biến",
        ]
    )

    with tab1:
        render_section_title("Dữ liệu đơn hàng đã làm sạch (delivery_clean.csv)")
        n_rows = st.slider("Số dòng hiển thị xem trước", min_value=10, max_value=200, value=50, step=10)
        st.dataframe(filtered_df.head(n_rows), width="stretch", hide_index=True)

        render_section_title("Mô tả cấu trúc 11 cột dữ liệu")
        schema_rows = [
            {
                "Tên cột": col,
                "Kiểu dữ liệu": str(filtered_df[col].dtype),
                "Giá trị thiếu": int(filtered_df[col].isna().sum()),
                "Ý nghĩa": COLUMN_DESCRIPTIONS.get(col, ""),
            }
            for col in filtered_df.columns
        ]
        st.dataframe(pd.DataFrame(schema_rows), width="stretch", hide_index=True)

    with tab2:
        render_section_title("Thống kê mô tả các trường dữ liệu số")
        desc_cols = NUMERIC_FEATURES + ["delay_days"]
        desc_df = filtered_df[desc_cols].describe().T.reset_index().rename(columns={"index": "Trường dữ liệu"})
        st.dataframe(desc_df.round(3), width="stretch", hide_index=True)

        render_section_title("Thống kê theo Bang khách hàng (customer_state)")
        state_summary = (
            filtered_df.assign(is_late=(filtered_df["delay_days"] > 0).astype(int))
            .groupby("customer_state", as_index=False)
            .agg(
                So_don=("order_id", "count"),
                So_don_tre=("is_late", "sum"),
                Ty_le_tre_pct=("is_late", lambda s: s.mean() * 100.0),
                Do_tre_TB_ngay=("delay_days", "mean"),
                Phi_ship_TB=("freight_value", "mean"),
                Gia_tri_TB=("total_price", "mean"),
            )
            .sort_values("So_don", ascending=False)
        )
        state_summary.columns = [
            "Bang",
            "Số đơn",
            "Số đơn trễ",
            "Tỷ lệ trễ (%)",
            "Độ trễ TB (ngày)",
            "Phí ship TB (BRL)",
            "Giá trị đơn TB (BRL)",
        ]
        st.dataframe(state_summary.round(2), width="stretch", hide_index=True)

    with tab3:
        render_section_title("Phân phối thời gian giao hàng trễ và xu hướng theo thời gian")
        max_cap = st.slider(
            "Ngưỡng gom nhóm hiển thị số ngày trễ tối đa trên biểu đồ",
            min_value=15,
            max_value=60,
            value=30,
            step=5,
        )
        pcol1, pcol2 = st.columns(2)
        with pcol1:
            fig_hist = plot_delay_distribution(filtered_df, max_cap=max_cap)
            st.pyplot(fig_hist, width="stretch")
            plt.close(fig_hist)
        with pcol2:
            fig_mon = plot_monthly_delay(filtered_df)
            st.pyplot(fig_mon, width="stretch")
            plt.close(fig_mon)

        fig_time = plot_time_patterns(filtered_df)
        st.pyplot(fig_time, width="stretch")
        plt.close(fig_time)

    with tab4:
        render_section_title("Ma trận tương quan và phân tích quan hệ giữa các trường")
        rcol1, rcol2 = st.columns(2)
        with rcol1:
            fig_corr = plot_correlation_heatmap(filtered_df)
            st.pyplot(fig_corr, width="stretch")
            plt.close(fig_corr)

        with rcol2:
            scatter_feature = st.selectbox(
                "Chọn trường dữ liệu để khảo sát tương quan với delay_days",
                options=NUMERIC_FEATURES,
                index=NUMERIC_FEATURES.index("freight_value"),
                format_func=lambda col: f"{col} — {FEATURE_DESCRIPTIONS[col]}",
            )
            fig_scat = plot_scatter_relationship(
                filtered_df,
                x_col=scatter_feature,
                x_label=FEATURE_DESCRIPTIONS[scatter_feature],
            )
            st.pyplot(fig_scat, width="stretch")
            plt.close(fig_scat)

        fig_states = plot_top_states_delay(filtered_df, min_orders=50, top_n=10)
        st.pyplot(fig_states, width="stretch")
        plt.close(fig_states)
