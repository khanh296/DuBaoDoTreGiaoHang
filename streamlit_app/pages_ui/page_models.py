"""Trang 3: Machine Learning Models — Đánh giá 3 mô hình và phân tích Feature Importance."""

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.charts import (
    plot_feature_importance_comparison,
    plot_lr_coefficients,
    plot_model_metrics_comparison,
    plot_rf_top_states_importance,
    plot_train_vs_test_and_late,
)
from src.config import MODEL_SPECS
from src.model_service import ModelLoadError, compute_model_artifacts
from src.styles import (
    render_metric_card,
    render_page_header,
    render_section_title,
)


def render_models_page(df: pd.DataFrame) -> None:
    """Hiển thị Trang 3: Giới thiệu 3 mô hình, MAE/RMSE/R², biểu đồ so sánh và Feature Importance."""
    render_page_header(
        "Mô hình học máy và đánh giá hiệu năng",
        "Đánh giá trực tiếp từ 3 mô hình đã huấn luyện (.pkl) trên tập kiểm tra 20% cuối theo thời gian",
    )

    try:
        artifacts = compute_model_artifacts(df)
    except ModelLoadError as exc:
        st.error(f"Lỗi nạp mô hình học máy: {exc}")
        return

    metrics_df = artifacts["metrics_df"]
    baseline = artifacts["baseline"]
    split_info = artifacts["split_info"]
    fi_df = artifacts["feature_importance_df"]
    rf_state_df = artifacts["rf_state_df"]
    lr_coef_df = artifacts["lr_coef_df"]

    st.markdown(
        f"""
        <div class="info-box">
            <strong>Thiết lập thực nghiệm thực tế (giữ nguyên từ notebook huấn luyện):</strong>
            Dữ liệu <strong>96,470 đơn hàng</strong> được sắp xếp tăng dần theo <code>order_purchase_timestamp</code>
            và chia 80/20 theo thời gian: tập Train gồm <strong>{split_info['train_count']:,} đơn</strong>
            (độ trễ TB: <strong>{split_info['train_mean_delay']:.3f} ngày</strong>) và tập Test gồm
            <strong>{split_info['test_count']:,} đơn</strong> (độ trễ TB: <strong>{split_info['test_mean_delay']:.3f} ngày</strong>).
            Tất cả 8 trường đầu vào đi qua <code>ColumnTransformer</code> (SimpleImputer + OneHotEncoder cho 27 bang)
            tạo thành <strong>34 đặc trưng</strong>; giá trị dự đoán được cắt ngưỡng không âm <code>max(0, y_pred)</code>.
        </div>
        """,
        unsafe_allow_html=True,
    )

    render_section_title("1. Giới thiệu 3 mô hình và chỉ số đánh giá trên tập Test")
    mcols = st.columns(3)
    for col, (_, row) in zip(mcols, metrics_df.iterrows()):
        name = row["Model"]
        spec = MODEL_SPECS[name]
        accent = "accent-dark" if name == "Decision Tree Regressor" else ("" if name == "Random Forest Regressor" else "accent-slate")
        with col:
            render_metric_card(
                name,
                f"MAE: {row['Test_MAE']:.3f} ngày",
                f"RMSE: {row['Test_RMSE']:.3f} | R²: {row['Test_R2']:.3f} | MAE đơn trễ: {row['Late_MAE']:.3f}",
                accent=accent,
            )
            st.caption(f"Cấu hình: `{spec['hyperparams']}`")
            st.write(spec["summary"])

    render_section_title("2. Bảng tổng hợp hiệu suất thực tế (kèm Baseline và Train vs Test)")
    display_rows = []
    for _, r in metrics_df.iterrows():
        display_rows.append(
            {
                "Mô hình": r["Model"],
                "Test MAE (ngày)": round(r["Test_MAE"], 3),
                "Test RMSE (ngày)": round(r["Test_RMSE"], 3),
                "Test R²": round(r["Test_R2"], 3),
                "Test MSE (ngày²)": round(r["Test_MSE"], 3),
                "MAE đơn trễ (ngày)": round(r["Late_MAE"], 3),
                "Train MAE (ngày)": round(r["Train_MAE"], 3),
                "Train R²": round(r["Train_R2"], 3),
            }
        )
    display_rows.append(
        {
            "Mô hình": baseline["Model"],
            "Test MAE (ngày)": round(baseline["MAE"], 3),
            "Test RMSE (ngày)": round(baseline["RMSE"], 3),
            "Test R²": round(baseline["R2"], 3),
            "Test MSE (ngày²)": round(baseline["MSE"], 3),
            "MAE đơn trễ (ngày)": None,
            "Train MAE (ngày)": None,
            "Train R²": None,
        }
    )
    st.dataframe(pd.DataFrame(display_rows), width="stretch", hide_index=True)

    render_section_title("3. Biểu đồ so sánh hiệu suất 3 mô hình")
    fig_cmp = plot_model_metrics_comparison(metrics_df, baseline)
    st.pyplot(fig_cmp, width="stretch")
    plt.close(fig_cmp)

    fig_diag = plot_train_vs_test_and_late(metrics_df)
    st.pyplot(fig_diag, width="stretch")
    plt.close(fig_diag)

    delay_ratio_text = (
        f"cao gấp {split_info['train_mean_delay'] / split_info['test_mean_delay']:.2f} lần"
        if split_info["test_mean_delay"] > 0
        else "cao hơn đáng kể so với"
    )

    st.markdown(
        f"""
        <div class="info-box">
            <strong>Nhận xét khách quan từ số liệu thực tế:</strong>
            <ul style="margin-top: 0.45rem; margin-bottom: 0; padding-left: 1.2rem;">
                <li><strong>Decision Tree Regressor</strong> đạt hiệu quả tốt nhất trong 3 mô hình trên tập Test với <strong>MAE = 0.632 ngày</strong> (giảm 37.6% so với Linear Regression), <strong>RMSE = 2.099 ngày</strong> và <strong>R² = -0.071</strong>.</li>
                <li><strong>Tại sao Random Forest có MAE toàn tập cao hơn nhẹ so với Decision Tree?</strong> Random Forest cho phép cây sâu hơn (<code>max_depth=12, min_samples_leaf=5</code>) so với Decision Tree (<code>max_depth=8, min_samples_leaf=10</code>) nên bám sâu hơn vào các đơn trễ lớn trong tập Train; bù lại, Random Forest ổn định hơn và đạt MAE trên riêng nhóm đơn trễ tốt hơn (<code>5.993</code> so với <code>6.142 ngày</code>).</li>
                <li><strong>Lý do R² âm và thua Baseline dự đoán 0:</strong> Tập dữ liệu mất cân bằng mạnh (93.23% đơn đúng hạn) và có <em>dịch chuyển phân phối theo thời gian</em> (độ trễ TB tập Train <code>{split_info['train_mean_delay']:.3f}</code> {delay_ratio_text} tập Test <code>{split_info['test_mean_delay']:.3f} ngày</code>), đồng thời bộ 8 thuộc tính chưa có khoảng cách người bán–người mua hay khối lượng kiện hàng.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

    render_section_title("4. Phân tích mức độ ảnh hưởng của các trường dữ liệu (Feature Importance)")
    fi_col1, fi_col2 = st.columns([1.3, 1.0])
    with fi_col1:
        fig_fi = plot_feature_importance_comparison(fi_df)
        st.pyplot(fig_fi, width="stretch")
        plt.close(fig_fi)
    with fi_col2:
        fig_states = plot_rf_top_states_importance(rf_state_df, top_n=10)
        st.pyplot(fig_states, width="stretch")
        plt.close(fig_states)

    fi_table = fi_df.copy()
    fi_table.columns = [
        "Trường dữ liệu",
        "Mô tả",
        "Decision Tree (%)",
        "Random Forest (%)",
        "Trung bình DT & RF (%)",
    ]
    st.dataframe(fi_table.round(2), width="stretch", hide_index=True)

    with st.expander("Xem thêm hệ số hồi quy chuẩn hóa của Linear Regression (Coef × Std)"):
        st.caption(
            f"Linear Regression sử dụng biến số chưa chuẩn hóa (Intercept = {artifacts['lr_intercept']:.4f} ngày). "
            "Hệ số chuẩn hóa Coef × Std(X_train) cho phép so sánh công bằng độ lớn ảnh hưởng giữa các biến khác đơn vị."
        )
        fig_lr = plot_lr_coefficients(lr_coef_df, top_n=12)
        st.pyplot(fig_lr, width="stretch")
        plt.close(fig_lr)
        lr_show = lr_coef_df.head(12).copy()
        lr_show.columns = [
            "Đặc trưng sau mã hóa",
            "Hệ số gốc (Coef)",
            "Độ lệch chuẩn Train",
            "Hệ số chuẩn hóa (Coef × Std)",
            "Độ lớn |Coef × Std|",
        ]
        st.dataframe(lr_show.round(4), width="stretch", hide_index=True)

    st.markdown(
        """
        <div class="info-box">
            <strong>Giải thích mức độ ảnh hưởng và lưu ý phương pháp luận:</strong>
            <ul style="margin-top: 0.45rem; margin-bottom: 0; padding-left: 1.2rem;">
                <li><strong>Phí vận chuyển (<code>freight_value</code>) & Giá trị đơn (<code>total_price</code>):</strong> Chiếm tỷ trọng lớn nhất (~48.3% ở Random Forest và ~36.4% ở Decision Tree) vì phản ánh gián tiếp khoảng cách vận chuyển, khối lượng/kích thước hàng hóa và độ phức tạp đóng gói.</li>
                <li><strong>Thời hạn dự kiến (<code>estimated_days</code>) & Tháng đặt hàng (<code>purchase_month</code>):</strong> Thể hiện biên độ an toàn tuyến vận chuyển và tính mùa vụ cao điểm (tháng 2, 3, 11).</li>
                <li><strong>Bang khách hàng (<code>customer_state</code>):</strong> Đóng góp 18.51% ở Decision Tree và 9.76% ở Random Forest (trong đó riêng bang <code>RJ</code> chiếm 3.10%).</li>
                <li><strong>Số lượng sản phẩm (<code>item_count</code>):</strong> Ảnh hưởng thấp nhất (< 2.1%) do hơn 75% đơn hàng chỉ có đúng 1 sản phẩm.</li>
                <li><em>Lưu ý:</em> Feature Importance đo mức độ biến giúp giảm sai số dự đoán (tương quan thống kê), <strong>không đồng nhất với quan hệ nhân quả trực tiếp</strong>.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )
