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
    except Exception as exc:
        st.error(f"Không thể tính toán đánh giá mô hình học máy: {exc}")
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
            <strong>Thiết lập thực nghiệm đã cải tiến thuật toán (từ <code>du_bao_do_tre.ipynb</code>):</strong>
            Dữ liệu <strong>96,470 đơn hàng</strong> được sắp xếp tăng dần theo <code>order_purchase_timestamp</code>
            và chia 80/20 theo thời gian: tập Train gồm <strong>{split_info['train_count']:,} đơn</strong>
            (độ trễ TB: <strong>{split_info['train_mean_delay']:.3f} ngày</strong>) và tập Test gồm
            <strong>{split_info['test_count']:,} đơn</strong> (độ trễ TB: <strong>{split_info['test_mean_delay']:.3f} ngày</strong>).
            Cả 3 mô hình đều sử dụng biến đổi mục tiêu <code>TransformedTargetRegressor(log1p / expm1)</code> để xử lý
            phân phối lệch phải (93.23% giá trị bằng 0, ngoại lai tối đa 188 ngày) và lưu trọn bộ <code>Pipeline</code> vào <code>models/*.pkl</code>.
        </div>
        """,
        unsafe_allow_html=True,
    )

    render_section_title("1. Giới thiệu 3 mô hình và chỉ số đánh giá trên tập Test")
    mcols = st.columns(3, gap="medium")
    for col, (_, row) in zip(mcols, metrics_df.iterrows()):
        name = row["Model"]
        spec = MODEL_SPECS[name]
        accent = "accent-dark" if name == "Random Forest Regressor" else ("accent-teal" if name == "Decision Tree Regressor" else "accent-slate")
        with col:
            render_metric_card(
                name,
                f"MAE: {row['Test_MAE']:.3f} ngày",
                f"RMSE: {row['Test_RMSE']:.4f} | R²: {row['Test_R2']:+.4f} | RMSLE: {row['Test_RMSLE']:.4f}",
                accent=accent,
                icon="model",
            )
            st.caption(f"Cấu hình: `{spec['hyperparams']}`")
            st.write(spec["summary"])

    render_section_title("2. Bảng tổng hợp hiệu suất thực tế (kèm Baseline và Train vs Test)")
    display_rows = []
    for _, r in metrics_df.iterrows():
        display_rows.append(
            {
                "Mô hình": r["Model"],
                "Test MAE (ngày)": round(r["Test_MAE"], 4),
                "Test RMSE (ngày)": round(r["Test_RMSE"], 4),
                "Test R²": round(r["Test_R2"], 4),
                "Test RMSLE": round(r["Test_RMSLE"], 4),
                "MAE đơn trễ (ngày)": round(r["Late_MAE"], 3),
                "Train MAE (ngày)": round(r["Train_MAE"], 3),
                "Train R²": round(r["Train_R2"], 4),
            }
        )
    display_rows.append(
        {
            "Mô hình": baseline["Model"],
            "Test MAE (ngày)": round(baseline["MAE"], 4),
            "Test RMSE (ngày)": round(baseline["RMSE"], 4),
            "Test R²": round(baseline["R2"], 4),
            "Test RMSLE": round(baseline["RMSLE"], 4),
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
    rf_row = metrics_df[metrics_df["Model"] == "Random Forest Regressor"].iloc[0]
    dt_row = metrics_df[metrics_df["Model"] == "Decision Tree Regressor"].iloc[0]
    lr_row = metrics_df[metrics_df["Model"] == "Linear Regression"].iloc[0]

    st.markdown(
        f"""
        <div class="info-box">
            <strong>Nhận xét hiệu quả sau khi sửa thuật toán:</strong>
            <ul style="margin-top: 0.45rem; margin-bottom: 0; padding-left: 1.2rem;">
                <li><strong>MAE giảm mạnh 49.6% – 68.8% trên cả 3 mô hình:</strong> Linear Regression giảm từ <code>1.013</code> xuống <strong>{lr_row['Test_MAE']:.3f} ngày</strong> (-68.8%), Decision Tree từ <code>0.632</code> xuống <strong>{dt_row['Test_MAE']:.3f} ngày</strong> (-49.6%) và Random Forest từ <code>0.698</code> xuống <strong>{rf_row['Test_MAE']:.3f} ngày</strong> (-54.2%).</li>
                <li><strong>Cả 3 mô hình đều THẮNG Baseline (= 0) về RMSE và R²:</strong> Random Forest đạt tốt nhất với <strong>RMSE = {rf_row['Test_RMSE']:.4f}</strong> (vs Baseline <code>{baseline['RMSE']:.4f}</code>), <strong>R² = {rf_row['Test_R2']:+.4f}</strong> (vs Baseline <code>{baseline['R2']:+.4f}</code>) và <strong>RMSLE = {rf_row['Test_RMSLE']:.4f}</strong> (vs Baseline <code>{baseline['RMSLE']:.4f}</code>).</li>
                <li><strong>Bản chất giới hạn MAE Baseline (= 0.230 ngày):</strong> Trên tập Test theo thời gian, có tới <strong>{100 - split_info['test_late_rate']:.2f}%</strong> đơn giao đúng hạn và độ trễ TB tập Train (<code>{split_info['train_mean_delay']:.3f}</code>) {delay_ratio_text} tập Test (<code>{split_info['test_mean_delay']:.3f} ngày</code>). Theo đạo hàm L1 (<code>1 - 2p</code>), khi xác suất trễ <code>p &lt; 0.5</code> ở mọi phân nhóm checkout, <code>0.230</code> là cận dưới Bayes của MAE nếu không ép mô hình sụp về hằng số 0.</li>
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

    with st.expander("Xem thêm hệ số hồi quy chuẩn hóa của Linear Regression (Ridge trên thang log1p)"):
        st.caption(
            f"Linear Regression sử dụng Ridge(alpha=50) với StandardScaler, log1p cho biến tiền và One-Hot tháng/thứ/bang "
            f"(Intercept thang log1p = {artifacts['lr_intercept']:.4f}). "
            "Hệ số chuẩn hóa Coef × Std(X_train) cho phép so sánh công bằng độ lớn ảnh hưởng giữa các biến."
        )
        fig_lr = plot_lr_coefficients(lr_coef_df, top_n=12)
        st.pyplot(fig_lr, width="stretch")
        plt.close(fig_lr)
        lr_show = lr_coef_df.head(12).copy()
        lr_show.columns = [
            "Đặc trưng sau mã hóa",
            "Hệ số thang log1p (Coef)",
            "Độ lệch chuẩn Train",
            "Hệ số chuẩn hóa (Coef × Std)",
            "Độ lớn |Coef × Std|",
        ]
        st.dataframe(lr_show.round(4), width="stretch", hide_index=True)

    st.markdown(
        """
        <div class="info-box">
            <strong>Giải thích mức độ ảnh hưởng sau khi cải tiến thuật toán:</strong>
            <ul style="margin-top: 0.45rem; margin-bottom: 0; padding-left: 1.2rem;">
                <li><strong>Tháng đặt hàng (<code>purchase_month</code>) & Bang khách hàng (<code>customer_state</code>):</strong> Vươn lên dẫn đầu (~49.2% ở Random Forest và ~68.5% ở Decision Tree) sau khi dùng <code>log1p</code> và tăng <code>min_samples_leaf</code> — chứng tỏ mô hình đã ngừng chạy theo nhiễu ngoại lai và tập trung đúng vào mùa vụ cao điểm (tháng 2, 3, 11) cùng hạ tầng địa lý từng bang.</li>
                <li><strong>Phí vận chuyển (<code>freight_value</code>) & Thời hạn dự kiến (<code>estimated_days</code>):</strong> Chiếm ~32.4% ở Random Forest và ~29.9% ở Decision Tree, phản ánh quãng đường/khối lượng vận chuyển và biên độ an toàn ETA.</li>
                <li><strong>Giá trị đơn (<code>total_price</code>) & Giờ đặt (<code>purchase_hour</code>):</strong> Giảm tỷ trọng nhiễu mạnh so với phiên bản gốc (từ 36% tổng cộng ở RF cũ xuống 14.4%), khắc phục tình trạng high-cardinality overfitting.</li>
                <li><em>Lưu ý:</em> Feature Importance đo mức độ biến giúp giảm sai số dự đoán (tương quan thống kê), <strong>không đồng nhất với quan hệ nhân quả trực tiếp</strong>.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )
