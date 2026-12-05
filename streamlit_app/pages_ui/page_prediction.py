"""Trang 4: Delivery Prediction — Dự đoán thời gian giao hàng trễ cho đơn hàng mới."""

import pandas as pd
import streamlit as st

from src.config import BRAZIL_STATES, MODEL_NAMES, MODEL_SPECS, WEEKDAY_LABELS
from src.model_service import ModelLoadError, predict_delay
from src.preprocessing import validate_order_input
from src.styles import (
    render_metric_card,
    render_page_header,
    render_section_title,
)

SAMPLE_PRESETS = {
    "notebook_sample": {
        "estimated_days": 10,
        "purchase_month": 10,
        "purchase_weekday": 2,
        "purchase_hour": 14,
        "customer_state": "SP",
        "item_count": 2,
        "freight_value": 30.0,
        "total_price": 200.0,
    },
    "ontime_sp": {
        "estimated_days": 15,
        "purchase_month": 7,
        "purchase_weekday": 1,
        "purchase_hour": 10,
        "customer_state": "SP",
        "item_count": 1,
        "freight_value": 12.5,
        "total_price": 69.9,
    },
    "high_risk_rj": {
        "estimated_days": 12,
        "purchase_month": 3,
        "purchase_weekday": 4,
        "purchase_hour": 20,
        "customer_state": "RJ",
        "item_count": 2,
        "freight_value": 55.0,
        "total_price": 320.0,
    },
}


def _init_prediction_state() -> None:
    """Khởi tạo giá trị mặc định khớp ví dụ kiểm thử trong du_bao_do_tre.ipynb."""
    defaults = SAMPLE_PRESETS["notebook_sample"]
    for key, val in defaults.items():
        state_key = f"pred_{key}"
        if state_key not in st.session_state:
            st.session_state[state_key] = val


def _apply_preset(preset_name: str) -> None:
    """Cập nhật nhanh bộ giá trị đầu vào theo mẫu có sẵn."""
    for key, val in SAMPLE_PRESETS[preset_name].items():
        st.session_state[f"pred_{key}"] = val


def render_prediction_page(df: pd.DataFrame) -> None:
    """Hiển thị Trang 4: Giao diện nhập thông tin đơn hàng, chọn mô hình và dự đoán."""
    _init_prediction_state()

    render_page_header(
        "Dự đoán độ trễ giao hàng",
        "Nhập thông tin đơn hàng theo đúng 8 đặc trưng đầu vào và sử dụng các mô hình .pkl đã huấn luyện",
    )

    st.markdown("**Chọn nhanh dữ liệu mẫu để thử nghiệm (hoặc tự nhập thông số bên dưới):**")
    pcol1, pcol2, pcol3 = st.columns(3)
    with pcol1:
        st.button(
            "Mẫu chuẩn trong Notebook (SP)",
            on_click=_apply_preset,
            args=("notebook_sample",),
            width="stretch",
        )
    with pcol2:
        st.button(
            "Đơn tháng thấp điểm (SP - T7)",
            on_click=_apply_preset,
            args=("ontime_sp",),
            width="stretch",
        )
    with pcol3:
        st.button(
            "Đơn rủi ro cao (RJ - T3)",
            on_click=_apply_preset,
            args=("high_risk_rj",),
            width="stretch",
        )

    render_section_title("1. Thông tin đơn hàng đầu vào")
    c1, c2 = st.columns(2)
    with c1:
        estimated_days = st.number_input(
            "Thời gian giao hàng dự kiến (ngày)", # [estimated_days]
            min_value=0,
            max_value=365,
            step=1,
            key="pred_estimated_days",
            help="Số ngày dự kiến từ ngày đặt đến ngày hẹn giao (dữ liệu lịch sử: 3–156 ngày).",
        )
        purchase_month = st.selectbox(
            "Tháng đặt hàng", # [purchase_month]
            options=list(range(1, 13)),
            format_func=lambda m: f"Tháng {m}",
            key="pred_purchase_month",
        )
        purchase_weekday = st.selectbox(
            "Thứ đặt hàng trong tuần", # [purchase_weekday]
            options=list(range(0, 7)),
            format_func=lambda d: f"{WEEKDAY_LABELS[d]} (mã {d})",
            key="pred_purchase_weekday",
        )
        purchase_hour = st.number_input(
            "Giờ đặt hàng (0–23)", # [purchase_hour]
            min_value=0,
            max_value=23,
            step=1,
            key="pred_purchase_hour",
        )

    with c2:
        state_options = sorted(BRAZIL_STATES.keys())
        customer_state = st.selectbox(
            "Bang của khách hàng", # [customer_state]
            options=state_options,
            format_func=lambda code: f"{code} — {BRAZIL_STATES[code]}",
            key="pred_customer_state",
        )
        item_count = st.number_input(
            "Số lượng sản phẩm trong đơn", # [item_count]
            min_value=0,
            max_value=100,
            step=1,
            key="pred_item_count",
            help="Số lượng mặt hàng trong đơn (phải >= 1; dữ liệu lịch sử: 1–21).",
        )
        freight_value = st.number_input(
            "Tổng phí vận chuyển (BRL)", # [freight_value]
            min_value=-100.0,
            max_value=10000.0,
            step=1.0,
            format="%.2f",
            key="pred_freight_value",
            help="Tổng phí vận chuyển tính bằng đồng Real Brazil (BRL, phải >= 0).",
        )
        total_price = st.number_input(
            "Tổng giá trị sản phẩm (BRL)", # [total_price]
            min_value=0.0,
            max_value=100000.0,
            step=5.0,
            format="%.2f",
            key="pred_total_price",
            help="Tổng tiền hàng của đơn (BRL, phải > 0).",
        )

    render_section_title("2. Chọn mô hình dự báo")
    selected_model = st.selectbox(
        "Mô hình sử dụng",
        options=MODEL_NAMES,
        index=0,
        format_func=lambda name: (
            f"{name} (Khuyến nghị — MAE Test thấp nhất: 0.632 ngày)"
            if name == "Decision Tree Regressor"
            else name
        ),
    )
    st.caption(f"Siêu tham số đã huấn luyện: `{MODEL_SPECS[selected_model]['hyperparams']}`")

    predict_clicked = st.button("Dự đoán", type="primary", width="stretch")

    if predict_clicked:
        raw_input = {
            "estimated_days": int(estimated_days),
            "purchase_month": int(purchase_month),
            "purchase_weekday": int(purchase_weekday),
            "purchase_hour": int(purchase_hour),
            "customer_state": customer_state,
            "item_count": int(item_count),
            "freight_value": float(freight_value),
            "total_price": float(total_price),
        }

        is_valid, errors, warnings_list = validate_order_input(raw_input)
        if not is_valid:
            for err in errors:
                st.error(f"Dữ liệu đầu vào không hợp lệ: {err}")
            return

        for warn in warnings_list:
            st.warning(f"Lưu ý dữ liệu ngoài khoảng quan sát: {warn}")

        try:
            result = predict_delay(raw_input, selected_model, df)
        except ModelLoadError as exc:
            st.error(f"Không thể thực hiện dự đoán do thiếu hoặc lỗi mô hình: {exc}")
            return
        except Exception as exc:
            st.error(f"Đã xảy ra lỗi trong quá trình xử lý dự đoán: {exc}")
            return

        pred_days = result["predicted_delay_days"]
        rounded_days = result["rounded_delay_days"]
        is_late = result["is_late_classified"]

        render_section_title("3. Kết quả dự đoán")
        card_cls = "late" if is_late else "ontime"
        badge_cls = "late" if is_late else "ontime"
        status_title = "Dự kiến GIAO TRỄ" if is_late else "Dự kiến GIAO ĐÚNG HẠN"
        explain_text = (
            f"Giá trị kỳ vọng đạt {pred_days:.2f} ngày (>= 0.5 ngày), làm tròn theo đơn vị ngày nguyên của biến mục tiêu delay_days là {rounded_days} ngày trễ."
            if is_late
            else f"Giá trị kỳ vọng đạt {pred_days:.2f} ngày (< 0.5 ngày), làm tròn theo đơn vị ngày nguyên của biến mục tiêu delay_days là 0 ngày (đúng hạn)."
        )

        st.markdown(
            f"""
            <div class="pred-card {card_cls}">
                <span class="pred-badge {badge_cls}">{status_title}</span>
                <div style="font-size: 1.85rem; font-weight: 700; color: #0F172A; margin: 0.25rem 0;">
                    {pred_days:.2f} ngày
                </div>
                <div style="font-size: 0.92rem; color: #334155;">
                    Mô hình sử dụng: <strong>{result['selected_model']}</strong> |
                    Quy đổi nguyên theo <code>delay_days</code>: <strong>{rounded_days} ngày</strong>
                </div>
                <div style="font-size: 0.88rem; color: #475569; margin-top: 0.45rem;">
                    {explain_text}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("<div style='height: 0.8rem;'></div>", unsafe_allow_html=True)

        st.markdown("**Đối chiếu dự đoán trên cả 3 mô hình cho cùng đơn hàng này:**")
        comp_cols = st.columns(3)
        for col, mname in zip(comp_cols, MODEL_NAMES):
            val = result["all_predictions"][mname]
            cls_text = "Giao trễ (>= 0.5)" if val >= 0.5 else "Đúng hạn (< 0.5)"
            with col:
                render_metric_card(
                    MODEL_SPECS[mname]["short_name"],
                    f"{val:.2f} ngày",
                    f"Làm tròn: {int(round(val))} ngày • {cls_text}",
                    accent="accent-dark" if mname == selected_model else "accent-slate",
                )

        with st.expander("Chi tiết dữ liệu đầu vào đã chuẩn hóa qua ColumnTransformer"):
            st.write(
                f"Dữ liệu đầu vào gồm 8 trường đúng thứ tự cột huấn luyện, sau tiền xử lý "
                f"(`SimpleImputer` + `OneHotEncoder`) tạo thành **{result['transformed_feature_count']} đặc trưng**."
            )
            st.dataframe(result["input_df"], width="stretch", hide_index=True)
