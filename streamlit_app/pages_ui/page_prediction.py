"""Trang 4: Delivery Prediction — Dự đoán độ trễ giao hàng & Lịch sử tra cứu / So sánh đơn hàng."""

from datetime import datetime
import html
from typing import Dict, List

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
    """Khởi tạo giá trị mặc định cho form dự đoán và bộ nhớ lịch sử tra cứu trong session_state."""
    defaults = SAMPLE_PRESETS["notebook_sample"]
    for key, val in defaults.items():
        state_key = f"pred_{key}"
        if state_key not in st.session_state:
            st.session_state[state_key] = val

    if "prediction_history" not in st.session_state:
        st.session_state["prediction_history"] = []
    if "prediction_history_seq" not in st.session_state:
        st.session_state["prediction_history_seq"] = 0
    if "last_prediction_result" not in st.session_state:
        st.session_state["last_prediction_result"] = None
    if "last_prediction_warnings" not in st.session_state:
        st.session_state["last_prediction_warnings"] = []


def _apply_preset(preset_name: str) -> None:
    """Cập nhật nhanh bộ giá trị đầu vào theo mẫu có sẵn."""
    for key, val in SAMPLE_PRESETS[preset_name].items():
        st.session_state[f"pred_{key}"] = val


def _load_history_into_form(record: Dict) -> None:
    """Nạp lại thông số của một đơn hàng trong lịch sử lên biểu mẫu nhập liệu."""
    for key in (
        "estimated_days",
        "purchase_month",
        "purchase_weekday",
        "purchase_hour",
        "customer_state",
        "item_count",
        "freight_value",
        "total_price",
    ):
        st.session_state[f"pred_{key}"] = record[key]


def _append_prediction_history(raw_input: Dict, result: Dict) -> None:
    """Lưu bản ghi tra cứu mới nhất lên đầu danh sách lịch sử trong st.session_state."""
    st.session_state["prediction_history_seq"] += 1
    record_id = st.session_state["prediction_history_seq"]
    is_late = bool(result["is_late_classified"])
    record = {
        "id": record_id,
        "timestamp": datetime.now().strftime("%H:%M:%S — %d/%m/%Y"),
        "selected_model": result["selected_model"],
        "model_short": MODEL_SPECS[result["selected_model"]]["short_name"],
        "estimated_days": int(raw_input["estimated_days"]),
        "purchase_month": int(raw_input["purchase_month"]),
        "purchase_weekday": int(raw_input["purchase_weekday"]),
        "purchase_hour": int(raw_input["purchase_hour"]),
        "customer_state": str(raw_input["customer_state"]),
        "item_count": int(raw_input["item_count"]),
        "freight_value": float(raw_input["freight_value"]),
        "total_price": float(raw_input["total_price"]),
        "predicted_delay_days": float(result["predicted_delay_days"]),
        "rounded_delay_days": int(result["rounded_delay_days"]),
        "is_late": is_late,
        "status_label": "Có nguy cơ trễ" if is_late else "Đúng hạn",
        "all_predictions": dict(result["all_predictions"]),
    }
    st.session_state["prediction_history"].insert(0, record)


def _delete_history_item(record_id: int) -> None:
    """Xóa một bản ghi lịch sử đơn lẻ theo mã định danh."""
    st.session_state["prediction_history"] = [
        item for item in st.session_state["prediction_history"] if item["id"] != record_id
    ]
    st.session_state.pop("select_delete_history_id", None)


def _clear_prediction_history() -> None:
    """Xóa toàn bộ lịch sử tra cứu đơn hàng."""
    st.session_state["prediction_history"] = []
    st.session_state.pop("select_delete_history_id", None)


def _render_prediction_result(result: Dict, warnings_list: List[str]) -> None:
    """Hiển thị thẻ kết quả dự đoán chi tiết và đối chiếu 3 mô hình."""
    for warn in warnings_list:
        st.warning(f"Lưu ý dữ liệu ngoài khoảng quan sát: {warn}")

    pred_days = result["predicted_delay_days"]
    rounded_days = result["rounded_delay_days"]
    is_late = result["is_late_classified"]

    render_section_title("3. Kết quả dự đoán")
    card_cls = "late" if is_late else "ontime"
    badge_cls = "late" if is_late else "ontime"
    status_title = "Dự kiến CÓ NGUY CƠ TRỄ" if is_late else "Dự kiến GIAO ĐÚNG HẠN"
    explain_text = (
        f"Giá trị kỳ vọng đạt {pred_days:.2f} ngày (>= 0.5 ngày), làm tròn theo đơn vị ngày nguyên của biến mục tiêu delay_days là {rounded_days} ngày trễ."
        if is_late
        else f"Giá trị kỳ vọng đạt {pred_days:.2f} ngày (< 0.5 ngày), làm tròn theo đơn vị ngày nguyên của biến mục tiêu delay_days là 0 ngày (đúng hạn)."
    )

    st.markdown(
        f"""
        <div class="pred-card {card_cls}">
            <span class="pred-badge {badge_cls}">{status_title}</span>
            <div style="font-size: 1.9rem; font-weight: 800; color: #0F172A; margin: 0.25rem 0;">
                {pred_days:.2f} ngày
            </div>
            <div style="font-size: 0.92rem; color: #334155;">
                Mô hình sử dụng: <strong>{html.escape(result['selected_model'])}</strong> |
                Quy đổi nguyên theo <code>delay_days</code>: <strong>{rounded_days} ngày</strong>
            </div>
            <div style="font-size: 0.88rem; color: #475569; margin-top: 0.45rem;">
                {html.escape(explain_text)}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)

    st.markdown("**Đối chiếu dự đoán trên cả 3 mô hình cho cùng đơn hàng này:**")
    comp_cols = st.columns(3, gap="medium")
    for col, mname in zip(comp_cols, MODEL_NAMES):
        val = result["all_predictions"][mname]
        cls_text = "Có nguy cơ trễ (>= 0.5)" if val >= 0.5 else "Đúng hạn (< 0.5)"
        with col:
            render_metric_card(
                MODEL_SPECS[mname]["short_name"],
                f"{val:.2f} ngày",
                f"Làm tròn: {int(max(0.0, val) + 0.5)} ngày • {cls_text}",
                accent="accent-dark" if mname == result["selected_model"] else "accent-slate",
                icon="model",
            )

    with st.expander("Chi tiết dữ liệu đầu vào đã chuẩn hóa qua ColumnTransformer"):
        st.write(
            f"Dữ liệu đầu vào gồm 8 trường đúng thứ tự cột huấn luyện, sau tiền xử lý "
            f"(`SimpleImputer` + `OneHotEncoder`) tạo thành **{result['transformed_feature_count']} đặc trưng**."
        )
        st.dataframe(result["input_df"], width="stretch", hide_index=True)


def _render_history_section() -> None:
    """Hiển thị khu vực Lịch sử tra cứu & So sánh đơn hàng (dạng thẻ đặt cạnh nhau và bảng tổng hợp)."""
    history: List[Dict] = st.session_state.get("prediction_history", [])

    st.markdown('<div class="chart-spacer"></div>', unsafe_allow_html=True)
    header_col, action_col = st.columns([3.5, 1.0], vertical_alignment="bottom")
    with header_col:
        render_section_title(f"4. Lịch sử tra cứu & So sánh đơn hàng ({len(history)} đơn)")
    with action_col:
        st.button(
            "🗑️ Xóa lịch sử",
            key="btn_clear_all_history",
            on_click=_clear_prediction_history,
            disabled=len(history) == 0,
            width="stretch",
        )

    if not history:
        st.markdown(
            """
            <div class="info-box" style="margin-bottom: 0;">
                <strong>Chưa có lịch sử tra cứu nào.</strong>
                Hãy chọn mẫu thử hoặc nhập thông số đơn hàng ở trên và nhấn <strong>Dự đoán</strong>.
                Mỗi lần tra cứu sẽ được tự động lưu lại tại đây để bạn dễ dàng so sánh từ 2 đơn hàng trở lên cùng lúc.
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    # Banner đối chiếu nhanh khi có từ 2 đơn hàng trở lên
    if len(history) >= 2:
        highest = max(history, key=lambda r: r["predicted_delay_days"])
        lowest = min(history, key=lambda r: r["predicted_delay_days"])
        diff_days = highest["predicted_delay_days"] - lowest["predicted_delay_days"]
        late_cnt = sum(1 for r in history if r["is_late"])
        st.markdown(
            f"""
            <div class="compare-banner">
                <strong>So sánh nhanh {len(history)} đơn hàng đã tra cứu:</strong>
                Rủi ro cao nhất là <strong>Đơn #{highest['id']}</strong> ({html.escape(highest['customer_state'])} — Tháng {highest['purchase_month']}:
                <strong>{highest['predicted_delay_days']:.2f} ngày</strong>) •
                An toàn nhất là <strong>Đơn #{lowest['id']}</strong> ({html.escape(lowest['customer_state'])} — Tháng {lowest['purchase_month']}:
                <strong>{lowest['predicted_delay_days']:.2f} ngày</strong>) •
                Chênh lệch: <strong>{diff_days:.2f} ngày</strong> •
                Đơn có nguy cơ trễ: <strong>{late_cnt}/{len(history)}</strong>.
            </div>
            """,
            unsafe_allow_html=True,
        )

    tab_cards, tab_table = st.tabs(
        [
            "🗂️ Thẻ so sánh đặt cạnh nhau",
            "📋 Bảng đối chiếu chi tiết",
        ]
    )

    with tab_cards:
        # Hiển thị các thẻ đặt cạnh nhau theo từng hàng 3 cột để dễ đối chiếu trực quan
        cards_per_row = 3
        for row_start in range(0, len(history), cards_per_row):
            row_items = history[row_start : row_start + cards_per_row]
            cols = st.columns(cards_per_row, gap="medium")
            for col, rec in zip(cols, row_items):
                cls_name = "late" if rec["is_late"] else "ontime"
                badge_txt = html.escape(rec["status_label"])
                weekday_txt = WEEKDAY_LABELS.get(rec["purchase_weekday"], str(rec["purchase_weekday"]))
                with col:
                    st.markdown(
                        f"""
                        <div class="history-card {cls_name}">
                            <div class="history-card-head">
                                <span class="history-id">Đơn #{rec['id']} • {html.escape(rec['model_short'])}</span>
                                <span class="history-time">{html.escape(rec['timestamp'])}</span>
                            </div>
                            <span class="pred-badge {cls_name}">{badge_txt}</span>
                            <div class="history-delay">{rec['predicted_delay_days']:.2f} ngày
                                <span style="font-size: 0.78rem; font-weight: 500; color: #64748B;">(làm tròn {rec['rounded_delay_days']} ngày)</span>
                            </div>
                            <div class="history-meta-grid">
                                <span>Bang: <strong>{html.escape(rec['customer_state'])}</strong></span>
                                <span>Dự kiến: <strong>{rec['estimated_days']} ngày</strong></span>
                                <span>Thời điểm: <strong>T{rec['purchase_month']} • {html.escape(weekday_txt)} ({rec['purchase_hour']}h)</strong></span>
                                <span>Số lượng: <strong>{rec['item_count']} SP</strong></span>
                                <span>Phí ship: <strong>{rec['freight_value']:.2f} BRL</strong></span>
                                <span>Giá trị: <strong>{rec['total_price']:.2f} BRL</strong></span>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    b1, b2 = st.columns(2, gap="small")
                    with b1:
                        st.button(
                            "Nạp lại",
                            key=f"btn_reload_hist_{rec['id']}",
                            on_click=_load_history_into_form,
                            args=(rec,),
                            width="stretch",
                        )
                    with b2:
                        st.button(
                            "Xóa đơn",
                            key=f"btn_del_hist_{rec['id']}",
                            on_click=_delete_history_item,
                            args=(rec["id"],),
                            width="stretch",
                        )

    with tab_table:
        table_rows = []
        for rec in history:
            table_rows.append(
                {
                    "Mã": f"#{rec['id']}",
                    "Thời gian tra cứu": rec["timestamp"],
                    "Mô hình": rec["model_short"],
                    "Trạng thái": rec["status_label"],
                    "Độ trễ dự đoán (ngày)": round(rec["predicted_delay_days"], 2),
                    "Bang": rec["customer_state"],
                    "Dự kiến (ngày)": rec["estimated_days"],
                    "Tháng": rec["purchase_month"],
                    "Thứ": WEEKDAY_LABELS.get(rec["purchase_weekday"], str(rec["purchase_weekday"])),
                    "Giờ": f"{rec['purchase_hour']:02d}:00",
                    "SL SP": rec["item_count"],
                    "Phí ship (BRL)": round(rec["freight_value"], 2),
                    "Tổng tiền (BRL)": round(rec["total_price"], 2),
                }
            )
        st.dataframe(pd.DataFrame(table_rows), width="stretch", hide_index=True)

        # Xóa từng đơn lẻ trực tiếp trong chế độ xem bảng
        del_col1, del_col2 = st.columns([2.5, 1.0], vertical_alignment="bottom")
        with del_col1:
            selected_del_id = st.selectbox(
                "Chọn đơn lẻ muốn xóa khỏi lịch sử",
                options=[rec["id"] for rec in history],
                format_func=lambda rid: next(
                    f"Đơn #{r['id']} — {r['customer_state']} (T{r['purchase_month']}) | {r['predicted_delay_days']:.2f} ngày ({r['status_label']})"
                    for r in history
                    if r["id"] == rid
                ),
                key="select_delete_history_id",
            )
        with del_col2:
            st.button(
                "Xóa đơn đã chọn",
                key="btn_delete_selected_row",
                on_click=_delete_history_item,
                args=(selected_del_id,),
                width="stretch",
            )


def render_prediction_page(df: pd.DataFrame) -> None:
    """Hiển thị Trang 4: Biểu mẫu nhập thông tin đơn hàng, dự đoán và Lịch sử so sánh đơn hàng."""
    _init_prediction_state()

    render_page_header(
        "Dự đoán độ trễ giao hàng",
        "Nhập thông tin đơn hàng theo đúng 8 đặc trưng đầu vào, xem dự đoán và so sánh lịch sử tra cứu",
    )

    st.markdown("**Chọn nhanh dữ liệu mẫu để thử nghiệm (hoặc tự nhập thông số bên dưới):**")
    pcol1, pcol2, pcol3 = st.columns(3, gap="medium")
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
    with st.container(border=True):
        c1, c2 = st.columns(2, gap="large")
        with c1:
            estimated_days = st.number_input(
                "Thời gian giao hàng dự kiến (ngày)",
                min_value=0,
                max_value=365,
                step=1,
                key="pred_estimated_days",
                help="Số ngày dự kiến từ ngày đặt đến ngày hẹn giao (dữ liệu lịch sử: 3–156 ngày).",
            )
            purchase_month = st.selectbox(
                "Tháng đặt hàng",
                options=list(range(1, 13)),
                format_func=lambda m: f"Tháng {m}",
                key="pred_purchase_month",
            )
            purchase_weekday = st.selectbox(
                "Thứ đặt hàng trong tuần",
                options=list(range(0, 7)),
                format_func=lambda d: f"{WEEKDAY_LABELS[d]} (mã {d})",
                key="pred_purchase_weekday",
            )
            purchase_hour = st.number_input(
                "Giờ đặt hàng (0–23)",
                min_value=0,
                max_value=23,
                step=1,
                key="pred_purchase_hour",
            )

        with c2:
            state_options = sorted(BRAZIL_STATES.keys())
            customer_state = st.selectbox(
                "Bang của khách hàng",
                options=state_options,
                format_func=lambda code: f"{code} — {BRAZIL_STATES[code]}",
                key="pred_customer_state",
            )
            item_count = st.number_input(
                "Số lượng sản phẩm trong đơn",
                min_value=0,
                max_value=100,
                step=1,
                key="pred_item_count",
                help="Số lượng mặt hàng trong đơn (phải >= 1; dữ liệu lịch sử: 1–21).",
            )
            freight_value = st.number_input(
                "Tổng phí vận chuyển (BRL)",
                min_value=-100.0,
                max_value=10000.0,
                step=1.0,
                format="%.2f",
                key="pred_freight_value",
                help="Tổng phí vận chuyển tính bằng đồng Real Brazil (BRL, phải >= 0).",
            )
            total_price = st.number_input(
                "Tổng giá trị sản phẩm (BRL)",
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
            f"{name} (Khuyến nghị — RMSE/R²/RMSLE tốt nhất, thắng Baseline)"
            if name == "Random Forest Regressor"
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
        else:
            try:
                result = predict_delay(raw_input, selected_model, df)
            except ModelLoadError as exc:
                st.error(f"Không thể thực hiện dự đoán do thiếu hoặc lỗi mô hình: {exc}")
            except Exception as exc:
                st.error(f"Đã xảy ra lỗi trong quá trình xử lý dự đoán: {exc}")
            else:
                st.session_state["last_prediction_result"] = result
                st.session_state["last_prediction_warnings"] = warnings_list
                _append_prediction_history(raw_input, result)

    if st.session_state.get("last_prediction_result") is not None:
        _render_prediction_result(
            st.session_state["last_prediction_result"],
            st.session_state.get("last_prediction_warnings", []),
        )

    _render_history_section()
