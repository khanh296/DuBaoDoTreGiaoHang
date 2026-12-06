"""CSS hiện đại phong cách SaaS Dashboard (Slate Blue / Navy - Trắng - Xám dịu) và thành phần UI dùng chung."""

import html
import streamlit as st
import streamlit.components.v1 as components

KPI_ICONS = {
    "orders": (
        '<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" viewBox="0 0 24 24" '
        'fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M21 8a2 2 0 0 0-1-1.73l-7-4a2 2 0 0 0-2 0l-7 4A2 2 0 0 0 3 8v8a2 2 0 0 0 1 1.73l7 4a2 2 0 0 0 2 0l7-4A2 2 0 0 0 21 16Z"/>'
        '<path d="m3.3 7 8.7 5 8.7-5"/><path d="M12 22V12"/></svg>'
    ),
    "late_rate": (
        '<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" viewBox="0 0 24 24" '
        'fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<circle cx="12" cy="12" r="10"/><polyline points="12 6 12 12 16 14"/></svg>'
    ),
    "avg_all": (
        '<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" viewBox="0 0 24 24" '
        'fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M3 3v18h18"/><path d="m19 9-5 5-4-4-3 3"/></svg>'
    ),
    "avg_late": (
        '<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" viewBox="0 0 24 24" '
        'fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3Z"/>'
        '<path d="M12 9v4"/><path d="M12 17h.01"/></svg>'
    ),
    "model": (
        '<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" viewBox="0 0 24 24" '
        'fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/>'
        '<path d="M15 2v2"/><path d="M15 20v2"/><path d="M2 15h2"/><path d="M2 9h2"/>'
        '<path d="M20 15h2"/><path d="M20 9h2"/><path d="M9 2v2"/><path d="M9 20v2"/></svg>'
    ),
    "filter": (
        '<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" viewBox="0 0 24 24" '
        'fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<polygon points="22 3 2 3 10 12.46 10 19 14 21 14 12.46 22 3"/></svg>'
    ),
}


def inject_custom_css() -> None:
    """Áp dụng giao diện SaaS Dashboard hiện đại, tối giản với tông Slate Blue / Navy - Trắng - Xám dịu."""
    st.markdown(
        """
        <style>
        /* ===== Nền tổng thể & Typography ===== */
        .stApp {
            background-color: #F8FAFC;
            color: #0F172A;
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
        }
        .block-container {
            padding-top: 1.8rem;
            padding-bottom: 2.8rem;
            max-width: 1260px;
        }

        /* ===== Sidebar hiện đại & Nút điều hướng ===== */
        [data-testid="stSidebar"] {
            background-color: #FFFFFF;
            border-right: 1px solid #E2E8F0;
            box-shadow: 2px 0 12px rgba(15, 23, 42, 0.03);
        }
        [data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {
            padding-top: 1.25rem;
            padding-left: 0.9rem;
            padding-right: 0.9rem;
        }

        /* Khối Expander "Điều hướng trang" trong Sidebar */
        [data-testid="stSidebar"] [data-testid="stExpander"] {
            background-color: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            overflow: hidden;
            box-shadow: 0 1px 4px rgba(15, 23, 42, 0.03);
            margin-bottom: 0.9rem;
        }
        [data-testid="stSidebar"] [data-testid="stExpander"] summary {
            padding: 0.72rem 0.9rem;
            font-weight: 700;
            font-size: 0.88rem;
            color: #1E293B;
            letter-spacing: 0.01em;
            background-color: #F1F5F9;
            border-bottom: 1px solid #E2E8F0;
        }
        [data-testid="stSidebar"] [data-testid="stExpander"] summary:hover {
            color: #1E3A5F;
            background-color: #E2E8F0;
        }
        [data-testid="stSidebar"] [data-testid="stExpanderDetails"] {
            padding: 0.55rem 0.55rem 0.65rem 0.55rem;
            background-color: #FFFFFF;
        }

        /* Nút bấm điều hướng trong Sidebar: trạng thái thường (secondary) */
        [data-testid="stSidebar"] button[kind="secondary"] {
            width: 100%;
            justify-content: flex-start;
            text-align: left;
            background-color: #FFFFFF;
            color: #334155;
            border: 1px solid transparent;
            border-radius: 10px;
            padding: 0.58rem 0.85rem;
            font-size: 0.88rem;
            font-weight: 500;
            margin-bottom: 0.22rem;
            transition: all 0.18s ease;
            box-shadow: none;
        }
        [data-testid="stSidebar"] button[kind="secondary"]:hover {
            background-color: #EFF6FF;
            color: #1E3A5F;
            border-color: #BFDBFE;
            transform: translateX(2px);
        }

        /* Nút bấm điều hướng trong Sidebar: trạng thái đang chọn (primary / active) */
        [data-testid="stSidebar"] button[kind="primary"] {
            width: 100%;
            justify-content: flex-start;
            text-align: left;
            background: linear-gradient(135deg, #1E3A5F 0%, #2563EB 100%);
            color: #FFFFFF;
            border: 1px solid #1E3A5F;
            border-radius: 10px;
            padding: 0.62rem 0.88rem;
            font-size: 0.89rem;
            font-weight: 600;
            margin-bottom: 0.22rem;
            box-shadow: 0 4px 12px rgba(30, 58, 95, 0.24);
            transition: all 0.18s ease;
        }
        [data-testid="stSidebar"] button[kind="primary"]:hover {
            background: linear-gradient(135deg, #172E4D 0%, #1D4ED8 100%);
            color: #FFFFFF;
            box-shadow: 0 6px 16px rgba(30, 58, 95, 0.30);
        }

        /* Đường phân cách mảnh cho nút About độc lập */
        .sidebar-about-divider {
            height: 1px;
            background: linear-gradient(90deg, transparent 0%, #CBD5E1 20%, #CBD5E1 80%, transparent 100%);
            margin: 0.35rem 0 0.85rem 0;
        }
        .sidebar-section-label {
            font-size: 0.72rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #94A3B8;
            padding-left: 0.3rem;
            margin-bottom: 0.4rem;
        }

        /* ===== Header trang (Gradient Navy - Slate Blue dịu mắt) ===== */
        .page-header {
            background: linear-gradient(135deg, #0F172A 0%, #1E3A5F 52%, #2B5B84 100%);
            color: #FFFFFF;
            padding: 1.5rem 1.85rem;
            border-radius: 14px;
            margin-bottom: 1.5rem;
            box-shadow: 0 8px 24px rgba(15, 23, 42, 0.12);
            border: 1px solid rgba(255, 255, 255, 0.08);
        }
        .page-header h1 {
            margin: 0;
            font-size: 1.58rem;
            font-weight: 700;
            color: #FFFFFF;
            line-height: 1.28;
            letter-spacing: -0.01em;
        }
        .page-header p {
            margin: 0.45rem 0 0 0;
            font-size: 0.94rem;
            color: #CBD5E1;
            line-height: 1.45;
        }

        /* ===== Thẻ KPI hiện đại (Icon + Hover + Typography phân cấp) ===== */
        .metric-card {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-top: 3px solid #2B5B84;
            border-radius: 12px;
            padding: 1.15rem 1.25rem;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
            height: 100%;
            transition: transform 0.2s ease, box-shadow 0.2s ease, border-color 0.2s ease;
        }
        .metric-card:hover {
            transform: translateY(-3px);
            box-shadow: 0 10px 24px rgba(15, 23, 42, 0.08);
            border-color: #CBD5E1;
        }
        .metric-card.accent-dark {
            border-top-color: #1E3A5F;
        }
        .metric-card.accent-slate {
            border-top-color: #475569;
        }
        .metric-card.accent-teal {
            border-top-color: #0F766E;
        }
        .metric-card.accent-amber {
            border-top-color: #D97706;
        }
        .metric-top {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.6rem;
            margin-bottom: 0.65rem;
        }
        .metric-label {
            font-size: 0.78rem;
            font-weight: 700;
            color: #64748B;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            line-height: 1.3;
        }
        .metric-icon {
            width: 36px;
            height: 36px;
            min-width: 36px;
            border-radius: 10px;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            background-color: #EFF6FF;
            color: #1E3A5F;
        }
        .metric-card.accent-teal .metric-icon {
            background-color: #F0FDFA;
            color: #0F766E;
        }
        .metric-card.accent-amber .metric-icon {
            background-color: #FFFBEB;
            color: #D97706;
        }
        .metric-card.accent-slate .metric-icon {
            background-color: #F1F5F9;
            color: #475569;
        }
        .metric-value {
            font-size: 1.72rem;
            font-weight: 800;
            color: #0F172A;
            line-height: 1.18;
            font-variant-numeric: tabular-nums;
            letter-spacing: -0.02em;
        }
        .metric-sub {
            font-size: 0.81rem;
            color: #64748B;
            margin-top: 0.45rem;
            line-height: 1.4;
        }

        /* ===== Khối nội dung, khung biểu đồ & tiêu đề mục ===== */
        .info-box {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-left: 4px solid #2B5B84;
            border-radius: 12px;
            padding: 1.2rem 1.4rem;
            margin-bottom: 1.35rem;
            box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
            line-height: 1.62;
            color: #334155;
        }
        .info-box strong {
            color: #0F172A;
        }
        .section-title {
            font-size: 1.12rem;
            font-weight: 700;
            color: #1E3A5F;
            margin: 1.45rem 0 0.85rem 0;
            padding-bottom: 0.42rem;
            border-bottom: 1px solid #E2E8F0;
            letter-spacing: -0.01em;
        }

        /* Khung container trắng (st.container(border=True)) bo góc mềm, bóng nhẹ */
        [data-testid="stVerticalBlockBorderWrapper"] {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0 !important;
            border-radius: 12px !important;
            box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
            padding: 0.9rem 1rem !important;
            transition: box-shadow 0.2s ease, border-color 0.2s ease;
        }
        [data-testid="stVerticalBlockBorderWrapper"]:hover {
            box-shadow: 0 6px 18px rgba(15, 23, 42, 0.07);
            border-color: #CBD5E1 !important;
        }

        /* ===== Thẻ kết quả dự đoán ===== */
        .pred-card {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 14px;
            padding: 1.4rem 1.6rem;
            box-shadow: 0 4px 14px rgba(15, 23, 42, 0.06);
        }
        .pred-card.ontime {
            border-left: 6px solid #0F766E;
            background: linear-gradient(135deg, #FFFFFF 0%, #F0FDFA 100%);
        }
        .pred-card.late {
            border-left: 6px solid #DC2626;
            background: linear-gradient(135deg, #FFFFFF 0%, #FEF2F2 100%);
        }
        .pred-badge {
            display: inline-block;
            padding: 0.28rem 0.78rem;
            border-radius: 999px;
            font-size: 0.8rem;
            font-weight: 700;
            margin-bottom: 0.55rem;
            letter-spacing: 0.02em;
        }
        .pred-badge.ontime {
            background-color: #CCFBF1;
            color: #0F766E;
        }
        .pred-badge.late {
            background-color: #FEE2E2;
            color: #B91C1C;
        }

        /* ===== Thẻ Lịch sử tra cứu & So sánh đơn hàng ===== */
        .history-card {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 1.05rem 1.15rem;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
            margin-bottom: 0.55rem;
            transition: transform 0.18s ease, box-shadow 0.18s ease;
        }
        .history-card:hover {
            transform: translateY(-2px);
            box-shadow: 0 8px 20px rgba(15, 23, 42, 0.08);
        }
        .history-card.ontime {
            border-top: 3px solid #0F766E;
        }
        .history-card.late {
            border-top: 3px solid #DC2626;
        }
        .history-card-head {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.4rem;
            margin-bottom: 0.55rem;
        }
        .history-id {
            font-size: 0.82rem;
            font-weight: 700;
            color: #1E3A5F;
        }
        .history-time {
            font-size: 0.74rem;
            color: #94A3B8;
        }
        .history-delay {
            font-size: 1.48rem;
            font-weight: 800;
            color: #0F172A;
            margin: 0.25rem 0 0.45rem 0;
            font-variant-numeric: tabular-nums;
        }
        .history-meta-grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 0.35rem 0.65rem;
            font-size: 0.8rem;
            color: #475569;
            padding-top: 0.55rem;
            border-top: 1px dashed #E2E8F0;
        }
        .history-meta-grid span strong {
            color: #0F172A;
        }
        .compare-banner {
            background: linear-gradient(135deg, #EFF6FF 0%, #F8FAFC 100%);
            border: 1px solid #BFDBFE;
            border-radius: 12px;
            padding: 0.9rem 1.2rem;
            margin-bottom: 1rem;
            font-size: 0.89rem;
            color: #1E3A5F;
        }
        .chart-spacer {
            height: 1.15rem;
        }
        /* Ẩn hoàn toàn khung chứa iframe script chống lỗi Google Translate (height=0) */
        div[data-testid="stElementContainer"]:has(iframe[height="0"]) {
            display: none !important;
            height: 0 !important;
            margin: 0 !important;
            padding: 0 !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def inject_dom_translate_guard() -> None:
    """Chống lỗi React NotFoundError (removeChild / insertBefore) do Google Translate tự động dịch DOM.

    Streamlit mặc định xuất <html lang="en"> khiến trình duyệt (Chrome/Edge/Cốc Cốc) bật dịch tự động
    và bọc text node bằng thẻ <font>, làm React crash khi chuyển trang. Hàm này:
    1) Đặt lang="vi", translate="no", class="notranslate" và <meta name="google" content="notranslate">
       lên document cha để trình duyệt không tự động dịch trang.
    2) Bọc an toàn Node.prototype.removeChild & insertBefore trên window.parent để ngay cả khi người dùng
       chủ động bật tiện ích dịch hoặc extension sửa DOM, React vẫn không bao giờ bị NotFoundError.
    """
    components.html(
        """
        <script>
        (function () {
            try {
                var parentWin = window.parent;
                var parentDoc = parentWin.document;
                if (!parentDoc) return;

                // 1. Đánh dấu trang là tiếng Việt và tắt dịch tự động của trình duyệt
                var htmlEl = parentDoc.documentElement;
                if (htmlEl) {
                    htmlEl.setAttribute("lang", "vi");
                    htmlEl.setAttribute("translate", "no");
                    if (!htmlEl.classList.contains("notranslate")) {
                        htmlEl.classList.add("notranslate");
                    }
                }
                if (parentDoc.body) {
                    parentDoc.body.setAttribute("translate", "no");
                    if (!parentDoc.body.classList.contains("notranslate")) {
                        parentDoc.body.classList.add("notranslate");
                    }
                }
                if (parentDoc.head && !parentDoc.head.querySelector('meta[name="google"][content="notranslate"]')) {
                    var meta = parentDoc.createElement("meta");
                    meta.name = "google";
                    meta.content = "notranslate";
                    parentDoc.head.appendChild(meta);
                }

                // 2. Patch an toàn Node.prototype.removeChild & insertBefore (chuẩn khuyến nghị React #11538)
                var NodeCtor = parentWin.Node;
                if (typeof NodeCtor === "function" && NodeCtor.prototype && !NodeCtor.prototype.__stDomGuardApplied) {
                    NodeCtor.prototype.__stDomGuardApplied = true;

                    var origRemoveChild = NodeCtor.prototype.removeChild;
                    NodeCtor.prototype.removeChild = function (child) {
                        if (child && child.parentNode !== this) {
                            return child;
                        }
                        return origRemoveChild.apply(this, arguments);
                    };

                    var origInsertBefore = NodeCtor.prototype.insertBefore;
                    NodeCtor.prototype.insertBefore = function (newNode, referenceNode) {
                        if (referenceNode && referenceNode.parentNode !== this) {
                            return newNode;
                        }
                        return origInsertBefore.apply(this, arguments);
                    };
                }
            } catch (err) {
                // Bỏ qua an toàn nếu chạy trong môi trường không cho truy cập parent
            }
        })();
        </script>
        """,
        height=0,
        width=0,
    )


def render_page_header(title: str, subtitle: str) -> None:
    """Hiển thị tiêu đề đầu trang đồng nhất theo phong cách SaaS."""
    safe_title = html.escape(title)
    safe_subtitle = html.escape(subtitle)
    st.markdown(
        f"""
        <div class="page-header">
            <h1>{safe_title}</h1>
            <p>{safe_subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_metric_card(
    label: str,
    value: str,
    subtitle: str = "",
    accent: str = "",
    icon: str = "",
) -> None:
    """Hiển thị một thẻ KPI hiện đại với icon minh họa, hiệu ứng hover và phân cấp chữ rõ ràng."""
    accent_class = f" {accent}" if accent else ""
    safe_label = html.escape(label)
    safe_value = html.escape(value)
    safe_sub = html.escape(subtitle)

    icon_svg = KPI_ICONS.get(icon, "")
    icon_html = f'<div class="metric-icon">{icon_svg}</div>' if icon_svg else ""

    st.markdown(
        f"""
        <div class="metric-card{accent_class}">
            <div class="metric-top">
                <div class="metric-label">{safe_label}</div>
                {icon_html}
            </div>
            <div class="metric-value">{safe_value}</div>
            <div class="metric-sub">{safe_sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_title(title: str) -> None:
    """Hiển thị tiêu đề mục có đường kẻ phân cách tinh tế."""
    st.markdown(
        f'<div class="section-title">{html.escape(title)}</div>',
        unsafe_allow_html=True,
    )
