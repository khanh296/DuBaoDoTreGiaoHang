"""CSS tối giản và thành phần giao diện dùng chung theo bảng màu xanh dương - trắng - xám."""

import html
import streamlit as st


def inject_custom_css() -> None:
    """Áp dụng giao diện Dashboard hiện đại, tối giản với tông xanh dương, trắng và xám."""
    st.markdown(
        """
        <style>
        /* Nền chính và thanh bên */
        .stApp {
            background-color: #F8FAFC;
            color: #0F172A;
        }
        [data-testid="stSidebar"] {
            background-color: #FFFFFF;
            border-right: 1px solid #E2E8F0;
        }
        .block-container {
            padding-top: 1.6rem;
            padding-bottom: 2.2rem;
            max-width: 1240px;
        }

        /* Header trang */
        .page-header {
            background: linear-gradient(135deg, #1E3A8A 0%, #2563EB 100%);
            color: #FFFFFF;
            padding: 1.35rem 1.6rem;
            border-radius: 12px;
            margin-bottom: 1.25rem;
            box-shadow: 0 2px 10px rgba(30, 58, 138, 0.12);
        }
        .page-header h1 {
            margin: 0;
            font-size: 1.55rem;
            font-weight: 700;
            color: #FFFFFF;
            line-height: 1.3;
        }
        .page-header p {
            margin: 0.4rem 0 0 0;
            font-size: 0.94rem;
            color: #DBEAFE;
        }

        /* Metric Card đồng nhất */
        .metric-card {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-top: 4px solid #2563EB;
            border-radius: 10px;
            padding: 1rem 1.1rem;
            box-shadow: 0 1px 4px rgba(15, 23, 42, 0.04);
            height: 100%;
        }
        .metric-card.accent-dark {
            border-top-color: #1E3A8A;
        }
        .metric-card.accent-slate {
            border-top-color: #64748B;
        }
        .metric-card.accent-teal {
            border-top-color: #0F766E;
        }
        .metric-label {
            font-size: 0.82rem;
            font-weight: 600;
            color: #475569;
            text-transform: uppercase;
            letter-spacing: 0.02em;
            margin-bottom: 0.35rem;
        }
        .metric-value {
            font-size: 1.65rem;
            font-weight: 700;
            color: #0F172A;
            line-height: 1.2;
        }
        .metric-sub {
            font-size: 0.82rem;
            color: #64748B;
            margin-top: 0.35rem;
        }

        /* Khối nội dung & thẻ thông tin */
        .info-box {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-left: 4px solid #2563EB;
            border-radius: 8px;
            padding: 1rem 1.15rem;
            margin-bottom: 1rem;
        }
        .section-title {
            font-size: 1.12rem;
            font-weight: 700;
            color: #1E3A8A;
            margin: 1rem 0 0.6rem 0;
            padding-bottom: 0.3rem;
            border-bottom: 1px solid #E2E8F0;
        }

        /* Kết quả dự đoán */
        .pred-card {
            background-color: #FFFFFF;
            border: 1px solid #CBD5E1;
            border-radius: 12px;
            padding: 1.3rem 1.5rem;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.06);
        }
        .pred-card.ontime {
            border-left: 6px solid #0F766E;
            background-color: #F0FDFA;
        }
        .pred-card.late {
            border-left: 6px solid #DC2626;
            background-color: #FEF2F2;
        }
        .pred-badge {
            display: inline-block;
            padding: 0.25rem 0.7rem;
            border-radius: 999px;
            font-size: 0.82rem;
            font-weight: 700;
            margin-bottom: 0.5rem;
        }
        .pred-badge.ontime {
            background-color: #CCFBF1;
            color: #0F766E;
        }
        .pred-badge.late {
            background-color: #FEE2E2;
            color: #B91C1C;
        }

        /* Nhãn sidebar */
        .sidebar-brand {
            background-color: #EFF6FF;
            border: 1px solid #BFDBFE;
            border-radius: 10px;
            padding: 0.9rem 1rem;
            margin-bottom: 1rem;
        }
        .sidebar-brand-title {
            font-size: 0.98rem;
            font-weight: 700;
            color: #1E3A8A;
            margin: 0;
        }
        .sidebar-brand-sub {
            font-size: 0.8rem;
            color: #475569;
            margin: 0.25rem 0 0 0;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(title: str, subtitle: str) -> None:
    """Hiển thị tiêu đề đầu trang đồng nhất."""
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
) -> None:
    """Hiển thị một Metric Card tối giản theo bảng màu xanh dương - trắng - xám."""
    accent_class = f" {accent}" if accent else ""
    safe_label = html.escape(label)
    safe_value = html.escape(value)
    safe_sub = html.escape(subtitle)
    st.markdown(
        f"""
        <div class="metric-card{accent_class}">
            <div class="metric-label">{safe_label}</div>
            <div class="metric-value">{safe_value}</div>
            <div class="metric-sub">{safe_sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_title(title: str) -> None:
    """Hiển thị tiêu đề mục có gạch chân xám nhạt."""
    st.markdown(
        f'<div class="section-title">{html.escape(title)}</div>',
        unsafe_allow_html=True,
    )
