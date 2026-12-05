"""Module nạp dữ liệu, kiểm tra tính toàn vẹn và cung cấp thống kê mô tả."""

from pathlib import Path
from typing import Optional, Tuple

import pandas as pd
import streamlit as st

from src.config import DATA_PATH, REQUIRED_COLUMNS, TRAIN_SPLIT_RATIO


class DatasetLoadError(Exception):
    """Ngoại lệ khi dữ liệu không tồn tại hoặc không đúng cấu trúc yêu cầu."""


@st.cache_data(show_spinner="Đang tải dữ liệu đơn hàng...")
def load_delivery_data(path: Optional[str] = None) -> pd.DataFrame:
    """Đọc file delivery_clean.csv, kiểm tra cột bắt buộc và chuẩn hóa kiểu dữ liệu."""
    csv_path = Path(path) if path else DATA_PATH
    if not csv_path.exists():
        raise DatasetLoadError(
            f"Không tìm thấy file dữ liệu sạch tại: {csv_path}. "
            "Vui lòng kiểm tra lại thư mục data/processed/delivery_clean.csv."
        )

    try:
        df = pd.read_csv(csv_path, parse_dates=["order_purchase_timestamp"])
    except Exception as exc:
        raise DatasetLoadError(f"Lỗi khi đọc file CSV '{csv_path.name}': {exc}") from exc

    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise DatasetLoadError(
            f"Dữ liệu thiếu các cột bắt buộc: {', '.join(missing_cols)}."
        )

    if df.empty:
        raise DatasetLoadError("Tập dữ liệu delivery_clean.csv đang rỗng.")

    return df


@st.cache_data(show_spinner=False)
def get_temporal_split(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Chia tập Train/Test theo tỷ lệ 80/20 theo thứ tự thời gian như lúc huấn luyện."""
    df_sorted = df.sort_values("order_purchase_timestamp").reset_index(drop=True)
    split_index = int(len(df_sorted) * TRAIN_SPLIT_RATIO)
    return df_sorted.iloc[:split_index].copy(), df_sorted.iloc[split_index:].copy()


def compute_kpis(df: pd.DataFrame) -> dict:
    """Tính các chỉ số thống kê cốt lõi cho một tập đơn hàng."""
    total_orders = int(len(df))
    if total_orders == 0:
        return {
            "total_orders": 0,
            "late_orders": 0,
            "ontime_orders": 0,
            "late_rate_pct": 0.0,
            "mean_delay_all": 0.0,
            "mean_delay_late": 0.0,
            "median_delay_late": 0.0,
            "max_delay": 0.0,
            "mean_estimated_days": 0.0,
        }

    late_mask = df["delay_days"] > 0
    late_orders = int(late_mask.sum())
    ontime_orders = total_orders - late_orders
    late_series = df.loc[late_mask, "delay_days"]

    return {
        "total_orders": total_orders,
        "late_orders": late_orders,
        "ontime_orders": ontime_orders,
        "late_rate_pct": (late_orders / total_orders) * 100.0,
        "mean_delay_all": float(df["delay_days"].mean()),
        "mean_delay_late": float(late_series.mean()) if late_orders > 0 else 0.0,
        "median_delay_late": float(late_series.median()) if late_orders > 0 else 0.0,
        "max_delay": float(df["delay_days"].max()),
        "mean_estimated_days": float(df["estimated_days"].mean()),
    }
