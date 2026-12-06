"""Quy trình tiền xử lý tái dựng chuẩn xác từ notebook huấn luyện và kiểm tra hợp lệ đầu vào."""

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.config import (
    BRAZIL_STATES,
    CATEGORY_FEATURES,
    FEATURES,
    NUMERIC_FEATURES,
)

LINEAR_PLAIN_NUM = ["estimated_days", "purchase_hour", "item_count"]
LINEAR_SKEWED_NUM = ["freight_value", "total_price"]
LINEAR_CAT_FEATURES = ["customer_state", "purchase_month", "purchase_weekday"]


def make_preprocess() -> ColumnTransformer:
    """Tạo bộ tiền xử lý chuẩn cho mô hình cây (34 đặc trưng) giống du_bao_do_tre.ipynb."""
    num_process = SimpleImputer(strategy="median")
    cat_process = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        [
            ("num", num_process, NUMERIC_FEATURES),
            ("cat", cat_process, CATEGORY_FEATURES),
        ]
    )


def make_linear_preprocess() -> ColumnTransformer:
    """Tạo bộ tiền xử lý cho Linear Regression (Ridge): log1p biến tiền, StandardScaler, OneHot tháng/thứ/bang."""
    plain_num_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    skewed_num_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        [
            ("num", plain_num_pipe, LINEAR_PLAIN_NUM),
            ("log_num", skewed_num_pipe, LINEAR_SKEWED_NUM),
            ("cat", cat_pipe, LINEAR_CAT_FEATURES),
        ]
    )


def fit_preprocessor(X_train: pd.DataFrame) -> ColumnTransformer:
    """Fit bộ tiền xử lý trên tập Train (80% đầu tiên theo thời gian)."""
    prep = make_preprocess()
    prep.fit(X_train[FEATURES])
    return prep


def validate_order_input(raw_input: Dict) -> Tuple[bool, List[str], List[str]]:
    """Kiểm tra tính hợp lệ và cảnh báo ngoại lệ cho dữ liệu đơn hàng đầu vào.

    Trả về:
        (is_valid, errors, warnings)
    """
    errors: List[str] = []
    warnings: List[str] = []

    missing_keys = [col for col in FEATURES if col not in raw_input]
    if missing_keys:
        errors.append(f"Thiếu trường thông tin bắt buộc: {', '.join(missing_keys)}.")
        return False, errors, warnings

    estimated_days = raw_input["estimated_days"]
    if estimated_days is None or estimated_days <= 0:
        errors.append("Thời gian giao hàng dự kiến (estimated_days) phải lớn hơn 0 ngày.")
    elif estimated_days < 3 or estimated_days > 156:
        warnings.append(
            f"Số ngày giao dự kiến ({estimated_days} ngày) nằm ngoài khoảng dữ liệu lịch sử (3–156 ngày)."
        )

    purchase_month = raw_input["purchase_month"]
    if not isinstance(purchase_month, int) or not (1 <= purchase_month <= 12):
        errors.append("Tháng đặt hàng (purchase_month) phải là số nguyên từ 1 đến 12.")

    purchase_weekday = raw_input["purchase_weekday"]
    if not isinstance(purchase_weekday, int) or not (0 <= purchase_weekday <= 6):
        errors.append("Thứ đặt hàng (purchase_weekday) phải nằm trong khoảng 0–6.")

    purchase_hour = raw_input["purchase_hour"]
    if not isinstance(purchase_hour, int) or not (0 <= purchase_hour <= 23):
        errors.append("Giờ đặt hàng (purchase_hour) phải là số nguyên từ 0 đến 23.")

    customer_state = str(raw_input["customer_state"] or "").strip().upper()
    if customer_state not in BRAZIL_STATES:
        errors.append(
            f"Mã bang '{customer_state}' không nằm trong 27 bang hợp lệ của bộ dữ liệu Olist."
        )

    item_count = raw_input["item_count"]
    if not isinstance(item_count, int) or item_count < 1:
        errors.append("Số lượng sản phẩm (item_count) phải là số nguyên từ 1 trở lên.")
    elif item_count > 21:
        warnings.append(
            f"Số lượng sản phẩm ({item_count}) cao hơn mức tối đa quan sát trong dữ liệu lịch sử (21)."
        )

    freight_value = raw_input["freight_value"]
    if freight_value is None or freight_value < 0:
        errors.append("Phí vận chuyển (freight_value) không được nhỏ hơn 0 BRL.")
    elif freight_value > 1794.96:
        warnings.append(
            f"Phí vận chuyển ({freight_value:,.2f} BRL) vượt mức tối đa trong dữ liệu lịch sử (1,794.96 BRL)."
        )

    total_price = raw_input["total_price"]
    if total_price is None or total_price <= 0:
        errors.append("Tổng giá trị đơn hàng (total_price) phải lớn hơn 0 BRL.")
    elif total_price > 13440.0:
        warnings.append(
            f"Tổng giá trị đơn hàng ({total_price:,.2f} BRL) vượt mức tối đa trong dữ liệu lịch sử (13,440.00 BRL)."
        )

    return len(errors) == 0, errors, warnings


def build_order_dataframe(raw_input: Dict) -> pd.DataFrame:
    """Đưa dữ liệu đơn hàng về đúng DataFrame 1 dòng theo thứ tự cột FEATURES."""
    ordered_row = {
        "estimated_days": int(raw_input["estimated_days"]),
        "purchase_month": int(raw_input["purchase_month"]),
        "purchase_weekday": int(raw_input["purchase_weekday"]),
        "purchase_hour": int(raw_input["purchase_hour"]),
        "customer_state": str(raw_input["customer_state"]).strip().upper(),
        "item_count": int(raw_input["item_count"]),
        "freight_value": float(raw_input["freight_value"]),
        "total_price": float(raw_input["total_price"]),
    }
    return pd.DataFrame([ordered_row], columns=FEATURES)
