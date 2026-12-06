"""Cấu hình trung tâm cho ứng dụng Streamlit dự báo độ trễ giao hàng."""

from pathlib import Path

APP_DIR = Path(__file__).resolve().parent.parent
BASE_DIR = APP_DIR.parent
DATA_PATH = BASE_DIR / "data" / "processed" / "delivery_clean.csv"
MODELS_DIR = BASE_DIR / "models"

MODEL_SPECS = {
    "Random Forest Regressor": {
        "filename": "random_forest.pkl",
        "short_name": "Random Forest",
        "hyperparams": "n_estimators=100, max_depth=12, min_samples_leaf=30, max_features=0.6 + TransformedTargetRegressor(log1p/expm1)",
        "summary": (
            "Mô hình tập hợp 100 cây quyết định kết hợp biến đổi mục tiêu log1p/expm1 và "
            "giới hạn min_samples_leaf=30, max_features=0.6 giúp chống overfit ngoại lai; "
            "đạt RMSE, R² và RMSLE tốt nhất trong 3 mô hình và vượt trội Baseline (= 0)."
        ),
        "color": "#1D4ED8",
    },
    "Decision Tree Regressor": {
        "filename": "decision_tree.pkl",
        "short_name": "Decision Tree",
        "hyperparams": "max_depth=6, min_samples_leaf=100 + TransformedTargetRegressor(log1p/expm1)",
        "summary": (
            "Mô hình cây quyết định hồi quy nắm bắt quan hệ phi tuyến theo mùa vụ và khu vực; "
            "tăng min_samples_leaf=100 cùng biến đổi log1p giúp giảm gần 50% MAE và vượt Baseline về RMSE, R², RMSLE."
        ),
        "color": "#3B82F6",
    },
    "Linear Regression": {
        "filename": "linear_regression.pkl",
        "short_name": "Linear Regression",
        "hyperparams": "Ridge(alpha=50.0) + StandardScaler + log1p(freight, price) + OneHot(state, month, weekday) + log1p/expm1",
        "summary": (
            "Mô hình hồi quy tuyến tính điều chuẩn L2 (Ridge) kết hợp chuẩn hóa thang đo, "
            "mã hóa One-Hot cho biến chu kỳ thời gian và biến đổi log1p giúp giảm gần 69% MAE "
            "(từ 1.013 xuống 0.316 ngày) và vượt Baseline về RMSE, R²."
        ),
        "color": "#64748B",
    },
}

MODEL_NAMES = list(MODEL_SPECS.keys())

REQUIRED_COLUMNS = [
    "order_id",
    "order_purchase_timestamp",
    "estimated_days",
    "purchase_month",
    "purchase_weekday",
    "purchase_hour",
    "customer_state",
    "item_count",
    "freight_value",
    "total_price",
    "delay_days",
]

FEATURES = [
    "estimated_days",
    "purchase_month",
    "purchase_weekday",
    "purchase_hour",
    "customer_state",
    "item_count",
    "freight_value",
    "total_price",
]

NUMERIC_FEATURES = [
    "estimated_days",
    "purchase_month",
    "purchase_weekday",
    "purchase_hour",
    "item_count",
    "freight_value",
    "total_price",
]

CATEGORY_FEATURES = ["customer_state"]
TARGET_COLUMN = "delay_days"
TRAIN_SPLIT_RATIO = 0.8

BRAZIL_STATES = {
    "AC": "Acre",
    "AL": "Alagoas",
    "AM": "Amazonas",
    "AP": "Amapá",
    "BA": "Bahia",
    "CE": "Ceará",
    "DF": "Distrito Federal",
    "ES": "Espírito Santo",
    "GO": "Goiás",
    "MA": "Maranhão",
    "MG": "Minas Gerais",
    "MS": "Mato Grosso do Sul",
    "MT": "Mato Grosso",
    "PA": "Pará",
    "PB": "Paraíba",
    "PE": "Pernambuco",
    "PI": "Piauí",
    "PR": "Paraná",
    "RJ": "Rio de Janeiro",
    "RN": "Rio Grande do Norte",
    "RO": "Rondônia",
    "RR": "Roraima",
    "RS": "Rio Grande do Sul",
    "SC": "Santa Catarina",
    "SE": "Sergipe",
    "SP": "São Paulo",
    "TO": "Tocantins",
}

WEEKDAY_LABELS = {
    0: "Thứ 2",
    1: "Thứ 3",
    2: "Thứ 4",
    3: "Thứ 5",
    4: "Thứ 6",
    5: "Thứ 7",
    6: "Chủ nhật",
}

FEATURE_DESCRIPTIONS = {
    "estimated_days": "Số ngày giao hàng dự kiến (từ ngày đặt đến ngày hẹn giao)",
    "purchase_month": "Tháng đặt hàng (1–12)",
    "purchase_weekday": "Thứ đặt hàng trong tuần (0 = Thứ 2 … 6 = Chủ nhật)",
    "purchase_hour": "Giờ đặt hàng trong ngày (0–23)",
    "customer_state": "Bang của khách hàng tại Brazil (27 bang)",
    "item_count": "Số lượng sản phẩm trong đơn hàng",
    "freight_value": "Tổng phí vận chuyển (BRL)",
    "total_price": "Tổng giá trị hàng hóa của đơn hàng (BRL)",
}

COLUMN_DESCRIPTIONS = {
    "order_id": "Mã định danh duy nhất của đơn hàng",
    "order_purchase_timestamp": "Thời điểm khách hàng đặt đơn",
    **FEATURE_DESCRIPTIONS,
    "delay_days": "Biến mục tiêu: số ngày giao trễ thực tế (ngày, >= 0)",
}

PALETTE = {
    "primary": "#1D4ED8",
    "blue": "#2563EB",
    "blue_light": "#60A5FA",
    "blue_pale": "#DBEAFE",
    "slate": "#475569",
    "gray": "#94A3B8",
    "gray_light": "#E2E8F0",
    "bg": "#F8FAFC",
    "white": "#FFFFFF",
    "text": "#0F172A",
    "success": "#0F766E",
    "warning": "#D97706",
    "danger": "#DC2626",
}

PROJECT_INFO = {
    "title": "Ứng dụng thuật toán học máy trong dự báo độ trễ giao hàng",
    "subtitle": "Đồ án mini ngành Khoa học dữ liệu — Bộ dữ liệu thương mại điện tử Olist (Brazil)",
    "course": "Đồ án môn học / Đồ án mini — Khoa học dữ liệu",
    "instructor": "[Chưa cung cấp — cập nhật trong streamlit_app/src/config.py]",
    "team_members": [
        {
            "name": "Phạm Văn Khánh",
            "student_id": "2421050197",
            "role": "Tiền xử lý dữ liệu, EDA & Huấn luyện mô hình",
        },
        {
            "name": "Đào Quang Trường",
            "student_id": "2421050102",
            "role": "Đánh giá mô hình & Xây dựng ứng dụng Streamlit",
        },
        {
            "name": "Lưu Quang Hiển",
            "student_id": "2421050109",
            "role": "Đánh giá mô hình & Xây dựng ứng dụng Streamlit",
        },
    ],
}
