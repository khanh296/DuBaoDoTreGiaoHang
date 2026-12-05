"""Dịch vụ nạp 3 mô hình .pkl đã huấn luyện, đánh giá thực nghiệm và thực hiện dự đoán."""

from pathlib import Path
from typing import Dict, Optional, Tuple
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import streamlit as st

from src.config import (
    FEATURE_DESCRIPTIONS,
    FEATURES,
    MODEL_NAMES,
    MODEL_SPECS,
    MODELS_DIR,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
)
from src.data_loader import get_temporal_split
from src.preprocessing import build_order_dataframe, fit_preprocessor


class ModelLoadError(Exception):
    """Ngoại lệ khi thiếu file mô hình hoặc cấu trúc mô hình không khớp."""


@st.cache_resource(show_spinner="Đang nạp mô hình học máy đã huấn luyện...")
def load_trained_models(models_dir: Optional[str] = None) -> Dict[str, object]:
    """Tải trực tiếp 3 mô hình .pkl từ thư mục models/ mà không huấn luyện lại."""
    target_dir = Path(models_dir) if models_dir else MODELS_DIR
    loaded: Dict[str, object] = {}

    for model_name, spec in MODEL_SPECS.items():
        model_path = target_dir / spec["filename"]
        if not model_path.exists():
            raise ModelLoadError(
                f"Không tìm thấy file mô hình '{spec['filename']}' tại {model_path}."
            )
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                estimator = joblib.load(model_path)
        except Exception as exc:
            raise ModelLoadError(
                f"Không thể nạp mô hình '{spec['filename']}': {exc}"
            ) from exc

        if not hasattr(estimator, "predict"):
            raise ModelLoadError(
                f"Đối tượng trong '{spec['filename']}' không hỗ trợ phương thức predict()."
            )
        loaded[model_name] = estimator

    return loaded


@st.cache_resource(show_spinner="Đang khởi tạo bộ tiền xử lý chuẩn theo tập Train...")
def get_fitted_preprocessor(df: pd.DataFrame):
    """Tái dựng và cache ColumnTransformer đã fit trên đúng 80% Train theo thời gian."""
    train_df, _ = get_temporal_split(df)
    return fit_preprocessor(train_df[FEATURES])


def _aggregate_tree_importance(estimator, feature_names_out: np.ndarray) -> pd.Series:
    """Cộng gộp trọng số One-Hot của customer_state về 8 đặc trưng gốc như notebook gốc."""
    scores = pd.Series(estimator.feature_importances_, index=feature_names_out)
    aggregated = {col: float(scores.get(f"num__{col}", 0.0)) for col in NUMERIC_FEATURES}
    state_mask = scores.index.str.startswith("cat__customer_state_")
    aggregated["customer_state"] = float(scores[state_mask].sum())
    return pd.Series(aggregated).sort_values(ascending=False)


def _compute_regression_metrics(y_true: pd.Series, y_pred: np.ndarray) -> Dict[str, float]:
    """Tính đầy đủ MAE, MSE, RMSE, R² cho một tập dự đoán."""
    mse = float(mean_squared_error(y_true, y_pred))
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "MSE": mse,
        "RMSE": float(np.sqrt(mse)),
        "R2": float(r2_score(y_true, y_pred)),
    }


@st.cache_data(show_spinner="Đang tính toán chỉ số đánh giá thực tế từ các mô hình...")
def compute_model_artifacts(df: pd.DataFrame, models_dir: Optional[str] = None) -> Dict:
    """Tính toàn bộ bảng đánh giá, baseline, Feature Importance và hệ số Linear Regression từ dữ liệu & .pkl thật."""
    models = load_trained_models(models_dir)
    prep = get_fitted_preprocessor(df)

    train_df, test_df = get_temporal_split(df)
    X_train, y_train = train_df[FEATURES], train_df[TARGET_COLUMN]
    X_test, y_test = test_df[FEATURES], test_df[TARGET_COLUMN]

    X_train_t = prep.transform(X_train)
    X_test_t = prep.transform(X_test)
    feature_names_out = prep.get_feature_names_out()

    # Baseline luôn dự đoán 0 ngày trễ
    baseline_pred = np.zeros(len(y_test))
    baseline_metrics = _compute_regression_metrics(y_test, baseline_pred)
    baseline_metrics["Model"] = "Baseline (Dự đoán = 0)"

    late_mask = y_test > 0
    eval_rows = []

    for model_name in MODEL_NAMES:
        estimator = models[model_name]
        y_pred_train = np.maximum(0.0, estimator.predict(X_train_t))
        y_pred_test = np.maximum(0.0, estimator.predict(X_test_t))

        train_metrics = _compute_regression_metrics(y_train, y_pred_train)
        test_metrics = _compute_regression_metrics(y_test, y_pred_test)
        late_mae = (
            float(mean_absolute_error(y_test[late_mask], y_pred_test[late_mask]))
            if late_mask.any()
            else np.nan
        )

        eval_rows.append(
            {
                "Model": model_name,
                "Test_MAE": test_metrics["MAE"],
                "Test_MSE": test_metrics["MSE"],
                "Test_RMSE": test_metrics["RMSE"],
                "Test_R2": test_metrics["R2"],
                "Late_MAE": late_mae,
                "Train_MAE": train_metrics["MAE"],
                "Train_MSE": train_metrics["MSE"],
                "Train_RMSE": train_metrics["RMSE"],
                "Train_R2": train_metrics["R2"],
            }
        )

    metrics_df = pd.DataFrame(eval_rows)

    # Feature Importance từ Decision Tree và Random Forest
    dt_imp = _aggregate_tree_importance(
        models["Decision Tree Regressor"], feature_names_out
    )
    rf_imp = _aggregate_tree_importance(
        models["Random Forest Regressor"], feature_names_out
    )

    feature_importance_df = pd.DataFrame(
        {
            "Feature": list(FEATURE_DESCRIPTIONS.keys()),
            "Mo_ta": [FEATURE_DESCRIPTIONS[f] for f in FEATURE_DESCRIPTIONS],
            "Decision_Tree_pct": [dt_imp[f] * 100.0 for f in FEATURE_DESCRIPTIONS],
            "Random_Forest_pct": [rf_imp[f] * 100.0 for f in FEATURE_DESCRIPTIONS],
        }
    )
    feature_importance_df["TB_DT_RF_pct"] = (
        feature_importance_df["Decision_Tree_pct"]
        + feature_importance_df["Random_Forest_pct"]
    ) / 2.0
    feature_importance_df = feature_importance_df.sort_values(
        "Random_Forest_pct", ascending=False
    ).reset_index(drop=True)

    # Chi tiết 27 bang trong Random Forest
    rf_raw = pd.Series(
        models["Random Forest Regressor"].feature_importances_,
        index=feature_names_out,
    )
    rf_state_series = (
        rf_raw[rf_raw.index.str.startswith("cat__customer_state_")] * 100.0
    )
    rf_state_series.index = rf_state_series.index.str.replace(
        "cat__customer_state_", "", regex=False
    )
    rf_state_df = (
        rf_state_series.sort_values(ascending=False)
        .reset_index()
        .rename(columns={"index": "State", 0: "Importance_pct"})
    )

    # Hệ số hồi quy chuẩn hóa của Linear Regression
    lr_est = models["Linear Regression"]
    X_train_dense = X_train_t.toarray() if hasattr(X_train_t, "toarray") else X_train_t
    feature_stds = np.std(X_train_dense, axis=0)
    lr_coef_df = pd.DataFrame(
        {
            "Feature_encoded": feature_names_out,
            "Coef_goc": lr_est.coef_,
            "Std_X_train": feature_stds,
            "Std_Coef": lr_est.coef_ * feature_stds,
            "Abs_Std_Coef": np.abs(lr_est.coef_ * feature_stds),
        }
    ).sort_values("Abs_Std_Coef", ascending=False).reset_index(drop=True)

    return {
        "split_info": {
            "train_count": int(len(train_df)),
            "test_count": int(len(test_df)),
            "train_mean_delay": float(y_train.mean()),
            "test_mean_delay": float(y_test.mean()),
            "train_late_rate": float((y_train > 0).mean() * 100.0),
            "test_late_rate": float((y_test > 0).mean() * 100.0),
            "train_end": str(train_df["order_purchase_timestamp"].max()),
            "test_start": str(test_df["order_purchase_timestamp"].min()),
        },
        "metrics_df": metrics_df,
        "baseline": baseline_metrics,
        "feature_importance_df": feature_importance_df,
        "rf_state_df": rf_state_df,
        "lr_coef_df": lr_coef_df,
        "lr_intercept": float(lr_est.intercept_),
    }


def predict_delay(
    raw_input: Dict,
    model_name: str,
    df: pd.DataFrame,
    models_dir: Optional[str] = None,
) -> Dict:
    """Tiền xử lý 1 đơn hàng đúng 34 đặc trưng và dự đoán độ trễ bằng mô hình được chọn."""
    if model_name not in MODEL_SPECS:
        raise ValueError(f"Mô hình không hợp lệ: {model_name}")

    models = load_trained_models(models_dir)
    prep = get_fitted_preprocessor(df)
    order_df = build_order_dataframe(raw_input)
    order_transformed = prep.transform(order_df)

    all_predictions: Dict[str, float] = {}
    for name in MODEL_NAMES:
        raw_pred = float(models[name].predict(order_transformed)[0])
        all_predictions[name] = max(0.0, raw_pred)

    chosen_pred = all_predictions[model_name]
    rounded_days = int(round(chosen_pred))
    is_late = chosen_pred >= 0.5

    return {
        "selected_model": model_name,
        "predicted_delay_days": chosen_pred,
        "rounded_delay_days": rounded_days,
        "is_late_classified": is_late,
        "classification_label": "Giao trễ" if is_late else "Giao đúng hạn",
        "all_predictions": all_predictions,
        "input_df": order_df,
        "transformed_feature_count": int(order_transformed.shape[1]),
    }
