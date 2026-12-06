"""Dịch vụ nạp 3 Pipeline mô hình .pkl đã huấn luyện, đánh giá thực nghiệm và thực hiện dự đoán."""

from pathlib import Path
from typing import Dict, Optional
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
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


def _patch_sklearn_compatibility(estimator) -> None:
    """Đảm bảo tương thích ngược khi nạp .pkl từ scikit-learn cũ (vd: 1.7.x trên 1.9.x)."""
    visited = set()

    def _walk(obj) -> None:
        if obj is None or id(obj) in visited:
            return
        visited.add(id(obj))

        if isinstance(obj, SimpleImputer):
            # scikit-learn <= 1.7 lưu _fit_dtype; scikit-learn >= 1.8 đọc _fill_dtype khi transform()
            if not hasattr(obj, "_fill_dtype") and hasattr(obj, "_fit_dtype"):
                obj._fill_dtype = obj._fit_dtype
            elif not hasattr(obj, "_fit_dtype") and hasattr(obj, "_fill_dtype"):
                obj._fit_dtype = obj._fill_dtype
            elif not hasattr(obj, "_fill_dtype") and hasattr(obj, "statistics_"):
                obj._fill_dtype = obj.statistics_.dtype

        if isinstance(obj, Pipeline):
            for _, step in getattr(obj, "steps", []):
                _walk(step)

        if isinstance(obj, ColumnTransformer):
            if hasattr(obj, "transformers_"):
                for _, tr, _ in obj.transformers_:
                    _walk(tr)
            elif hasattr(obj, "transformers"):
                for _, tr, _ in obj.transformers:
                    _walk(tr)

        if hasattr(obj, "transformer_list"):
            for _, tr in getattr(obj, "transformer_list", []):
                _walk(tr)

        if isinstance(obj, TransformedTargetRegressor):
            _walk(getattr(obj, "regressor_", None))
            _walk(getattr(obj, "regressor", None))
            _walk(getattr(obj, "transformer_", None))

        for attr in ("estimator_", "estimator"):
            if hasattr(obj, attr):
                _walk(getattr(obj, attr))

    _walk(estimator)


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
        _patch_sklearn_compatibility(estimator)
        loaded[model_name] = estimator

    return loaded


@st.cache_resource(show_spinner="Đang khởi tạo bộ tiền xử lý chuẩn theo tập Train...")
def get_fitted_preprocessor(df: pd.DataFrame):
    """Tái dựng bộ tiền xử lý dự phòng khi nạp file .pkl dạng estimator trần (legacy)."""
    train_df, _ = get_temporal_split(df)
    return fit_preprocessor(train_df[FEATURES])


def _unwrap_inner_estimator(model_obj):
    """Lấy bộ ước lượng lõi bên trong Pipeline và/hoặc TransformedTargetRegressor."""
    step = model_obj.named_steps["model"] if isinstance(model_obj, Pipeline) else model_obj
    return getattr(step, "regressor_", step)


def _get_prep_and_features(model_obj, fallback_prep):
    """Trả về ColumnTransformer và danh sách tên cột sau tiền xử lý của mô hình."""
    prep = model_obj.named_steps["prep"] if isinstance(model_obj, Pipeline) else fallback_prep
    return prep, prep.get_feature_names_out()


def _predict_with_model(model_obj, X_df: pd.DataFrame, fallback_prep) -> np.ndarray:
    """Dự đoán với Pipeline hoàn chỉnh hoặc fallback sang bộ tiền xử lý ngoài nếu là estimator trần."""
    if isinstance(model_obj, Pipeline):
        raw_pred = model_obj.predict(X_df)
    else:
        raw_pred = model_obj.predict(fallback_prep.transform(X_df))
    return np.maximum(0.0, np.asarray(raw_pred, dtype=float))


def _aggregate_tree_importance(model_obj, fallback_prep) -> pd.Series:
    """Cộng gộp trọng số One-Hot của customer_state về 8 đặc trưng gốc."""
    _, feature_names_out = _get_prep_and_features(model_obj, fallback_prep)
    estimator = _unwrap_inner_estimator(model_obj)
    scores = pd.Series(estimator.feature_importances_, index=feature_names_out)

    aggregated = {}
    for col in NUMERIC_FEATURES:
        val = float(scores.get(f"num__{col}", 0.0))
        if val == 0.0:
            cat_mask = scores.index.str.startswith(f"cat__{col}_")
            if cat_mask.any():
                val = float(scores[cat_mask].sum())
        aggregated[col] = val

    state_mask = scores.index.str.startswith("cat__customer_state_")
    aggregated["customer_state"] = float(scores[state_mask].sum())
    return pd.Series(aggregated).sort_values(ascending=False)


def _compute_regression_metrics(y_true: pd.Series, y_pred: np.ndarray) -> Dict[str, float]:
    """Tính đầy đủ MAE, MSE, RMSE, R², RMSLE cho một tập dự đoán."""
    y_pred_nonneg = np.maximum(0.0, y_pred)
    mse = float(mean_squared_error(y_true, y_pred_nonneg))
    rmsle = float(
        np.sqrt(mean_squared_error(np.log1p(y_true), np.log1p(y_pred_nonneg)))
    )
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred_nonneg)),
        "MSE": mse,
        "RMSE": float(np.sqrt(mse)),
        "R2": float(r2_score(y_true, y_pred_nonneg)),
        "RMSLE": rmsle,
    }


def _get_fallback_preprocessor(models: Dict[str, object], df: pd.DataFrame):
    """Chỉ tái dựng bộ tiền xử lý ngoài nếu có mô hình legacy không phải Pipeline."""
    if all(isinstance(model_obj, Pipeline) for model_obj in models.values()):
        return None
    return get_fitted_preprocessor(df)


@st.cache_data(show_spinner="Đang tính toán chỉ số đánh giá thực tế từ các mô hình...")
def compute_model_artifacts(df: pd.DataFrame, models_dir: Optional[str] = None) -> Dict:
    """Tính toàn bộ bảng đánh giá, baseline, Feature Importance và hệ số Linear Regression từ dữ liệu & .pkl thật."""
    models = load_trained_models(models_dir)
    fallback_prep = _get_fallback_preprocessor(models, df)

    train_df, test_df = get_temporal_split(df)
    X_train, y_train = train_df[FEATURES], train_df[TARGET_COLUMN]
    X_test, y_test = test_df[FEATURES], test_df[TARGET_COLUMN]

    # Baseline luôn dự đoán 0 ngày trễ
    baseline_pred = np.zeros(len(y_test))
    baseline_metrics = _compute_regression_metrics(y_test, baseline_pred)
    baseline_metrics["Model"] = "Baseline (Dự đoán = 0)"

    late_mask = y_test > 0
    eval_rows = []

    for model_name in MODEL_NAMES:
        model_obj = models[model_name]
        y_pred_train = _predict_with_model(model_obj, X_train, fallback_prep)
        y_pred_test = _predict_with_model(model_obj, X_test, fallback_prep)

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
                "Test_RMSLE": test_metrics["RMSLE"],
                "Late_MAE": late_mae,
                "Train_MAE": train_metrics["MAE"],
                "Train_MSE": train_metrics["MSE"],
                "Train_RMSE": train_metrics["RMSE"],
                "Train_R2": train_metrics["R2"],
                "Train_RMSLE": train_metrics["RMSLE"],
            }
        )

    metrics_df = pd.DataFrame(eval_rows)

    # Feature Importance từ Decision Tree và Random Forest
    dt_imp = _aggregate_tree_importance(models["Decision Tree Regressor"], fallback_prep)
    rf_imp = _aggregate_tree_importance(models["Random Forest Regressor"], fallback_prep)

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
    rf_model = models["Random Forest Regressor"]
    _, rf_feature_names = _get_prep_and_features(rf_model, fallback_prep)
    rf_est = _unwrap_inner_estimator(rf_model)
    rf_raw = pd.Series(rf_est.feature_importances_, index=rf_feature_names)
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

    # Hệ số hồi quy chuẩn hóa của Linear Regression (Ridge trên thang log1p)
    lr_model = models["Linear Regression"]
    lr_prep, lr_feature_names = _get_prep_and_features(lr_model, fallback_prep)
    lr_est = _unwrap_inner_estimator(lr_model)
    X_train_lr = lr_prep.transform(X_train)
    X_train_dense = X_train_lr.toarray() if hasattr(X_train_lr, "toarray") else X_train_lr
    feature_stds = np.std(X_train_dense, axis=0)
    lr_coef_df = pd.DataFrame(
        {
            "Feature_encoded": lr_feature_names,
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
    """Tiền xử lý 1 đơn hàng qua Pipeline đã huấn luyện và dự đoán độ trễ."""
    if model_name not in MODEL_SPECS:
        raise ValueError(f"Mô hình không hợp lệ: {model_name}")

    models = load_trained_models(models_dir)
    fallback_prep = _get_fallback_preprocessor(models, df)
    order_df = build_order_dataframe(raw_input)

    all_predictions: Dict[str, float] = {}
    for name in MODEL_NAMES:
        pred_arr = _predict_with_model(models[name], order_df, fallback_prep)
        all_predictions[name] = float(pred_arr[0])

    chosen_model = models[model_name]
    _, chosen_features = _get_prep_and_features(chosen_model, fallback_prep)

    chosen_pred = all_predictions[model_name]
    rounded_days = int(chosen_pred + 0.5)
    is_late = chosen_pred >= 0.5

    return {
        "selected_model": model_name,
        "predicted_delay_days": chosen_pred,
        "rounded_delay_days": rounded_days,
        "is_late_classified": is_late,
        "classification_label": "Giao trễ" if is_late else "Giao đúng hạn",
        "all_predictions": all_predictions,
        "input_df": order_df,
        "transformed_feature_count": int(len(chosen_features)),
    }
