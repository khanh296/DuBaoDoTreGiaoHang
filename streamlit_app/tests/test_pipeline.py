"""Kiểm thử tự động cho dữ liệu, tiền xử lý 34 đặc trưng, mô hình .pkl và biểu đồ."""

import sys
from pathlib import Path
import unittest

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

APP_DIR = Path(__file__).resolve().parent.parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from src.charts import (  # noqa: E402
    plot_correlation_heatmap,
    plot_delay_distribution,
    plot_feature_importance_comparison,
    plot_lr_coefficients,
    plot_model_metrics_comparison,
    plot_monthly_delay,
    plot_ontime_vs_late,
    plot_rf_top_states_importance,
    plot_scatter_relationship,
    plot_time_patterns,
    plot_top_states_delay,
    plot_train_vs_test_and_late,
)
from src.data_loader import (  # noqa: E402
    DatasetLoadError,
    compute_kpis,
    get_temporal_split,
    load_delivery_data,
)
from src.model_service import (  # noqa: E402
    ModelLoadError,
    _patch_sklearn_compatibility,
    compute_model_artifacts,
    load_trained_models,
    predict_delay,
)
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
import numpy as np  # noqa: E402
from src.preprocessing import validate_order_input  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402


class TestDeliveryDelayApp(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.df = load_delivery_data()
        cls.artifacts = compute_model_artifacts(cls.df)

    def test_dataset_shape_and_kpis(self) -> None:
        self.assertEqual(self.df.shape, (96470, 11))
        kpis = compute_kpis(self.df)
        self.assertEqual(kpis["total_orders"], 96470)
        self.assertEqual(kpis["late_orders"], 6534)
        self.assertAlmostEqual(kpis["late_rate_pct"], 6.773, places=2)
        self.assertAlmostEqual(kpis["mean_delay_all"], 0.7193, places=3)

    def test_temporal_split(self) -> None:
        train_df, test_df = get_temporal_split(self.df)
        self.assertEqual(len(train_df), 77176)
        self.assertEqual(len(test_df), 19294)

    def test_models_load_and_metrics_match_notebook(self) -> None:
        models = load_trained_models()
        self.assertEqual(len(models), 3)

        metrics = self.artifacts["metrics_df"].set_index("Model")
        baseline = self.artifacts["baseline"]

        self.assertAlmostEqual(metrics.loc["Random Forest Regressor", "Test_MAE"], 0.3194, places=3)
        self.assertAlmostEqual(metrics.loc["Random Forest Regressor", "Test_RMSE"], 2.0286, places=3)
        self.assertAlmostEqual(metrics.loc["Random Forest Regressor", "Test_R2"], -0.0004, places=3)

        self.assertAlmostEqual(metrics.loc["Decision Tree Regressor", "Test_MAE"], 0.3186, places=3)
        self.assertAlmostEqual(metrics.loc["Decision Tree Regressor", "Test_RMSE"], 2.0308, places=3)
        self.assertAlmostEqual(metrics.loc["Decision Tree Regressor", "Test_R2"], -0.0026, places=3)

        self.assertAlmostEqual(metrics.loc["Linear Regression", "Test_MAE"], 0.3156, places=3)
        self.assertAlmostEqual(metrics.loc["Linear Regression", "Test_RMSE"], 2.0298, places=3)
        self.assertAlmostEqual(metrics.loc["Linear Regression", "Test_R2"], -0.0015, places=3)

        # Tất cả 3 mô hình sau cải tiến đều phải thắng Baseline (= 0) về RMSE và R²
        for mname in ["Random Forest Regressor", "Decision Tree Regressor", "Linear Regression"]:
            self.assertLess(metrics.loc[mname, "Test_RMSE"], baseline["RMSE"])
            self.assertGreater(metrics.loc[mname, "Test_R2"], baseline["R2"])

    def test_prediction_matches_notebook_sample(self) -> None:
        sample = {
            "estimated_days": 10,
            "purchase_month": 10,
            "purchase_weekday": 2,
            "purchase_hour": 14,
            "customer_state": "SP",
            "item_count": 2,
            "freight_value": 30.0,
            "total_price": 200.0,
        }
        is_valid, errors, warnings = validate_order_input(sample)
        self.assertTrue(is_valid)
        self.assertEqual(errors, [])
        self.assertEqual(warnings, [])

        res_rf = predict_delay(sample, "Random Forest Regressor", self.df)
        self.assertEqual(res_rf["transformed_feature_count"], 34)
        self.assertAlmostEqual(res_rf["predicted_delay_days"], 0.160, places=2)
        self.assertEqual(res_rf["classification_label"], "Giao đúng hạn")

        res_lr = predict_delay(sample, "Linear Regression", self.df)
        self.assertEqual(res_lr["transformed_feature_count"], 51)
        self.assertAlmostEqual(res_lr["predicted_delay_days"], 0.099, places=2)

        res_dt = predict_delay(sample, "Decision Tree Regressor", self.df)
        self.assertEqual(res_dt["transformed_feature_count"], 34)
        self.assertAlmostEqual(res_dt["predicted_delay_days"], 0.223, places=2)

        # Kiểm chứng độ nhạy rủi ro: đơn RJ tháng 3 phải dự báo trễ cao hơn hẳn đơn SP tháng 7
        safe_order = {
            "estimated_days": 15, "purchase_month": 7, "purchase_weekday": 1, "purchase_hour": 10,
            "customer_state": "SP", "item_count": 1, "freight_value": 12.5, "total_price": 69.9,
        }
        risky_order = {
            "estimated_days": 12, "purchase_month": 3, "purchase_weekday": 4, "purchase_hour": 20,
            "customer_state": "RJ", "item_count": 2, "freight_value": 55.0, "total_price": 320.0,
        }
        pred_safe = predict_delay(safe_order, "Random Forest Regressor", self.df)["predicted_delay_days"]
        pred_risky = predict_delay(risky_order, "Random Forest Regressor", self.df)["predicted_delay_days"]
        self.assertGreater(pred_risky, pred_safe * 5.0)

    def test_sklearn_compat_patch_for_legacy_imputer(self) -> None:
        imp = SimpleImputer(strategy="median")
        X = np.array([[1.0], [2.0], [np.nan]])
        imp.fit(X)
        if hasattr(imp, "_fill_dtype"):
            imp._fit_dtype = imp._fill_dtype
            delattr(imp, "_fill_dtype")
        pipe = Pipeline([("prep", ColumnTransformer([("num", imp, [0])]))])
        _patch_sklearn_compatibility(pipe)
        self.assertTrue(hasattr(imp, "_fill_dtype"))
        transformed = imp.transform(np.array([[np.nan]]))
        self.assertAlmostEqual(float(transformed[0, 0]), 1.5, places=4)

    def test_input_validation_errors(self) -> None:
        bad_input = {
            "estimated_days": 0,
            "purchase_month": 13,
            "purchase_weekday": 9,
            "purchase_hour": 25,
            "customer_state": "XX",
            "item_count": 0,
            "freight_value": -5.0,
            "total_price": 0.0,
        }
        is_valid, errors, _ = validate_order_input(bad_input)
        self.assertFalse(is_valid)
        self.assertEqual(len(errors), 8)

    def test_missing_file_error_handling(self) -> None:
        with self.assertRaises(DatasetLoadError):
            load_delivery_data("non_existent_file.csv")
        with self.assertRaises(ModelLoadError):
            load_trained_models("non_existent_models_dir")

    def test_all_charts_render(self) -> None:
        figs = [
            plot_ontime_vs_late(self.df),
            plot_monthly_delay(self.df),
            plot_top_states_delay(self.df),
            plot_delay_distribution(self.df),
            plot_time_patterns(self.df),
            plot_correlation_heatmap(self.df),
            plot_scatter_relationship(self.df, "freight_value", "Phí vận chuyển"),
            plot_model_metrics_comparison(self.artifacts["metrics_df"], self.artifacts["baseline"]),
            plot_train_vs_test_and_late(self.artifacts["metrics_df"]),
            plot_feature_importance_comparison(self.artifacts["feature_importance_df"]),
            plot_rf_top_states_importance(self.artifacts["rf_state_df"]),
            plot_lr_coefficients(self.artifacts["lr_coef_df"]),
        ]
        for fig in figs:
            self.assertIsNotNone(fig)
            plt.close(fig)

    def test_streamlit_all_pages_and_prediction_ui(self) -> None:
        at = AppTest.from_file(str(APP_DIR / "app.py"), default_timeout=30)
        at.run()
        self.assertFalse(at.exception)

        # Kiểm tra Sidebar mới: không còn khung tiêu đề cũ, không còn 2 dòng caption cuối,
        # có expander "Điều hướng trang" và nút About độc lập
        sidebar_markdown = "\n".join(m.value for m in at.sidebar.markdown)
        self.assertNotIn("sidebar-brand", sidebar_markdown)
        self.assertNotIn("Dự báo độ trễ giao hàng", sidebar_markdown)
        self.assertEqual(len(at.sidebar.caption), 0)
        self.assertEqual(len(at.sidebar.radio), 0)
        self.assertEqual(len(at.sidebar.expander), 1)
        self.assertEqual(at.sidebar.expander[0].label, "Điều hướng trang")

        # Kiểm tra chuyển trang mượt mà giữa 4 trang chính và nút About độc lập
        nav_keys_and_pages = [
            ("nav_btn_Data Exploration (Khám phá dữ liệu)", "Data Exploration (Khám phá dữ liệu)"),
            ("nav_btn_Machine Learning Models (Mô hình học máy)", "Machine Learning Models (Mô hình học máy)"),
            ("nav_btn_Delivery Prediction (Dự đoán độ trễ)", "Delivery Prediction (Dự đoán độ trễ)"),
            ("nav_btn_about", "About (Giới thiệu)"),
            ("nav_btn_Dashboard (Tổng quan)", "Dashboard (Tổng quan)"),
            ("nav_btn_Delivery Prediction (Dự đoán độ trễ)", "Delivery Prediction (Dự đoán độ trễ)"),
        ]
        for btn_key, expected_page in nav_keys_and_pages:
            btn = [b for b in at.sidebar.button if b.key == btn_key][0]
            btn.click().run()
            self.assertFalse(at.exception, msg=f"Exception on {expected_page}: {at.exception}")
            self.assertFalse(at.error, msg=f"Error on {expected_page}: {at.error}")
            self.assertEqual(at.session_state["active_page"], expected_page)

        # Dự đoán đơn 1 (mẫu chuẩn SP - T10) -> tự động lưu vào lịch sử
        predict_btn = [b for b in at.button if b.label == "Dự đoán"][0]
        predict_btn.click().run()
        self.assertFalse(at.exception)
        self.assertFalse(at.error)
        self.assertEqual(len(at.session_state["prediction_history"]), 1)
        first_rec = at.session_state["prediction_history"][0]
        self.assertEqual(first_rec["status_label"], "Đúng hạn")
        self.assertTrue(bool(first_rec["timestamp"]))

        # Chọn mẫu rủi ro cao (RJ - T3) và dự đoán đơn 2 -> lịch sử có 2 đơn để so sánh
        preset_rj_btn = [b for b in at.button if "RJ - T3" in b.label][0]
        preset_rj_btn.click().run()
        model_select = [s for s in at.selectbox if s.label == "Mô hình sử dụng"][0]
        model_select.select("Decision Tree Regressor").run()
        predict_btn = [b for b in at.button if b.label == "Dự đoán"][0]
        predict_btn.click().run()
        self.assertFalse(at.exception)
        self.assertFalse(at.error)
        self.assertEqual(len(at.session_state["prediction_history"]), 2)
        self.assertEqual(at.session_state["prediction_history"][0]["selected_model"], "Decision Tree Regressor")
        self.assertEqual(at.session_state["prediction_history"][0]["status_label"], "Có nguy cơ trễ")

        # Xóa 1 đơn lẻ từ lịch sử
        del_one_btn = [b for b in at.button if b.key == f"btn_del_hist_{first_rec['id']}"][0]
        del_one_btn.click().run()
        self.assertFalse(at.exception)
        self.assertEqual(len(at.session_state["prediction_history"]), 1)

        # Xóa toàn bộ lịch sử
        clear_all_btn = [b for b in at.button if b.key == "btn_clear_all_history"][0]
        clear_all_btn.click().run()
        self.assertFalse(at.exception)
        self.assertEqual(len(at.session_state["prediction_history"]), 0)

        # Kiểm tra validation đầu vào sai không làm sập app và không thêm vào lịch sử
        total_price_input = [n for n in at.number_input if n.key == "pred_total_price"][0]
        total_price_input.set_value(0.0).run()
        predict_btn = [b for b in at.button if b.label == "Dự đoán"][0]
        predict_btn.click().run()
        self.assertFalse(at.exception)
        self.assertGreaterEqual(len(at.error), 1)
        self.assertEqual(len(at.session_state["prediction_history"]), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
