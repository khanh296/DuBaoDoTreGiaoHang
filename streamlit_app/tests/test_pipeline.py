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
    compute_model_artifacts,
    load_trained_models,
    predict_delay,
)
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
        self.assertAlmostEqual(metrics.loc["Decision Tree Regressor", "Test_MAE"], 0.632, places=3)
        self.assertAlmostEqual(metrics.loc["Decision Tree Regressor", "Test_RMSE"], 2.099, places=3)
        self.assertAlmostEqual(metrics.loc["Decision Tree Regressor", "Test_R2"], -0.071, places=3)

        self.assertAlmostEqual(metrics.loc["Random Forest Regressor", "Test_MAE"], 0.698, places=3)
        self.assertAlmostEqual(metrics.loc["Random Forest Regressor", "Test_RMSE"], 2.137, places=3)
        self.assertAlmostEqual(metrics.loc["Random Forest Regressor", "Test_R2"], -0.110, places=3)

        self.assertAlmostEqual(metrics.loc["Linear Regression", "Test_MAE"], 1.013, places=3)
        self.assertAlmostEqual(metrics.loc["Linear Regression", "Test_RMSE"], 2.193, places=3)
        self.assertAlmostEqual(metrics.loc["Linear Regression", "Test_R2"], -0.169, places=3)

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

        res = predict_delay(sample, "Decision Tree Regressor", self.df)
        self.assertEqual(res["transformed_feature_count"], 34)
        self.assertAlmostEqual(res["predicted_delay_days"], 0.4224, places=3)
        self.assertEqual(res["classification_label"], "Giao đúng hạn")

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

        for page_name in [
            "Data Exploration (Khám phá dữ liệu)",
            "Machine Learning Models (Mô hình học máy)",
            "Delivery Prediction (Dự đoán độ trễ)",
            "About (Giới thiệu)",
        ]:
            at.sidebar.radio[0].set_value(page_name).run()
            self.assertFalse(at.exception, msg=f"Exception on {page_name}: {at.exception}")
            self.assertFalse(at.error, msg=f"Error on {page_name}: {at.error}")

        at.sidebar.radio[0].set_value("Delivery Prediction (Dự đoán độ trễ)").run()
        predict_btn = [b for b in at.button if b.label == "Dự đoán"][0]
        predict_btn.click().run()
        self.assertFalse(at.exception)
        self.assertFalse(at.error)

        total_price_input = [n for n in at.number_input if "total_price" in n.label][0]
        total_price_input.set_value(0.0).run()
        predict_btn = [b for b in at.button if b.label == "Dự đoán"][0]
        predict_btn.click().run()
        self.assertFalse(at.exception)
        self.assertGreaterEqual(len(at.error), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
