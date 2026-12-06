"""Module vẽ biểu đồ Matplotlib & Seaborn đồng nhất tông xanh dương - trắng - xám."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import MODEL_SPECS, NUMERIC_FEATURES, PALETTE, WEEKDAY_LABELS


def _apply_chart_theme() -> None:
    """Thiết lập cấu hình Matplotlib/Seaborn hỗ trợ tiếng Việt và nền sáng sạch."""
    sns.set_theme(style="whitegrid")
    plt.rcParams.update(
        {
            "font.sans-serif": ["DejaVu Sans"],
            "axes.unicode_minus": False,
            "axes.facecolor": PALETTE["white"],
            "figure.facecolor": PALETTE["white"],
            "axes.edgecolor": PALETTE["gray_light"],
            "axes.linewidth": 0.9,
            "grid.color": "#E2E8F0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
        }
    )


def _style_axis(ax: plt.Axes) -> None:
    """Ẩn viền trên và phải cho biểu đồ tối giản."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_ontime_vs_late(df: pd.DataFrame) -> plt.Figure:
    """Biểu đồ số lượng và tỷ lệ đơn hàng đúng hạn vs giao trễ."""
    _apply_chart_theme()
    is_late = df["delay_days"] > 0
    counts = is_late.value_counts().reindex([False, True], fill_value=0)
    labels = ["Đúng hạn (0 ngày)", "Giao trễ (> 0 ngày)"]
    colors = [PALETTE["blue"], PALETTE["warning"]]

    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    bars = ax.bar(labels, counts.values, color=colors, width=0.5, edgecolor="#CBD5E1")
    ax.set_title("Phân bố đơn hàng đúng hạn và giao trễ")
    ax.set_ylabel("Số lượng đơn hàng")
    max_val = max(int(counts.max()), 1)
    ax.set_ylim(0, max_val * 1.18)

    total = max(len(df), 1)
    for bar in bars:
        val = bar.get_height()
        pct = (val / total) * 100.0
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + max_val * 0.02,
            f"{int(val):,} đơn\n({pct:.2f}%)",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
            color=PALETTE["text"],
        )

    _style_axis(ax)
    fig.tight_layout()
    return fig


def plot_monthly_delay(df: pd.DataFrame) -> plt.Figure:
    """Biểu đồ độ trễ giao hàng trung bình theo tháng đặt hàng."""
    _apply_chart_theme()
    monthly = df.groupby("purchase_month")["delay_days"].mean().reindex(range(1, 13))
    overall_mean = float(df["delay_days"].mean()) if len(df) > 0 else 0.0

    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    colors = [
        PALETTE["primary"] if (pd.notna(v) and v >= overall_mean) else PALETTE["blue_light"]
        for v in monthly.values
    ]
    bars = ax.bar(
        [f"T{m}" for m in monthly.index],
        monthly.fillna(0).values,
        color=colors,
        width=0.62,
        edgecolor="#CBD5E1",
    )
    ax.axhline(
        overall_mean,
        color=PALETTE["danger"],
        linestyle="--",
        linewidth=1.6,
        label=f"Trung bình chung: {overall_mean:.2f} ngày",
    )
    ax.set_title("Độ trễ giao hàng trung bình theo tháng đặt hàng")
    ax.set_xlabel("Tháng đặt hàng")
    ax.set_ylabel("Độ trễ trung bình (ngày)")
    y_max = max(float(monthly.max() or 0), overall_mean, 0.5)
    ax.set_ylim(0, y_max * 1.22)
    ax.legend(loc="upper right", frameon=True, facecolor=PALETTE["white"])

    for bar, orig_val in zip(bars, monthly.values):
        if pd.notna(orig_val):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + y_max * 0.025,
                f"{orig_val:.2f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
                color=PALETTE["text"],
            )

    _style_axis(ax)
    fig.tight_layout()
    return fig


def plot_top_states_delay(
    df: pd.DataFrame, min_orders: int = 100, top_n: int = 10
) -> plt.Figure:
    """Biểu đồ Top bang có độ trễ trung bình cao nhất."""
    _apply_chart_theme()
    state_stats = df.groupby("customer_state").agg(
        avg_delay=("delay_days", "mean"),
        order_count=("delay_days", "size"),
    )
    filtered = state_stats[state_stats["order_count"] >= min_orders]
    subtitle_note = f"(lọc >= {min_orders} đơn)"
    if filtered.empty:
        filtered = state_stats
        subtitle_note = "(tất cả bang đang lọc)"

    top_states = filtered.sort_values("avg_delay", ascending=False).head(top_n)
    top_states = top_states.iloc[::-1]
    overall_mean = float(df["delay_days"].mean()) if len(df) > 0 else 0.0

    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    bars = ax.barh(
        top_states.index,
        top_states["avg_delay"].values,
        color=PALETTE["blue"],
        height=0.62,
        edgecolor="#CBD5E1",
    )
    ax.axvline(
        overall_mean,
        color=PALETTE["danger"],
        linestyle="--",
        linewidth=1.5,
        label=f"TB chung: {overall_mean:.2f} ngày",
    )
    ax.set_title(f"Top {len(top_states)} bang có độ trễ trung bình cao nhất {subtitle_note}")
    ax.set_xlabel("Độ trễ trung bình (ngày)")
    ax.set_ylabel("Bang khách hàng")
    x_max = max(float(top_states["avg_delay"].max() or 0), overall_mean, 0.5)
    ax.set_xlim(0, x_max * 1.22)
    ax.legend(loc="lower right", frameon=True, facecolor=PALETTE["white"])

    for bar, count in zip(bars, top_states["order_count"].values):
        w = bar.get_width()
        ax.text(
            w + x_max * 0.02,
            bar.get_y() + bar.get_height() / 2,
            f"{w:.2f} ngày ({int(count):,} đơn)",
            va="center",
            ha="left",
            fontsize=8.5,
            color=PALETTE["text"],
        )

    _style_axis(ax)
    fig.tight_layout()
    return fig


def plot_delay_distribution(df: pd.DataFrame, max_cap: int = 30) -> plt.Figure:
    """Biểu đồ phân phối số ngày giao trễ trên nhóm đơn giao trễ (> 0 ngày)."""
    _apply_chart_theme()
    late_days = df.loc[df["delay_days"] > 0, "delay_days"]

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    if late_days.empty:
        ax.text(0.5, 0.5, "Không có đơn giao trễ trong tập đang lọc.", ha="center", va="center")
        ax.set_axis_off()
        return fig

    capped = late_days.clip(upper=max_cap)
    bins = np.arange(0.5, max_cap + 1.5, 1)
    ax.hist(
        capped,
        bins=bins,
        color=PALETTE["blue"],
        edgecolor=PALETTE["white"],
        alpha=0.9,
    )
    median_val = float(late_days.median())
    mean_val = float(late_days.mean())
    ax.axvline(
        min(median_val, max_cap),
        color=PALETTE["primary"],
        linestyle="--",
        linewidth=2.0,
        label=f"Trung vị: {median_val:.0f} ngày",
    )
    ax.axvline(
        min(mean_val, max_cap),
        color=PALETTE["danger"],
        linestyle="-.",
        linewidth=2.0,
        label=f"Trung bình: {mean_val:.2f} ngày",
    )
    ax.set_title(f"Phân phối số ngày giao trễ (Nhóm đơn trễ, n = {len(late_days):,})")
    ax.set_xlabel(f"Số ngày giao trễ (mốc {max_cap} gộp các đơn trễ >= {max_cap} ngày)")
    ax.set_ylabel("Số lượng đơn hàng")
    ax.legend(loc="upper right", frameon=True, facecolor=PALETTE["white"])

    _style_axis(ax)
    fig.tight_layout()
    return fig


def plot_time_patterns(df: pd.DataFrame) -> plt.Figure:
    """Biểu đồ độ trễ trung bình theo thứ trong tuần và giờ đặt hàng."""
    _apply_chart_theme()
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.0))

    weekday_delay = (
        df.groupby("purchase_weekday")["delay_days"].mean().reindex(range(7))
    )
    weekday_names = [WEEKDAY_LABELS[i] for i in range(7)]
    bars_w = axes[0].bar(
        weekday_names,
        weekday_delay.fillna(0).values,
        color=PALETTE["blue_light"],
        edgecolor="#CBD5E1",
        width=0.58,
    )
    axes[0].set_title("Độ trễ trung bình theo thứ đặt hàng")
    axes[0].set_ylabel("Độ trễ trung bình (ngày)")
    y_max_w = max(float(weekday_delay.max() or 0), 0.2)
    axes[0].set_ylim(0, y_max_w * 1.22)
    for bar, val in zip(bars_w, weekday_delay.values):
        if pd.notna(val):
            axes[0].text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + y_max_w * 0.025,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )
    _style_axis(axes[0])

    hour_delay = df.groupby("purchase_hour")["delay_days"].mean().reindex(range(24))
    axes[1].plot(
        hour_delay.index,
        hour_delay.values,
        marker="o",
        color=PALETTE["primary"],
        linewidth=2.0,
        markersize=5,
        label="Độ trễ trung bình",
    )
    axes[1].fill_between(
        hour_delay.index,
        hour_delay.fillna(0).values,
        color=PALETTE["blue_pale"],
        alpha=0.5,
    )
    axes[1].set_title("Độ trễ trung bình theo giờ đặt hàng (0–23h)")
    axes[1].set_xlabel("Giờ đặt hàng")
    axes[1].set_ylabel("Độ trễ trung bình (ngày)")
    axes[1].set_xticks(range(0, 24, 2))
    axes[1].legend(loc="upper right", frameon=True, facecolor=PALETTE["white"])
    _style_axis(axes[1])

    fig.tight_layout()
    return fig


def plot_correlation_heatmap(df: pd.DataFrame) -> plt.Figure:
    """Ma trận tương quan Pearson giữa các trường số và biến mục tiêu delay_days."""
    _apply_chart_theme()
    cols = NUMERIC_FEATURES + ["delay_days"]
    corr = df[cols].corr(numeric_only=True)

    fig, ax = plt.subplots(figsize=(7.6, 5.4))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        center=0,
        linewidths=0.6,
        linecolor="#E2E8F0",
        cbar_kws={"shrink": 0.85, "label": "Hệ số tương quan Pearson"},
        ax=ax,
    )
    ax.set_title("Ma trận tương quan giữa các biến số và độ trễ giao hàng")
    plt.xticks(rotation=30, ha="right")
    plt.yticks(rotation=0)
    fig.tight_layout()
    return fig


def plot_scatter_relationship(
    df: pd.DataFrame, x_col: str, x_label: str, sample_size: int = 2000
) -> plt.Figure:
    """Biểu đồ phân tán mối quan hệ giữa một biến đầu vào và delay_days."""
    _apply_chart_theme()
    sample_df = df.sample(n=min(sample_size, len(df)), random_state=42)

    fig, ax = plt.subplots(figsize=(7.0, 4.4))
    ax.scatter(
        sample_df[x_col],
        sample_df["delay_days"],
        alpha=0.38,
        color=PALETTE["blue"],
        edgecolors="none",
        s=26,
        label=f"Mẫu ngẫu nhiên (n = {len(sample_df):,})",
    )
    ax.set_title(f"Mối quan hệ giữa {x_label} và Số ngày giao trễ")
    ax.set_xlabel(x_label)
    ax.set_ylabel("Số ngày giao trễ (delay_days)")
    ax.legend(loc="upper right", frameon=True, facecolor=PALETTE["white"])

    _style_axis(ax)
    fig.tight_layout()
    return fig


def plot_model_metrics_comparison(metrics_df: pd.DataFrame, baseline: dict) -> plt.Figure:
    """Biểu đồ 3 khung so sánh MAE, RMSE và R² của 3 mô hình kèm đường Baseline."""
    _apply_chart_theme()
    ordered_names = [
        "Random Forest Regressor",
        "Decision Tree Regressor",
        "Linear Regression",
    ]
    ordered = metrics_df.set_index("Model").loc[ordered_names].reset_index()
    short_labels = ["Random Forest\nRegressor", "Decision Tree\nRegressor", "Linear\nRegression"]
    colors = [MODEL_SPECS[m]["color"] for m in ordered_names]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4))

    specs = [
        ("Test_MAE", "MAE trên tập Test (Thấp hơn = Tốt hơn)", "MAE (ngày)", baseline["MAE"], True),
        ("Test_RMSE", "RMSE trên tập Test (Cả 3 thắng Baseline!)", "RMSE (ngày)", baseline["RMSE"], True),
        ("Test_R2", "R² trên tập Test (Cả 3 thắng Baseline!)", "R²", baseline["R2"], False),
    ]

    for ax, (col, title, ylabel, base_val, is_positive) in zip(axes, specs):
        bars = ax.bar(short_labels, ordered[col], color=colors, width=0.52, edgecolor="#CBD5E1")
        ax.axhline(
            base_val,
            color=PALETTE["success"],
            linestyle="--",
            linewidth=1.8,
            label=f"Baseline (=0): {base_val:.4f}" if not is_positive else f"Baseline (=0): {base_val:.3f}",
        )
        if not is_positive:
            ax.axhline(0.0, color=PALETTE["text"], linestyle="-", linewidth=1.0, label="Mốc R² = 0")
            y_min = min(float(ordered[col].min()), base_val) * 1.35
            y_max = max(0.004, float(ordered[col].max()) * 1.35 + 0.002)
            ax.set_ylim(y_min, y_max)
        else:
            if col == "Test_RMSE":
                y_low = min(float(ordered[col].min()), base_val) - 0.025
                y_high = max(float(ordered[col].max()), base_val) + 0.015
                ax.set_ylim(y_low, y_high)
            else:
                ax.set_ylim(0, max(float(ordered[col].max()), base_val) * 1.28)

        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.legend(loc="best", fontsize=8.5, frameon=True, facecolor=PALETTE["white"])

        for bar in bars:
            h = bar.get_height()
            if is_positive:
                offset = 0.0025 if col == "Test_RMSE" else 0.012
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    h + offset,
                    f"{h:.4f}" if col == "Test_RMSE" else f"{h:.3f}",
                    ha="center",
                    va="bottom",
                    fontweight="bold",
                    fontsize=9.2,
                )
            else:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    h - 0.0008 if h < 0 else h + 0.0008,
                    f"{h:+.4f}",
                    ha="center",
                    va="top" if h < 0 else "bottom",
                    fontweight="bold",
                    fontsize=9.2,
                )
        _style_axis(ax)

    fig.tight_layout()
    return fig


def plot_train_vs_test_and_late(metrics_df: pd.DataFrame) -> plt.Figure:
    """Biểu đồ đối chiếu MAE Train vs Test và MAE riêng nhóm đơn giao trễ."""
    _apply_chart_theme()
    ordered_names = [
        "Random Forest Regressor",
        "Decision Tree Regressor",
        "Linear Regression",
    ]
    ordered = metrics_df.set_index("Model").loc[ordered_names].reset_index()
    short_labels = ["Random Forest", "Decision Tree", "Linear Regression"]
    x = np.arange(len(short_labels))
    width = 0.34

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.3))

    b_train = axes[0].bar(
        x - width / 2,
        ordered["Train_MAE"],
        width,
        label="Tập Train (77,176 đơn)",
        color=PALETTE["primary"],
        edgecolor="#CBD5E1",
    )
    b_test = axes[0].bar(
        x + width / 2,
        ordered["Test_MAE"],
        width,
        label="Tập Test (19,294 đơn)",
        color=PALETTE["blue_light"],
        edgecolor="#CBD5E1",
    )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(short_labels)
    axes[0].set_title("So sánh MAE giữa Tập Train và Tập Test")
    axes[0].set_ylabel("MAE (ngày)")
    axes[0].set_ylim(0, float(ordered[["Train_MAE", "Test_MAE"]].max().max()) * 1.22)
    axes[0].legend(loc="upper left", frameon=True, facecolor=PALETTE["white"])
    for bar in list(b_train) + list(b_test):
        h = bar.get_height()
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            h + 0.03,
            f"{h:.3f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )
    _style_axis(axes[0])

    colors_late = [MODEL_SPECS[m]["color"] for m in ordered_names]
    b_late = axes[1].bar(
        short_labels,
        ordered["Late_MAE"],
        color=colors_late,
        width=0.5,
        edgecolor="#CBD5E1",
    )
    axes[1].set_title("MAE riêng trên nhóm đơn thực sự giao trễ (Test > 0)")
    axes[1].set_ylabel("MAE nhóm đơn trễ (ngày)")
    axes[1].set_ylim(0, float(ordered["Late_MAE"].max()) * 1.22)
    for bar in b_late:
        h = bar.get_height()
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            h + 0.12,
            f"{h:.3f} ngày",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )
    _style_axis(axes[1])

    fig.tight_layout()
    return fig


def plot_feature_importance_comparison(fi_df: pd.DataFrame) -> plt.Figure:
    """Biểu đồ so sánh Feature Importance (%) giữa Random Forest và Decision Tree."""
    _apply_chart_theme()
    order = fi_df.sort_values("TB_DT_RF_pct", ascending=False)["Feature"].tolist()
    fi_long = fi_df.melt(
        id_vars=["Feature", "TB_DT_RF_pct"],
        value_vars=["Random_Forest_pct", "Decision_Tree_pct"],
        var_name="Mô hình",
        value_name="Importance_pct",
    )
    fi_long["Mô hình"] = fi_long["Mô hình"].map(
        {
            "Random_Forest_pct": "Random Forest (%)",
            "Decision_Tree_pct": "Decision Tree (%)",
        }
    )

    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    sns.barplot(
        data=fi_long,
        y="Feature",
        x="Importance_pct",
        hue="Mô hình",
        order=order,
        palette={
            "Random Forest (%)": PALETTE["blue_light"],
            "Decision Tree (%)": PALETTE["primary"],
        },
        edgecolor="#CBD5E1",
        ax=ax,
    )
    ax.set_title("Mức độ ảnh hưởng của 8 trường dữ liệu (Feature Importance)")
    ax.set_xlabel("Mức độ quan trọng (%)")
    ax.set_ylabel("Trường dữ liệu")
    ax.set_xlim(0, float(fi_long["Importance_pct"].max()) * 1.2)
    ax.legend(title="Mô hình", loc="lower right", frameon=True, facecolor=PALETTE["white"])

    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f%%", padding=3, fontsize=8.5, fontweight="bold")

    _style_axis(ax)
    fig.tight_layout()
    return fig


def plot_rf_top_states_importance(rf_state_df: pd.DataFrame, top_n: int = 10) -> plt.Figure:
    """Biểu đồ Top bang đóng góp lớn nhất vào trọng số của Random Forest."""
    _apply_chart_theme()
    top_df = rf_state_df.head(top_n).iloc[::-1]

    fig, ax = plt.subplots(figsize=(6.4, 5.0))
    bars = ax.barh(
        top_df["State"],
        top_df["Importance_pct"],
        color=PALETTE["blue"],
        height=0.62,
        edgecolor="#CBD5E1",
    )
    ax.set_title(f"Top {top_n} bang đóng góp nhiều nhất (Random Forest)")
    ax.set_xlabel("Tỷ trọng trong toàn mô hình Random Forest (%)")
    ax.set_ylabel("Bang khách hàng")
    x_max = max(float(top_df["Importance_pct"].max()), 0.5)
    ax.set_xlim(0, x_max * 1.25)

    for bar in bars:
        w = bar.get_width()
        ax.text(
            w + x_max * 0.02,
            bar.get_y() + bar.get_height() / 2,
            f"{w:.2f}%",
            va="center",
            ha="left",
            fontsize=8.5,
            fontweight="bold",
        )

    _style_axis(ax)
    fig.tight_layout()
    return fig


def plot_lr_coefficients(lr_coef_df: pd.DataFrame, top_n: int = 12) -> plt.Figure:
    """Biểu đồ Top hệ số hồi quy chuẩn hóa (Coef × Std) của Linear Regression."""
    _apply_chart_theme()
    top_df = lr_coef_df.head(top_n).sort_values("Std_Coef")
    colors = [PALETTE["danger"] if v > 0 else PALETTE["primary"] for v in top_df["Std_Coef"]]

    fig, ax = plt.subplots(figsize=(9.2, 4.6))
    ax.barh(top_df["Feature_encoded"], top_df["Std_Coef"], color=colors, edgecolor="#CBD5E1")
    ax.axvline(0, color=PALETTE["text"], linewidth=1.0)
    ax.set_title(
        f"Linear Regression: Top {top_n} hệ số chuẩn hóa (Đỏ: Tăng độ trễ | Xanh: Giảm độ trễ)"
    )
    ax.set_xlabel("Thay đổi độ trễ dự đoán khi biến tăng 1 độ lệch chuẩn (ngày)")
    ax.set_ylabel("Đặc trưng sau mã hóa")

    _style_axis(ax)
    fig.tight_layout()
    return fig
