"""
Evaluate regression models, compare Week 2 vs Week 6 vs Week 10 predictions,
and generate all analytical visualisations in outputs/.
"""

import os
from pathlib import Path
from typing import Dict, List

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from data_preprocessing import (
    FEATURE_LABELS,
    RANDOM_STATE,
    STAGE_FEATURES,
    build_numeric_preprocessor,
    load_dataset,
    prepare_stage_data,
)
from train_model import create_model_pipelines

# Consistent professional palette
PALETTE = {
    "primary": "#1D4E89",
    "secondary": "#00B2CA",
    "accent": "#F79256",
    "neutral": "#4A5568",
    "light": "#E2E8F0",
}

sns.set_theme(style="whitegrid", context="notebook")


def compute_metrics(y_true: pd.Series, y_pred: np.ndarray) -> Dict[str, float]:
    """Calculate MAE, RMSE, and R^2 on test predictions."""
    return {
        "MAE": round(float(mean_absolute_error(y_true, y_pred)), 3),
        "RMSE": round(float(root_mean_squared_error(y_true, y_pred)), 3),
        "R2": round(float(r2_score(y_true, y_pred)), 4),
    }


def evaluate_stage_models(
    df: pd.DataFrame, bundle: Dict[str, object]
) -> pd.DataFrame:
    """Evaluate all three Week 10 models on the unseen 20% test split."""
    _, X_test, _, y_test, _ = prepare_stage_data(df, stage="week10")
    pipelines: Dict[str, Pipeline] = bundle["all_pipelines"]

    metadata = {
        "Linear Regression": {
            "Interpretability": "High (explicit equation & coefficients)",
            "Suitability_for_Mentoring": "Highest - transparent and easy to explain",
        },
        "Decision Tree Regressor": {
            "Interpretability": "Moderate-High (rule-based splits, depth=4)",
            "Suitability_for_Mentoring": "Moderate - step-like thresholds can feel rigid",
        },
        "Random Forest Regressor": {
            "Interpretability": "Low (ensemble of 100 trees)",
            "Suitability_for_Mentoring": "Lower - harder to explain individual predictions",
        },
    }

    rows: List[Dict[str, object]] = []
    for name, pipe in pipelines.items():
        y_pred = np.clip(pipe.predict(X_test), 0, 100)
        metrics = compute_metrics(y_test, y_pred)
        rows.append(
            {
                "Algorithm": name,
                "MAE": metrics["MAE"],
                "RMSE": metrics["RMSE"],
                "R2": metrics["R2"],
                "Interpretability": metadata[name]["Interpretability"],
                "Suitability_for_Mentoring": metadata[name]["Suitability_for_Mentoring"],
            }
        )

    return pd.DataFrame(rows)


def evaluate_early_vs_late(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compare Linear Regression performance across Week 2, Week 6, and Week 10
    using only features available at each checkpoint and identical train/test splits.
    """
    stage_descriptions = {
        "week2": "Week 2 (Early-Term)",
        "week6": "Week 6 (Mid-Term)",
        "week10": "Week 10 (Late-Term)",
    }
    intervention_window = {
        "week2": "High (8 weeks remaining) - lower reliability",
        "week6": "Balanced (4 weeks remaining) - actionable & reliable",
        "week10": "Low (pre-exam) - highest accuracy, little time left",
    }

    rows: List[Dict[str, object]] = []
    for stage in ["week2", "week6", "week10"]:
        X_train, X_test, y_train, y_test, features = prepare_stage_data(df, stage=stage)
        pipe = create_model_pipelines(random_state=RANDOM_STATE)["Linear Regression"]
        pipe.fit(X_train, y_train)
        y_pred = np.clip(pipe.predict(X_test), 0, 100)
        metrics = compute_metrics(y_test, y_pred)
        rows.append(
            {
                "Stage": stage_descriptions[stage],
                "Num_Features": len(features),
                "Available_Features": ", ".join(features),
                "MAE": metrics["MAE"],
                "RMSE": metrics["RMSE"],
                "R2": metrics["R2"],
                "Intervention_Utility": intervention_window[stage],
            }
        )
    return pd.DataFrame(rows)


def plot_eda_relationships(df: pd.DataFrame, out_dir: Path) -> None:
    """Plot Attendance, Assignment Marks, and Study Hours vs Final Exam Score."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
    specs = [
        ("attendance_pct", "Attendance (%)", PALETTE["primary"]),
        ("assignment_marks", "Assignment Marks (/100)", PALETTE["secondary"]),
        ("study_hours", "Study Hours (hours/day)", PALETTE["accent"]),
    ]
    for ax, (col, xlabel, color) in zip(axes, specs):
        clean = df[[col, "final_exam_score"]].dropna()
        sns.scatterplot(
            data=clean,
            x=col,
            y="final_exam_score",
            alpha=0.45,
            s=28,
            color=color,
            ax=ax,
        )
        sns.regplot(
            data=clean,
            x=col,
            y="final_exam_score",
            scatter=False,
            color="#1A202C",
            line_kws={"linewidth": 2},
            ax=ax,
        )
        ax.set_xlabel(xlabel, fontsize=10.5)
        ax.set_title(f"{xlabel.split(' (')[0]} vs Final Score", fontsize=11.5, fontweight="bold")
        ax.set_ylim(10, 105)

    axes[0].set_ylabel("Final Examination Score (/100)", fontsize=10.5)
    fig.suptitle(
        "Simulated Student Indicators vs Final Examination Score (n = 800)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    plt.savefig(out_dir / "eda_relationships.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_model_comparison(comp_df: pd.DataFrame, out_dir: Path) -> None:
    """Bar charts comparing MAE, RMSE, and R2 across the three regression models."""
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.5))
    short_names = ["Linear\nRegression", "Decision\nTree", "Random\nForest"]
    colors = [PALETTE["primary"], PALETTE["secondary"], PALETTE["accent"]]

    for ax, metric, title, fmt in zip(
        axes,
        ["MAE", "RMSE", "R2"],
        ["Mean Absolute Error (Lower = Better)", "Root Mean Squared Error (Lower = Better)", "R² Score (Higher = Better)"],
        ["{:.2f}", "{:.2f}", "{:.3f}"],
    ):
        bars = ax.bar(short_names, comp_df[metric], color=colors, width=0.55)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_ylabel(metric if metric != "R2" else "R² Score", fontsize=10)
        for bar, val in zip(bars, comp_df[metric]):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + (0.015 if metric == "R2" else 0.18),
                fmt.format(val),
                ha="center",
                va="bottom",
                fontsize=9.5,
                fontweight="bold",
            )
        if metric == "R2":
            ax.set_ylim(0, 1.0)
        else:
            ax.set_ylim(0, max(comp_df[metric]) * 1.25)

    fig.suptitle(
        "Regression Model Comparison on Unseen Test Set (n = 160, Simulated Data)",
        fontsize=13,
        fontweight="bold",
        y=1.03,
    )
    plt.tight_layout()
    plt.savefig(out_dir / "model_comparison.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_actual_vs_predicted(
    y_test: pd.Series, y_pred: np.ndarray, r2_val: float, mae_val: float, out_dir: Path
) -> None:
    """Scatter plot of Actual vs Predicted Final Exam Scores with y = x reference line."""
    fig, ax = plt.subplots(figsize=(6.8, 5.6))
    ax.scatter(y_test, y_pred, alpha=0.65, color=PALETTE["primary"], edgecolors="white", s=45)
    lims = [15, 102]
    ax.plot(lims, lims, "--", color="#E53E3E", linewidth=2, label="Ideal Prediction (Actual = Predicted)")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel("Actual Final Examination Score (/100)", fontsize=11)
    ax.set_ylabel("Predicted Final Examination Score (/100)", fontsize=11)
    ax.set_title(
        f"Linear Regression: Actual vs Predicted Scores (Test R² = {r2_val:.3f}, MAE = {mae_val:.2f})",
        fontsize=11.5,
        fontweight="bold",
    )
    ax.legend(loc="upper left")
    plt.tight_layout()
    plt.savefig(out_dir / "actual_vs_predicted.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_residual_analysis(
    y_test: pd.Series, y_pred: np.ndarray, out_dir: Path
) -> None:
    """Plot Residuals vs Predicted Scores and Residual Distribution."""
    residuals = y_test.to_numpy() - y_pred
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))

    axes[0].scatter(y_pred, residuals, alpha=0.6, color=PALETTE["secondary"], edgecolors="white", s=42)
    axes[0].axhline(0, color="#E53E3E", linestyle="--", linewidth=1.8)
    axes[0].set_xlabel("Predicted Score (/100)", fontsize=10.5)
    axes[0].set_ylabel("Residual (Actual - Predicted)", fontsize=10.5)
    axes[0].set_title("Residuals vs Predicted Scores", fontsize=11.5, fontweight="bold")

    sns.histplot(residuals, bins=20, kde=True, color=PALETTE["primary"], ax=axes[1])
    axes[1].axvline(0, color="#E53E3E", linestyle="--", linewidth=1.8)
    axes[1].set_xlabel("Prediction Error (Actual - Predicted)", fontsize=10.5)
    axes[1].set_ylabel("Number of Students", fontsize=10.5)
    axes[1].set_title("Distribution of Prediction Residuals", fontsize=11.5, fontweight="bold")

    fig.suptitle(
        "Residual Diagnostics for Linear Regression on Unseen Test Set",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    plt.savefig(out_dir / "residual_analysis.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_feature_analysis(df: pd.DataFrame, bundle: Dict[str, object], out_dir: Path) -> None:
    """Compare standardized Linear Regression effect sizes and Decision Tree feature importances."""
    X_train, _, y_train, _, features = prepare_stage_data(df, stage="week10")
    labels = [FEATURE_LABELS[f] for f in features]

    # Standardized Linear Regression coefficients (for unit-free comparison)
    std_pipe = Pipeline(
        steps=[
            ("preprocessor", build_numeric_preprocessor()),
            ("scaler", StandardScaler()),
            ("regressor", LinearRegression()),
        ]
    )
    std_pipe.fit(X_train, y_train)
    std_coefs = std_pipe.named_steps["regressor"].coef_

    dt_reg = bundle["all_pipelines"]["Decision Tree Regressor"].named_steps["regressor"]
    dt_imp = dt_reg.feature_importances_

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))

    y_pos = np.arange(len(labels))
    axes[0].barh(y_pos, std_coefs, color=PALETTE["primary"], height=0.55)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(labels, fontsize=10)
    axes[0].set_xlabel("Standardized Coefficient (Score Change per 1 SD)", fontsize=10)
    axes[0].set_title("Linear Regression: Standardized Feature Impact", fontsize=11.5, fontweight="bold")
    for i, v in enumerate(std_coefs):
        axes[0].text(v + 0.12, i, f"+{v:.2f}", va="center", fontsize=9.5, fontweight="bold")
    axes[0].set_xlim(0, max(std_coefs) * 1.25)

    axes[1].barh(y_pos, dt_imp, color=PALETTE["secondary"], height=0.55)
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(labels, fontsize=10)
    axes[1].set_xlabel("Relative Importance (Variance Reduction)", fontsize=10)
    axes[1].set_title("Decision Tree: Feature Importance", fontsize=11.5, fontweight="bold")
    for i, v in enumerate(dt_imp):
        axes[1].text(v + 0.015, i, f"{v:.3f}", va="center", fontsize=9.5, fontweight="bold")
    axes[1].set_xlim(0, max(dt_imp) * 1.25)

    fig.suptitle(
        "Feature Contribution Comparison (Associational Indicators, Not Causal Proof)",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    plt.savefig(out_dir / "feature_analysis.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_early_vs_late(stage_df: pd.DataFrame, out_dir: Path) -> None:
    """Plot Week 2 vs Week 6 vs Week 10 MAE, RMSE, and R2 progression."""
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    stages = ["Week 2\n(Early)", "Week 6\n(Mid-Term)", "Week 10\n(Late-Term)"]

    x = np.arange(len(stages))
    width = 0.34
    b1 = axes[0].bar(x - width / 2, stage_df["MAE"], width, label="MAE (points)", color=PALETTE["primary"])
    b2 = axes[0].bar(x + width / 2, stage_df["RMSE"], width, label="RMSE (points)", color=PALETTE["accent"])
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(stages, fontsize=10)
    axes[0].set_ylabel("Prediction Error (Score Points)", fontsize=10.5)
    axes[0].set_title("Prediction Error Decreases as Term Progresses", fontsize=11.5, fontweight="bold")
    axes[0].legend()
    axes[0].set_ylim(0, max(stage_df["RMSE"]) * 1.22)
    for bar in list(b1) + list(b2):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.2,
            f"{bar.get_height():.2f}",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    bars_r2 = axes[1].bar(stages, stage_df["R2"], width=0.5, color=[PALETTE["accent"], PALETTE["secondary"], PALETTE["primary"]])
    axes[1].set_ylabel("R² Score (Variance Explained)", fontsize=10.5)
    axes[1].set_title("Explained Variance (R²) Increases from Week 2 to Week 10", fontsize=11.5, fontweight="bold")
    axes[1].set_ylim(0, 1.0)
    for bar, val in zip(bars_r2, stage_df["R2"]):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.02,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )

    fig.suptitle(
        "Early-Term vs Late-Term Prediction Trade-off (Linear Regression)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    plt.savefig(out_dir / "early_vs_late_prediction.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    out_dir = project_root / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = project_root / "models" / "trained_model.pkl"

    df = load_dataset()
    bundle = joblib.load(model_path)

    comp_df = evaluate_stage_models(df, bundle)
    comp_df.to_csv(out_dir / "model_comparison.csv", index=False)

    stage_df = evaluate_early_vs_late(df)
    stage_df.to_csv(out_dir / "early_vs_late_comparison.csv", index=False)

    _, X_test, _, y_test, _ = prepare_stage_data(df, stage="week10")
    lr_pipe = bundle["selected_pipeline"]
    y_pred = np.clip(lr_pipe.predict(X_test), 0, 100)
    lr_metrics = compute_metrics(y_test, y_pred)

    plot_eda_relationships(df, out_dir)
    plot_model_comparison(comp_df, out_dir)
    plot_actual_vs_predicted(y_test, y_pred, lr_metrics["R2"], lr_metrics["MAE"], out_dir)
    plot_residual_analysis(y_test, y_pred, out_dir)
    plot_feature_analysis(df, bundle, out_dir)
    plot_early_vs_late(stage_df, out_dir)

    print("=== Model Comparison (Week 10, Unseen Test Set n=160) ===")
    print(comp_df[["Algorithm", "MAE", "RMSE", "R2"]].to_string(index=False))
    print("\n=== Early-Term vs Late-Term (Linear Regression) ===")
    print(stage_df[["Stage", "Num_Features", "MAE", "RMSE", "R2"]].to_string(index=False))
    print(f"\nSaved CSVs and 6 visualisations to: {out_dir}")


if __name__ == "__main__":
    main()
