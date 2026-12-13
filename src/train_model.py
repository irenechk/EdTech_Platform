"""
Train regression models for the Student Performance Predictor case study:
1. Linear Regression (primary interpretable baseline)
2. Decision Tree Regressor (controlled comparison model)
3. Random Forest Regressor (richer ensemble comparison model)

Saves the selected production-demonstration model (Linear Regression) and
supporting artifacts to models/trained_model.pkl.
"""

from pathlib import Path
from typing import Dict

import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

from data_preprocessing import (
    RANDOM_STATE,
    build_numeric_preprocessor,
    load_dataset,
    prepare_stage_data,
)


def create_model_pipelines(random_state: int = RANDOM_STATE) -> Dict[str, Pipeline]:
    """Construct Scikit-learn pipelines for each candidate regression model."""
    return {
        "Linear Regression": Pipeline(
            steps=[
                ("preprocessor", build_numeric_preprocessor()),
                ("regressor", LinearRegression()),
            ]
        ),
        "Decision Tree Regressor": Pipeline(
            steps=[
                ("preprocessor", build_numeric_preprocessor()),
                (
                    "regressor",
                    DecisionTreeRegressor(
                        max_depth=4,
                        min_samples_leaf=15,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "Random Forest Regressor": Pipeline(
            steps=[
                ("preprocessor", build_numeric_preprocessor()),
                (
                    "regressor",
                    RandomForestRegressor(
                        n_estimators=100,
                        max_depth=6,
                        min_samples_leaf=10,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
    }


def train_all_models(stage: str = "week10") -> Dict[str, object]:
    """Load data, split without leakage, fit all candidate pipelines, and return bundle."""
    df = load_dataset()
    X_train, X_test, y_train, y_test, features = prepare_stage_data(df, stage=stage)

    pipelines = create_model_pipelines()
    for name, pipe in pipelines.items():
        pipe.fit(X_train, y_train)

    return {
        "selected_model_name": "Linear Regression",
        "selected_pipeline": pipelines["Linear Regression"],
        "all_pipelines": pipelines,
        "features": features,
        "stage": stage,
        "train_size": len(X_train),
        "test_size": len(X_test),
    }


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    model_path = project_root / "models" / "trained_model.pkl"
    model_path.parent.mkdir(parents=True, exist_ok=True)

    bundle = train_all_models(stage="week10")
    joblib.dump(bundle, model_path)

    lr_pipe = bundle["selected_pipeline"]
    lr_reg = lr_pipe.named_steps["regressor"]

    print(f"Saved trained model bundle to: {model_path}")
    print(f"Selected Model: {bundle['selected_model_name']}")
    print(f"Train samples: {bundle['train_size']} | Test samples: {bundle['test_size']}")
    print(f"Intercept (b0): {lr_reg.intercept_:.4f}")
    print("Learned Coefficients:")
    for feat, coef in zip(bundle["features"], lr_reg.coef_):
        print(f"  {feat:20s}: {coef:+.4f}")


if __name__ == "__main__":
    main()
