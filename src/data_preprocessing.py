"""
Data loading, validation, and leakage-free preprocessing pipeline
for the Student Performance Predictor case study.
"""

from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

RANDOM_STATE = 42
TEST_SIZE = 0.20
TARGET_COL = "final_exam_score"
ID_COL = "student_id"

STAGE_FEATURES: Dict[str, List[str]] = {
    "week2": ["attendance_w2", "quiz_attempts_w2", "study_hours_w2"],
    "week6": [
        "attendance_w6",
        "assignment_marks_w6",
        "quiz_attempts_w6",
        "study_hours_w6",
    ],
    "week10": [
        "attendance_pct",
        "assignment_marks",
        "quiz_attempts",
        "study_hours",
    ],
}

FEATURE_LABELS: Dict[str, str] = {
    "attendance_w2": "Attendance % (Week 2)",
    "quiz_attempts_w2": "Quiz Attempts (Week 2)",
    "study_hours_w2": "Study Hours/Day (Week 2)",
    "attendance_w6": "Attendance % (Week 6)",
    "assignment_marks_w6": "Assignment Marks (Week 6)",
    "quiz_attempts_w6": "Quiz Attempts (Week 6)",
    "study_hours_w6": "Study Hours/Day (Week 6)",
    "attendance_pct": "Attendance (%)",
    "assignment_marks": "Assignment Marks (/100)",
    "quiz_attempts": "Quiz Attempts",
    "study_hours": "Study Hours (/day)",
}


def load_dataset(csv_path: Path | None = None) -> pd.DataFrame:
    """Load the synthetic student performance dataset from CSV."""
    if csv_path is None:
        project_root = Path(__file__).resolve().parent.parent
        csv_path = project_root / "data" / "student_performance.csv"
    return pd.read_csv(csv_path)


def validate_dataset(df: pd.DataFrame) -> Dict[str, object]:
    """
    Inspect the dataset for duplicates, missing values, and out-of-range values.
    Does not mutate the dataframe.
    """
    duplicate_rows = int(df.duplicated().sum())
    duplicate_ids = int(df[ID_COL].duplicated().sum())
    missing_counts = df.isna().sum().to_dict()

    invalid_checks = {
        "attendance_pct_out_of_bounds": int(
            ((df["attendance_pct"] < 0) | (df["attendance_pct"] > 100)).sum()
        ),
        "assignment_marks_out_of_bounds": int(
            ((df["assignment_marks"] < 0) | (df["assignment_marks"] > 100)).sum()
        ),
        "final_exam_score_out_of_bounds": int(
            ((df["final_exam_score"] < 0) | (df["final_exam_score"] > 100)).sum()
        ),
        "negative_study_hours": int((df["study_hours"].dropna() < 0).sum()),
        "negative_quiz_attempts": int((df["quiz_attempts"] < 0).sum()),
    }

    return {
        "n_rows": len(df),
        "n_cols": df.shape[1],
        "duplicate_rows": duplicate_rows,
        "duplicate_ids": duplicate_ids,
        "missing_counts": {k: int(v) for k, v in missing_counts.items() if v > 0},
        "invalid_checks": invalid_checks,
    }


def build_numeric_preprocessor() -> Pipeline:
    """
    Create a Scikit-learn preprocessing pipeline for numerical features.
    Uses median imputation fitted strictly on training data to prevent leakage.
    Scaling is omitted so Linear Regression coefficients remain directly
    interpretable in original educational units (points per %, mark, quiz, hour).
    """
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )


def prepare_stage_data(
    df: pd.DataFrame,
    stage: str = "week10",
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, List[str]]:
    """
    Select features available at the given academic stage ('week2', 'week6', 'week10'),
    exclude student_id and future/target columns, and perform an 80:20 train-test split.
    """
    if stage not in STAGE_FEATURES:
        raise ValueError(
            f"Unknown stage '{stage}'. Expected one of {list(STAGE_FEATURES.keys())}."
        )

    features = STAGE_FEATURES[stage]
    X = df[features].copy()
    y = df[TARGET_COL].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    return X_train, X_test, y_train, y_test, features


if __name__ == "__main__":
    dataframe = load_dataset()
    report = validate_dataset(dataframe)
    print("Dataset Validation Report:")
    for key, val in report.items():
        print(f"  {key}: {val}")
    X_tr, X_te, y_tr, y_te, feat = prepare_stage_data(dataframe, stage="week10")
    print(f"\nWeek 10 split -> Train: {X_tr.shape}, Test: {X_te.shape}, Features: {feat}")
