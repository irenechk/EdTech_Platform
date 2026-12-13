"""
Generate a realistic synthetic dataset for the Student Performance Predictor case study.

IMPORTANT: This dataset is 100% simulated for academic demonstration purposes
(B.Tech CSE Semester III - Machine Learning Fundamentals, Case Study No. 6).
It does not contain any real student records or sensitive personal attributes.
"""

from pathlib import Path
import numpy as np
import pandas as pd

RANDOM_SEED = 42
N_STUDENTS = 800


def generate_student_dataset(
    n_students: int = N_STUDENTS, seed: int = RANDOM_SEED
) -> pd.DataFrame:
    """
    Simulate n_students records across Week 2, Week 6, and Week 10 checkpoints
    along with the final examination score.

    Design assumptions:
    - Students have an unobserved baseline readiness and engagement profile that
      evolves over the 10-week term with realistic week-to-week variation.
    - Final exam scores reflect observed indicators plus unobserved factors
      (e.g., exam-day stress, prior background, health, or conceptual gaps),
      preventing an artificially perfect linear formula.
    - Sensitive attributes (gender, caste, religion, income, disability) are
      intentionally excluded.
    """
    rng = np.random.default_rng(seed)

    student_ids = [f"STU{i:04d}" for i in range(1, n_students + 1)]

    # Unobserved latent traits (not stored in dataset)
    latent_engagement = rng.normal(loc=0.0, scale=1.0, size=n_students)
    latent_readiness = rng.normal(loc=0.0, scale=1.0, size=n_students)

    # --- Week 2 Indicators (Early-term: only attendance, initial quizzes, study hours) ---
    attendance_w2 = np.clip(
        78.0 + 9.0 * latent_engagement + rng.normal(0, 10.0, n_students),
        25.0,
        100.0,
    ).round(1)

    quiz_attempts_w2 = np.clip(
        np.round(1.8 + 0.7 * latent_engagement + rng.normal(0, 0.7, n_students)),
        0,
        3,
    ).astype(int)

    study_hours_w2 = np.clip(
        2.1 + 0.65 * latent_engagement + rng.normal(0, 0.65, n_students),
        0.3,
        5.0,
    ).round(2)

    # --- Week 6 Indicators (Mid-term: cumulative attendance, Assignments 1-2, quizzes, study hours) ---
    attendance_w6 = np.clip(
        0.55 * attendance_w2
        + 0.45 * (75.0 + 11.0 * latent_engagement)
        + rng.normal(0, 6.0, n_students),
        20.0,
        100.0,
    ).round(1)

    assignment_marks_w6 = np.clip(
        66.0
        + 8.5 * latent_engagement
        + 6.5 * latent_readiness
        + rng.normal(0, 9.5, n_students),
        15.0,
        100.0,
    ).round(1)

    quiz_attempts_w6 = np.clip(
        quiz_attempts_w2
        + np.round(3.0 + 1.1 * latent_engagement + rng.normal(0, 1.0, n_students)),
        quiz_attempts_w2,
        8,
    ).astype(int)

    study_hours_w6 = np.clip(
        0.5 * study_hours_w2
        + 0.5 * (2.3 + 0.75 * latent_engagement)
        + rng.normal(0, 0.45, n_students),
        0.3,
        5.5,
    ).round(2)

    # --- Week 10 Indicators (Pre-final / Full-term features) ---
    attendance_pct = np.clip(
        0.65 * attendance_w6
        + 0.35 * (74.0 + 12.0 * latent_engagement)
        + rng.normal(0, 4.5, n_students),
        18.0,
        100.0,
    ).round(1)

    assignment_marks = np.clip(
        0.60 * assignment_marks_w6
        + 0.40 * (68.0 + 9.0 * latent_engagement + 7.0 * latent_readiness)
        + rng.normal(0, 6.5, n_students),
        15.0,
        100.0,
    ).round(1)

    quiz_attempts = np.clip(
        quiz_attempts_w6
        + np.round(2.4 + 0.9 * latent_engagement + rng.normal(0, 0.9, n_students)),
        quiz_attempts_w6,
        12,
    ).astype(int)

    study_hours = np.clip(
        0.6 * study_hours_w6
        + 0.4 * (2.4 + 0.8 * latent_engagement)
        + rng.normal(0, 0.35, n_students),
        0.3,
        6.0,
    ).round(2)

    # --- Target: Final Examination Score (0 - 100) ---
    # Combines engagement, readiness, diminishing returns on study hours, and
    # realistic unobserved exam-day / personal variance (noise std = 7.5).
    diminishing_study = 5.5 * np.sqrt(study_hours)
    raw_score = (
        18.0
        + 0.24 * attendance_pct
        + 0.36 * assignment_marks
        + 1.15 * quiz_attempts
        + diminishing_study
        + 3.5 * latent_readiness
        + rng.normal(0, 7.5, n_students)
    )
    final_exam_score = np.clip(raw_score, 12.0, 99.0).round(1)

    df = pd.DataFrame(
        {
            "student_id": student_ids,
            "attendance_w2": attendance_w2,
            "quiz_attempts_w2": quiz_attempts_w2,
            "study_hours_w2": study_hours_w2,
            "attendance_w6": attendance_w6,
            "assignment_marks_w6": assignment_marks_w6,
            "quiz_attempts_w6": quiz_attempts_w6,
            "study_hours_w6": study_hours_w6,
            "attendance_pct": attendance_pct,
            "assignment_marks": assignment_marks,
            "quiz_attempts": quiz_attempts,
            "study_hours": study_hours,
            "final_exam_score": final_exam_score,
        }
    )

    # Introduce a small, realistic amount (~1.5%) of missingness in self-reported
    # study hours and mid-term assignment logs to demonstrate imputation in preprocessing.
    missing_study_idx = rng.choice(n_students, size=12, replace=False)
    missing_assign_idx = rng.choice(n_students, size=10, replace=False)
    df.loc[missing_study_idx, "study_hours"] = np.nan
    df.loc[missing_assign_idx, "assignment_marks_w6"] = np.nan

    return df


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    data_path = project_root / "data" / "student_performance.csv"
    data_path.parent.mkdir(parents=True, exist_ok=True)

    df = generate_student_dataset()
    df.to_csv(data_path, index=False)

    print(f"Generated synthetic dataset: {data_path}")
    print(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns")
    print("\nMissing values per column:")
    print(df.isna().sum()[df.isna().sum() > 0])
    print("\nSummary statistics (Week 10 features & target):")
    cols = [
        "attendance_pct",
        "assignment_marks",
        "quiz_attempts",
        "study_hours",
        "final_exam_score",
    ]
    print(df[cols].describe().round(2))


if __name__ == "__main__":
    main()
