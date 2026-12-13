"""
Run an inference demonstration for an individual student profile using the
trained Linear Regression model (models/trained_model.pkl).
"""

from pathlib import Path
from typing import Dict

import joblib
import numpy as np
import pandas as pd

from data_preprocessing import FEATURE_LABELS
from mentoring_recommendations import generate_mentoring_plan


def predict_student_profile(
    attendance_pct: float = 65.0,
    assignment_marks: float = 58.0,
    quiz_attempts: int = 6,
    study_hours: float = 1.5,
) -> Dict[str, object]:
    """Predict final exam score and explain feature contributions for one profile."""
    project_root = Path(__file__).resolve().parent.parent
    model_path = project_root / "models" / "trained_model.pkl"
    bundle = joblib.load(model_path)

    pipe = bundle["selected_pipeline"]
    features = bundle["features"]
    reg = pipe.named_steps["regressor"]

    input_df = pd.DataFrame(
        [
            {
                "attendance_pct": attendance_pct,
                "assignment_marks": assignment_marks,
                "quiz_attempts": quiz_attempts,
                "study_hours": study_hours,
            }
        ]
    )[features]

    raw_pred = float(pipe.predict(input_df)[0])
    predicted_score = float(np.clip(raw_pred, 0.0, 100.0))

    contributions = []
    for feat, coef in zip(features, reg.coef_):
        val = float(input_df[feat].iloc[0])
        contributions.append(
            {
                "feature": feat,
                "label": FEATURE_LABELS[feat],
                "value": val,
                "coefficient": round(float(coef), 4),
                "contribution": round(val * float(coef), 2),
            }
        )

    mentoring_plan = generate_mentoring_plan(
        predicted_score=predicted_score,
        attendance_pct=attendance_pct,
        assignment_marks=assignment_marks,
        quiz_attempts=quiz_attempts,
        study_hours=study_hours,
    )

    return {
        "model_name": bundle["selected_model_name"],
        "intercept": round(float(reg.intercept_), 2),
        "predicted_score": round(predicted_score, 1),
        "contributions": contributions,
        "mentoring_plan": mentoring_plan,
    }


def main() -> None:
    result = predict_student_profile()
    plan = result["mentoring_plan"]

    print("=== Student Profile Prediction Demonstration ===")
    print(f"Model Used        : {result['model_name']}")
    print(f"Intercept (b0)    : {result['intercept']}")
    print("Input Indicators & Linear Contributions:")
    for item in result["contributions"]:
        print(
            f"  - {item['label']:26s}: value={item['value']:<6} "
            f"x coef({item['coefficient']:+.4f}) = {item['contribution']:+.2f} pts"
        )
    print(f"\nPredicted Final Exam Score : {result['predicted_score']} / 100")
    print(f"Assumed Support Threshold  : {plan['assumed_support_threshold']} / 100")
    print(f"Mentor Review Triggered    : {plan['trigger_mentor_review']}")
    print(f"Support Tier               : {plan['support_tier']}")
    print(f"Supportive Summary         : {plan['supportive_message']}")
    print("Suggested Support Actions:")
    for idx, action in enumerate(plan["suggested_actions"], start=1):
        print(f"  {idx}. {action}")
    print(f"\nNote: {plan['human_oversight_note']}")


if __name__ == "__main__":
    main()
