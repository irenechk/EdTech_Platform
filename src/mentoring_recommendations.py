"""
Mentoring decision policy and supportive recommendation engine.

IMPORTANT:
- Any score threshold used here is an illustrative institutional assumption,
  NOT a universal academic standard.
- Predictions are statistical estimates, NOT final judgements about a student.
- Final decisions always belong to human mentors in conversation with the student.
"""

from typing import Dict, List

# Assumed support-triggering threshold (out of 100) for mentor review
ASSUMED_SUPPORT_THRESHOLD = 60.0
ASSUMED_PRIORITY_THRESHOLD = 50.0


def generate_mentoring_plan(
    predicted_score: float,
    attendance_pct: float,
    assignment_marks: float,
    quiz_attempts: int,
    study_hours: float,
    support_threshold: float = ASSUMED_SUPPORT_THRESHOLD,
) -> Dict[str, object]:
    """
    Generate supportive, non-stigmatising mentoring recommendations
    based on the predicted score and observed learning indicators.
    """
    if predicted_score < ASSUMED_PRIORITY_THRESHOLD:
        support_tier = "Priority Mentor Check-In"
        status_message = (
            "May benefit from early, structured academic support and a one-on-one "
            "mentor check-in to identify any learning or resource barriers."
        )
        trigger_mentor_review = True
    elif predicted_score < support_threshold:
        support_tier = "Guided Academic Support"
        status_message = (
            "May benefit from additional academic support and regular check-ins "
            "to build confidence ahead of the final examination."
        )
        trigger_mentor_review = True
    elif predicted_score < 75.0:
        support_tier = "Optional Practice & Enrichment"
        status_message = (
            "Progressing steadily; optional practice resources and study-planning "
            "tips may help strengthen readiness further."
        )
        trigger_mentor_review = False
    else:
        support_tier = "On Track"
        status_message = (
            "Current indicators align with strong progress; continue regular study "
            "habits and reach out to mentors whenever questions arise."
        )
        trigger_mentor_review = False

    suggested_actions: List[str] = []

    if attendance_pct < 75.0:
        suggested_actions.append(
            "Check in empathetically about any scheduling, health, or access "
            "barriers affecting class attendance, and share recorded lecture links."
        )
    if assignment_marks < 65.0:
        suggested_actions.append(
            "Arrange supportive assignment review or guided office hours to "
            "clarify core concepts and feedback from earlier submissions."
        )
    if quiz_attempts < 8:
        suggested_actions.append(
            "Recommend low-stakes practice quizzes to reinforce key topics and "
            "build exam familiarity."
        )
    if study_hours < 2.0:
        suggested_actions.append(
            "Encourage a consistent, manageable daily study schedule (for example, "
            "breaking study time into short focused blocks)."
        )

    if not suggested_actions:
        suggested_actions.append(
            "Maintain current engagement and use weekly self-check quizzes to "
            "keep concepts fresh before the final exam."
        )

    return {
        "model_prediction": round(float(predicted_score), 1),
        "assumed_support_threshold": support_threshold,
        "trigger_mentor_review": trigger_mentor_review,
        "support_tier": support_tier,
        "supportive_message": status_message,
        "suggested_actions": suggested_actions,
        "human_oversight_note": (
            "Final decision rests with the mentor after discussing context directly "
            "with the student. This estimate must never be used for punitive action."
        ),
    }
