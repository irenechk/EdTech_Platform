"""
Interactive Streamlit Dashboard for Student Performance Predictor (Case Study No. 6).

Integrates directly with the existing trained model (models/trained_model.pkl),
prediction pipeline (src/prediction.py), and mentoring policy
(src/mentoring_recommendations.py) without duplicating ML logic.
"""

import sys
from pathlib import Path
from typing import Dict, Optional

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from mentoring_recommendations import ASSUMED_SUPPORT_THRESHOLD  # noqa: E402
from prediction import predict_student_profile  # noqa: E402

MODEL_PATH = PROJECT_ROOT / "models" / "trained_model.pkl"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Subtle academic blue/white/teal styling
st.markdown(
    """
    <style>
        .main-header {
            background: linear-gradient(90deg, #1D4E89 0%, #008B9E 100%);
            padding: 1.4rem 1.8rem;
            border-radius: 10px;
            color: #FFFFFF;
            margin-bottom: 1.2rem;
        }
        .main-header h1 {
            margin: 0;
            font-size: 1.9rem;
            font-weight: 700;
            color: #FFFFFF;
        }
        .main-header p {
            margin: 0.35rem 0 0 0;
            font-size: 0.98rem;
            color: #E6F4F8;
        }
        .metric-card {
            background-color: #F8FAFC;
            border: 1px solid #CBD5E0;
            border-top: 4px solid #1D4E89;
            border-radius: 8px;
            padding: 0.9rem 1rem;
        }
        .metric-label {
            font-size: 0.82rem;
            color: #4A5568;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.03em;
        }
        .metric-value {
            font-size: 1.45rem;
            color: #1D4E89;
            font-weight: 700;
            margin-top: 0.2rem;
        }
        .score-banner {
            background-color: #EBF8FF;
            border: 1px solid #90CDF4;
            border-left: 6px solid #1D4E89;
            border-radius: 8px;
            padding: 1.1rem 1.3rem;
            margin-bottom: 0.8rem;
        }
        .score-banner h2 {
            margin: 0;
            color: #1D4E89;
            font-size: 1.8rem;
        }
        .disclosure-box {
            background-color: #F0F9FA;
            border-left: 4px solid #008B9E;
            padding: 0.75rem 1rem;
            border-radius: 4px;
            font-size: 0.92rem;
            color: #2D3748;
            margin-bottom: 1rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model_bundle() -> Optional[Dict[str, object]]:
    """Verify and load the existing trained model bundle without retraining."""
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_csv_safely(filename: str) -> Optional[pd.DataFrame]:
    """Load an evaluation CSV from outputs/ if present."""
    path = OUTPUTS_DIR / filename
    if not path.exists():
        return None
    return pd.read_csv(path)


def validate_inputs(
    attendance: float, assignment: float, quizzes: int, study_hours: float
) -> Optional[str]:
    """Validate user-submitted student indicators."""
    if not (0.0 <= attendance <= 100.0):
        return "Attendance must be between 0% and 100%."
    if not (0.0 <= assignment <= 100.0):
        return "Assignment Marks must be between 0 and 100."
    if quizzes < 0:
        return "Quiz Attempts must be a non-negative integer."
    if study_hours < 0.0:
        return "Daily Study Hours must be non-negative."
    return None


def plot_contributions(result: Dict[str, object]) -> plt.Figure:
    """Create a horizontal bar chart of linear score contributions."""
    labels = ["Intercept (Baseline Offset)"] + [
        c["label"] for c in result["contributions"]
    ]
    values = [result["intercept"]] + [
        c["contribution"] for c in result["contributions"]
    ]
    colors = ["#718096"] + ["#1D4E89", "#008B9E", "#2B6CB0", "#319795"]

    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    y_pos = range(len(labels))
    bars = ax.barh(y_pos, values, color=colors, height=0.55)
    ax.set_yticks(list(y_pos))
    ax.set_yticklabels(labels, fontsize=9.5)
    ax.invert_yaxis()
    ax.set_xlabel("Contribution to Predicted Score (Points)", fontsize=9.5)
    ax.set_title(
        "Linear Model Breakdown (Statistical Associations, Not Causal Proof)",
        fontsize=10.5,
        fontweight="bold",
        color="#1D4E89",
    )
    max_val = max(values) if values else 10.0
    ax.set_xlim(0, max(max_val * 1.25, 10.0))
    for bar, val in zip(bars, values):
        ax.text(
            val + 0.5,
            bar.get_y() + bar.get_height() / 2,
            f"+{val:.2f} pts",
            va="center",
            fontsize=8.8,
            fontweight="bold",
            color="#2D3748",
        )
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    plt.tight_layout()
    return fig


def main() -> None:
    # 1. Dashboard Overview Header
    st.markdown(
        """
        <div class="main-header">
            <h1>🎓 Student Performance Predictor</h1>
            <p>Case Study No. 6 — Regression for an EdTech Platform | B.Tech CSE (Semester III) | Machine Learning Fundamentals</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Check trained model availability gracefully
    bundle = load_model_bundle()
    if bundle is None:
        st.error(
            f"Trained model file not found at `{MODEL_PATH.relative_to(PROJECT_ROOT)}`. "
            "Please generate the dataset and train the model first by running:\n\n"
            "`python src/generate_dataset.py && python src/train_model.py`"
        )
        st.stop()

    st.markdown(
        """
        <div class="disclosure-box">
            <strong>Purpose &amp; Academic Disclosure:</strong> This dashboard estimates a student's continuous final examination score (0–100)
            from term-time engagement indicators using <strong>supervised Linear Regression</strong> so mentors can offer timely, supportive guidance.
            All reported evaluation metrics come from a <strong>synthetic dataset (n = 800, seed = 42)</strong> created for this academic project
            and are <strong>not</strong> evidence of real-world predictive performance.
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Top KPI cards (Selected model + actual test metrics)
    k1, k2, k3, k4 = st.columns(4)
    cards = [
        (k1, "Selected Model", str(bundle["selected_model_name"])),
        (k2, "Test MAE (n = 160)", "6.386 pts"),
        (k3, "Test RMSE (n = 160)", "8.144 pts"),
        (k4, "Test R² Score", "0.6445"),
    ]
    for col, label, val in cards:
        col.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">{label}</div>
                <div class="metric-value">{val}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.divider()

    # Initialize session state defaults for inputs
    if "attendance_input" not in st.session_state:
        st.session_state.attendance_input = 75.0
        st.session_state.assignment_input = 70.0
        st.session_state.quiz_input = 8
        st.session_state.study_input = 2.0
    if "prediction_result" not in st.session_state:
        st.session_state.prediction_result = None
        st.session_state.submitted_inputs = None

    # 2. Student Input Section
    st.subheader("1. Student Learning Indicators")
    col_ex, col_note = st.columns([1.2, 2.8])
    with col_ex:
        if st.button("Load Example Student Profile", help="Pre-fill Attendance 65%, Assignments 58, Quizzes 6, Study 1.5 hrs/day"):
            st.session_state.attendance_input = 65.0
            st.session_state.assignment_input = 58.0
            st.session_state.quiz_input = 6
            st.session_state.study_input = 1.5
            st.session_state.prediction_result = None
    with col_note:
        st.caption(
            "Example profile values: Attendance = 65%, Assignment Marks = 58/100, Quiz Attempts = 6, Daily Study Hours = 1.5 hrs/day. "
            "Click **Predict Performance** below to run the saved Linear Regression model."
        )

    with st.form("prediction_form"):
        c1, c2 = st.columns(2)
        with c1:
            attendance = st.slider(
                "Attendance (%)",
                min_value=0.0,
                max_value=100.0,
                value=float(st.session_state.attendance_input),
                step=0.5,
                help="Cumulative class attendance percentage (0% to 100%).",
            )
            quizzes = st.number_input(
                "Quiz Attempts",
                min_value=0,
                max_value=30,
                value=int(st.session_state.quiz_input),
                step=1,
                help="Non-negative integer count of formative practice quizzes attempted.",
            )
        with c2:
            assignment = st.slider(
                "Assignment Marks (/100)",
                min_value=0.0,
                max_value=100.0,
                value=float(st.session_state.assignment_input),
                step=0.5,
                help="Average marks scored across term assignments (0 to 100).",
            )
            study_hours = st.number_input(
                "Daily Study Hours (hrs/day)",
                min_value=0.0,
                max_value=16.0,
                value=float(st.session_state.study_input),
                step=0.1,
                help="Average daily self-study hours logged on the platform (non-negative).",
            )

        submitted = st.form_submit_button("Predict Performance", type="primary")

    if submitted:
        err = validate_inputs(attendance, assignment, int(quizzes), study_hours)
        if err:
            st.error(err)
        else:
            st.session_state.attendance_input = attendance
            st.session_state.assignment_input = assignment
            st.session_state.quiz_input = int(quizzes)
            st.session_state.study_input = study_hours
            st.session_state.submitted_inputs = {
                "attendance_pct": attendance,
                "assignment_marks": assignment,
                "quiz_attempts": int(quizzes),
                "study_hours": study_hours,
            }
            st.session_state.prediction_result = predict_student_profile(
                attendance_pct=attendance,
                assignment_marks=assignment,
                quiz_attempts=int(quizzes),
                study_hours=study_hours,
            )

    # 3. Prediction Results, Feature Analysis & Mentoring Recommendations
    if st.session_state.prediction_result is not None:
        res = st.session_state.prediction_result
        plan = res["mentoring_plan"]
        pred_score = float(res["predicted_score"])
        inputs = st.session_state.submitted_inputs

        st.divider()
        st.subheader("2. Prediction Results")

        r_left, r_right = st.columns([1.4, 1.6])
        with r_left:
            st.markdown(
                f"""
                <div class="score-banner">
                    <div class="metric-label">Predicted Final Examination Score</div>
                    <h2>{pred_score:.1f} / 100</h2>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.progress(min(max(pred_score / 100.0, 0.0), 1.0))
            st.caption(
                "Output handling: Raw model estimates are clipped to the valid examination score range [0, 100]. "
                "On unseen synthetic test data, predictions have an average error (MAE) of ±6.39 points."
            )

        with r_right:
            st.markdown(f"**Support Tier:** {plan['support_tier']}")
            st.info(plan["supportive_message"])
            if plan["trigger_mentor_review"]:
                st.warning(
                    f"**Mentoring Review Status:** Recommended (below illustrative {ASSUMED_SUPPORT_THRESHOLD:.0f}/100 threshold)"
                )
            else:
                st.success(
                    f"**Mentoring Review Status:** Not triggered automatically (≥ {ASSUMED_SUPPORT_THRESHOLD:.0f}/100 illustrative threshold)"
                )

        # Display submitted student inputs clearly
        i1, i2, i3, i4 = st.columns(4)
        i1.metric("Attendance", f"{inputs['attendance_pct']:.1f}%")
        i2.metric("Assignment Marks", f"{inputs['assignment_marks']:.1f} / 100")
        i3.metric("Quiz Attempts", f"{inputs['quiz_attempts']}")
        i4.metric("Daily Study Hours", f"{inputs['study_hours']:.1f} hrs/day")

        # Feature Analysis Section
        st.subheader("3. Feature Analysis & Model Contributions")
        fa_left, fa_right = st.columns([1.3, 1.0])
        with fa_left:
            fig = plot_contributions(res)
            st.pyplot(fig)
            plt.close(fig)
        with fa_right:
            contrib_df = pd.DataFrame(res["contributions"])[
                ["label", "value", "coefficient", "contribution"]
            ]
            contrib_df.columns = ["Indicator", "Value", "Model Weight", "Score Contribution"]
            st.dataframe(contrib_df, width="stretch", hide_index=True)
            st.caption(
                "**Important:** Model coefficients and contributions reflect **statistical associations** in the simulated dataset, "
                "not proven causal effects. Higher attendance or study hours do not guarantee a specific exam score."
            )

        # Mentoring Recommendation Section
        st.subheader("4. Mentoring Recommendations")
        st.markdown(
            f"- **Illustrative Threshold:** `{ASSUMED_SUPPORT_THRESHOLD:.0f} / 100` (academic demonstration only—never used to label or penalise students).\n"
            f"- **Supportive Guidance:** {plan['supportive_message']}"
        )
        st.markdown("**Suggested Supportive Actions:**")
        for idx, action in enumerate(plan["suggested_actions"], start=1):
            st.markdown(f"{idx}. {action}")
        st.caption(f"Human Oversight Policy: {plan['human_oversight_note']}")

    st.divider()

    # 4. Model Information, Early vs Late Analysis, and Ethics Tabs
    st.subheader("5. Model Transparency, Term Timing & Ethics")
    tab_model, tab_timing, tab_ethics = st.tabs(
        ["Model Information", "Early-Term vs. Late-Term", "Ethical Considerations"]
    )

    with tab_model:
        st.markdown(
            """
            **How Linear Regression Works:** Linear Regression estimates a student's score as a weighted sum of the four educational
            indicators plus an intercept (`Predicted Score = 15.22 + 0.2526×Attendance + 0.5157×Assignments + 0.9722×Quizzes + 0.2852×StudyHours`).

            **Why Linear Regression Was Selected:** Decision Tree and Random Forest models were also evaluated on the exact same unseen test split (`n = 160`).
            Linear Regression was chosen for its **complete equation-level interpretability** and its **slightly better RMSE (8.144) and R² (0.6445)**,
            even though Random Forest achieved a marginally lower MAE (`6.302` vs. `6.386`).
            """
        )
        comp_df = load_csv_safely("model_comparison.csv")
        if comp_df is not None:
            st.dataframe(
                comp_df[["Algorithm", "MAE", "RMSE", "R2", "Interpretability"]],
                width="stretch",
                hide_index=True,
            )
        else:
            st.info("Run `python src/evaluate_model.py` to generate `outputs/model_comparison.csv`.")

        st.markdown(
            """
            - **MAE (Mean Absolute Error):** Average absolute difference between actual and predicted scores (in exam marks).
            - **RMSE (Root Mean Squared Error):** Penalises larger prediction errors more heavily by squaring residuals before averaging.
            - **R² Score:** Proportion of variance in exam scores explained by the model (`0.6445` = 64.5% on synthetic data; a low R² indicates substantial influence from unobserved factors).
            """
        )
        comp_img = OUTPUTS_DIR / "model_comparison.png"
        if comp_img.exists():
            st.image(str(comp_img), caption="Model Comparison on Unseen Simulated Test Set (n = 160)", width="stretch")

    with tab_timing:
        st.markdown(
            """
            Predictions were evaluated separately at **Week 2**, **Week 6**, and **Week 10** using only the indicators available at each checkpoint
            (preventing future-information leakage). Based on this synthetic experiment, predictions become more reliable as more term data accumulates,
            while **Week 6** offers a practical balance between reliability and remaining mentoring time. These results are from simulated data and
            have not been validated on real students.
            """
        )
        stage_df = load_csv_safely("early_vs_late_comparison.csv")
        if stage_df is not None:
            st.dataframe(
                stage_df[["Stage", "Num_Features", "MAE", "RMSE", "R2", "Intervention_Utility"]],
                width="stretch",
                hide_index=True,
            )
        stage_img = OUTPUTS_DIR / "early_vs_late_prediction.png"
        if stage_img.exists():
            st.image(str(stage_img), caption="Week 2 vs. Week 6 vs. Week 10 Prediction Performance", width="stretch")

    with tab_ethics:
        st.markdown(
            """
            - **Avoiding Unfair Labelling & Self-Fulfilling Prophecies:** Labelling students as "weak" or "failures" can lower confidence,
              alter instructor expectations, and reduce learning opportunities. Outputs are framed strictly as supportive guidance.
            - **Human Mentor Supervision:** Predictions must never automatically determine a student's academic status or trigger punitive action.
              A human mentor always reviews context directly with the student.
            - **Correlation vs. Causation:** Engagement indicators are statistical *signs* that may reflect underlying challenges (e.g., commute,
              health, or resource access), not direct causes of exam outcomes.
            - **Student Consent, Privacy & Secure Storage:** Collect only minimal educational indicators with informed student consent, store logs
              with role-based access control, delete predictive logs after term completion, and let students correct inaccurate records.
            """
        )


if __name__ == "__main__":
    main()
