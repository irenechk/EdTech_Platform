"""
Generate the 12-slide non-technical PowerPoint presentation
(presentation/final_presentation.pptx) for Case Study No. 6.
"""

from pathlib import Path
from typing import List

import joblib
import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

NAVY = RGBColor(0x1D, 0x4E, 0x89)
TEAL = RGBColor(0x00, 0x8B, 0x9E)
SLATE = RGBColor(0x2D, 0x37, 0x48)
MUTED = RGBColor(0x5A, 0x67, 0x78)
LIGHT_BG = RGBColor(0xF0, 0xF4, 0xF8)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
ACCENT_ORANGE = RGBColor(0xD9, 0x6B, 0x27)


def add_header(slide, title: str, subtitle: str = "") -> None:
    """Add a consistent navy top banner and slide title."""
    bar = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(1.05)
    )
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.55), Inches(0.15), Inches(12.2), Inches(0.85))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = title
    p.font.name = "Calibri"
    p.font.size = Pt(26)
    p.font.bold = True
    p.font.color.rgb = WHITE
    if subtitle:
        p2 = tf.add_paragraph()
        p2.text = subtitle
        p2.font.name = "Calibri"
        p2.font.size = Pt(13)
        p2.font.color.rgb = RGBColor(0xCB, 0xE4, 0xF9)


def add_footer(slide, page_num: int, total: int = 12) -> None:
    tb = slide.shapes.add_textbox(Inches(0.55), Inches(7.08), Inches(12.2), Inches(0.32))
    tf = tb.text_frame
    p = tf.paragraphs[0]
    p.text = (
        f"Case Study No. 6 | Student Performance Predictor (Simulated Data, n=800)   |   "
        f"Slide {page_num} of {total}"
    )
    p.font.name = "Calibri"
    p.font.size = Pt(10)
    p.font.color.rgb = MUTED


def add_bullets(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    bullets: List[str],
    font_size: int = 16,
) -> None:
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, text in enumerate(bullets):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = f"•  {text}"
        p.font.name = "Calibri"
        p.font.size = Pt(font_size)
        p.font.color.rgb = SLATE
        p.space_after = Pt(10)


def add_card(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    title: str,
    body_lines: List[str],
    accent_color: RGBColor = TEAL,
) -> None:
    card = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    card.fill.solid()
    card.fill.fore_color.rgb = LIGHT_BG
    card.line.color.rgb = accent_color
    card.line.width = Pt(1.5)

    tb = slide.shapes.add_textbox(
        Inches(left + 0.2), Inches(top + 0.15), Inches(width - 0.4), Inches(height - 0.3)
    )
    tf = tb.text_frame
    tf.word_wrap = True
    p0 = tf.paragraphs[0]
    p0.text = title
    p0.font.name = "Calibri"
    p0.font.size = Pt(17)
    p0.font.bold = True
    p0.font.color.rgb = accent_color
    p0.space_after = Pt(8)

    for line in body_lines:
        p = tf.add_paragraph()
        p.text = f"•  {line}"
        p.font.name = "Calibri"
        p.font.size = Pt(14)
        p.font.color.rgb = SLATE
        p.space_after = Pt(6)


def generate_pptx() -> None:
    root = Path(__file__).resolve().parent.parent
    out_pptx = root / "presentation" / "final_presentation.pptx"
    out_pptx.parent.mkdir(parents=True, exist_ok=True)

    comp_df = pd.read_csv(root / "outputs" / "model_comparison.csv")
    stage_df = pd.read_csv(root / "outputs" / "early_vs_late_comparison.csv")
    bundle = joblib.load(root / "models" / "trained_model.pkl")
    lr_reg = bundle["selected_pipeline"].named_steps["regressor"]

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # Slide 1: Title Slide
    s1 = prs.slides.add_slide(blank)
    bg = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(7.5))
    bg.fill.solid()
    bg.fill.fore_color.rgb = NAVY
    bg.line.fill.background()

    tb = s1.shapes.add_textbox(Inches(0.9), Inches(1.8), Inches(11.5), Inches(3.8))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "Student Performance Predictor"
    p.font.name = "Calibri"
    p.font.size = Pt(44)
    p.font.bold = True
    p.font.color.rgb = WHITE

    p2 = tf.add_paragraph()
    p2.text = "Regression for an EdTech Platform  |  Case Study No. 6"
    p2.font.name = "Calibri"
    p2.font.size = Pt(24)
    p2.font.color.rgb = RGBColor(0x8E, 0xDC, 0xE6)
    p2.space_before = Pt(14)

    p3 = tf.add_paragraph()
    p3.text = (
        "\nMachine Learning Fundamentals  |  B.Tech CSE (Semester III)\n"
        "Disclosure: All quantitative results use a simulated dataset (n = 800, seed = 42)."
    )
    p3.font.name = "Calibri"
    p3.font.size = Pt(16)
    p3.font.color.rgb = RGBColor(0xE2, 0xE8, 0xF0)
    p3.space_before = Pt(24)

    # Slide 2: Problem Statement
    s2 = prs.slides.add_slide(blank)
    add_header(s2, "Problem Statement", "Supporting learners early without unfair labelling")
    add_card(
        s2, 0.65, 1.45, 5.8, 5.2, "The EdTech Goal",
        [
            "Predict a student's final exam score (0-100) using term-time engagement signals.",
            "Inputs: Attendance, Assignment Marks, Quiz Attempts, and Study Hours.",
            "Give mentors an early signal so they can offer timely guidance.",
            "Formulated as Supervised Regression because the target score is continuous.",
        ],
        NAVY,
    )
    add_card(
        s2, 6.85, 1.45, 5.8, 5.2, "The Human Guardrail",
        [
            "Avoid labelling students as 'failures' or 'weak performers'.",
            "Prevent discouraging learners or triggering self-fulfilling prophecies.",
            "Indicators are statistical signs—not proof of personal ability.",
            "Model assists mentors; human judgement always makes the final decision.",
        ],
        ACCENT_ORANGE,
    )
    add_footer(s2, 2)

    # Slide 3: Project Objectives
    s3 = prs.slides.add_slide(blank)
    add_header(s3, "Project Objectives", "Four pillars guiding data, modelling, evaluation, and mentoring")
    add_card(s3, 0.65, 1.45, 5.8, 2.45, "1. Data", ["Choose early-term educational indicators.", "Strictly exclude sensitive personal attributes."], NAVY)
    add_card(s3, 6.85, 1.45, 5.8, 2.45, "2. Model", ["Explain how regression estimates scores.", "Interpret what a low R² means for predictability."], TEAL)
    add_card(s3, 0.65, 4.2, 5.8, 2.45, "3. Evaluation", ["Measure errors with MAE, RMSE, and R².", "Define when predictions are reliable enough for support."], TEAL)
    add_card(s3, 6.85, 4.2, 5.8, 2.45, "4. Decision", ["Communicate results supportively to students & mentors.", "Demonstrate a complete student profile & action plan."], NAVY)
    add_footer(s3, 3)

    # Slide 4: Simulated Dataset & Ethical Exclusions
    s4 = prs.slides.add_slide(blank)
    add_header(s4, "Dataset & Ethical Exclusions", "Simulated dataset (n = 800) with strict privacy boundaries")
    add_card(
        s4, 0.65, 1.45, 5.8, 5.2, "Simulated Dataset (Seed = 42)",
        [
            "800 synthetic student records (disclosed as simulated, not real students).",
            "80:20 train-test split (640 training, 160 unseen testing).",
            "Includes realistic exam-day variance so scores are not a trivial formula.",
            "~1.5% missing values handled via median imputation fitted on training data only.",
        ],
        NAVY,
    )
    add_card(
        s4, 6.85, 1.45, 5.8, 5.2, "What We Strictly Exclude (and Why)",
        [
            "Excluded Sensitive Data: Religion, caste, race, gender, family income, disability.",
            "Excluded Identifiers: student_id is never fed into the model.",
            "Excluded Future Data: Final exam scores or post-checkpoint grades.",
            "Correlation != Causation: Low attendance may reflect commuting or health barriers.",
        ],
        ACCENT_ORANGE,
    )
    add_footer(s4, 4)

    # Slide 5: Feature Availability (Week 2, 6, 10)
    s5 = prs.slides.add_slide(blank)
    add_header(s5, "Feature Availability: Week 2, Week 6 & Week 10", "Accuracy rises over time, while intervention window narrows")
    s5.shapes.add_picture(str(root / "outputs" / "early_vs_late_prediction.png"), Inches(0.55), Inches(1.35), width=Inches(7.3))
    w2 = stage_df.iloc[0]
    w6 = stage_df.iloc[1]
    w10 = stage_df.iloc[2]
    add_card(
        s5, 8.05, 1.45, 4.7, 5.2, "Timing Trade-Off",
        [
            f"Week 2 (3 inputs): R² = {w2['R2']:.2f}, MAE = {w2['MAE']:.1f} pts. High uncertainty; no assignments graded yet.",
            f"Week 6 (4 inputs): R² = {w6['R2']:.2f}, MAE = {w6['MAE']:.1f} pts. Best balance—4 weeks left to mentor.",
            f"Week 10 (4 inputs): R² = {w10['R2']:.2f}, MAE = {w10['MAE']:.1f} pts. Most accurate, but exam is imminent.",
        ],
        TEAL,
    )
    add_footer(s5, 5)

    # Slide 6: How Regression Works
    s6 = prs.slides.add_slide(blank)
    add_header(s6, "How the Regression Model Works", "A transparent weighted sum mentors can easily audit")
    add_card(
        s6, 0.65, 1.45, 12.0, 1.65, "Learned Linear Regression Equation (Week 10 Training Set, n = 640)",
        [
            f"Predicted Score = {lr_reg.intercept_:.2f}  +  ({lr_reg.coef_[0]:+.4f} × Attendance %)  +  "
            f"({lr_reg.coef_[1]:+.4f} × Assignment Marks)  +  ({lr_reg.coef_[2]:+.4f} × Quiz Attempts)  +  "
            f"({lr_reg.coef_[3]:+.4f} × Study Hours)"
        ],
        NAVY,
    )
    add_card(
        s6, 0.65, 3.4, 5.8, 3.25, "Why It Is Easy to Understand",
        [
            "Every input has a clear weight in real score points.",
            "Example: +10 assignment marks adds ~5.2 predicted points.",
            "Mentors can see exactly which indicator drove an estimate.",
        ],
        TEAL,
    )
    add_card(
        s6, 6.85, 3.4, 5.8, 3.25, "Key Limitations",
        [
            "Assumes straight-line relationships between inputs and score.",
            "Cannot observe exam stress, health, or prior background.",
            "Weights show statistical association, not cause and effect.",
        ],
        ACCENT_ORANGE,
    )
    add_footer(s6, 6)

    # Slide 7: Models Compared & Selection
    s7 = prs.slides.add_slide(blank)
    add_header(s7, "Models Compared & Final Selection", "Why simplicity and transparency win over complexity")
    s7.shapes.add_picture(str(root / "outputs" / "model_comparison.png"), Inches(0.55), Inches(1.45), width=Inches(7.7))
    add_card(
        s7, 8.45, 1.45, 4.3, 5.2, "Why Linear Regression?",
        [
            f"Highest R² ({comp_df.iloc[0]['R2']:.4f}) and lowest RMSE ({comp_df.iloc[0]['RMSE']:.2f}).",
            "Matches Random Forest accuracy without black-box complexity.",
            "Decision Tree (R² = 0.6121) has coarser step-like errors.",
            "Full transparency builds mentor and student trust.",
        ],
        NAVY,
    )
    add_footer(s7, 7)

    # Slide 8: Evaluation Metrics & Experimental Results
    s8 = prs.slides.add_slide(blank)
    add_header(s8, "Evaluation Metrics & Unseen Test Results", "What MAE, RMSE, and R² tell us about reliability")
    s8.shapes.add_picture(str(root / "outputs" / "actual_vs_predicted.png"), Inches(0.55), Inches(1.4), width=Inches(5.6))
    add_card(
        s8, 6.45, 1.45, 6.25, 5.2, "Interpreting Our Test Metrics (n = 160 Unseen)",
        [
            "MAE = 6.39 points: Average prediction error in exam marks.",
            "RMSE = 8.14 points: Penalises larger misses more heavily.",
            "R² = 0.6445: Explains 64.5% of score variation.",
            "What a low R² means: Much of exam performance depends on factors outside platform logs (health, stress, prior readiness).",
            "A high R² never guarantees fairness across student groups.",
        ],
        TEAL,
    )
    add_footer(s8, 8)

    # Slide 9: Student Profile & Prediction Demo
    s9 = prs.slides.add_slide(blank)
    add_header(s9, "Student Profile & Prediction Demonstration", "Turning a model estimate into supportive, non-labelling guidance")
    add_card(
        s9, 0.65, 1.45, 5.7, 5.2, "Sample Profile & Model Output",
        [
            "Attendance: 65%  ->  +16.42 pts",
            "Assignment Marks: 58 / 100  ->  +29.91 pts",
            "Quiz Attempts: 6  ->  +5.83 pts",
            "Study Hours: 1.5 hrs/day  ->  +0.43 pts (+15.22 intercept)",
            "Predicted Final Score: 67.8 / 100 (Test MAE +/- 6.4)",
        ],
        NAVY,
    )
    add_card(
        s9, 6.65, 1.45, 6.0, 5.2, "Supportive Actions (No Labels)",
        [
            "Framing: 'May benefit from optional academic support.'",
            "Check empathetically for barriers affecting attendance.",
            "Offer guided assignment office hours for feedback.",
            "Recommend low-stakes practice quizzes.",
            "Co-create a manageable daily study schedule.",
        ],
        TEAL,
    )
    add_footer(s9, 9)

    # Slide 10: Mentoring Policy & Intervention Threshold
    s10 = prs.slides.add_slide(blank)
    add_header(s10, "Mentoring Recommendations & Intervention Policy", "Separating automated estimates from human decisions")
    add_card(s10, 0.65, 1.55, 3.7, 2.7, "1. Model Prediction", ["Produces a numerical estimate (0-100) with +/- 6.4 pt MAE.", "Shared with mentors, not as a student grade."], NAVY)
    add_card(s10, 4.8, 1.55, 3.7, 2.7, "2. Support Trigger", ["Assumed threshold: < 60 / 100 triggers mentor review.", "Buffers +/- 6.4 MAE to catch borderline learners early."], TEAL)
    add_card(s10, 8.95, 1.55, 3.7, 2.7, "3. Human Decision", ["Mentor speaks with the student to understand context.", "Never used for punishment or academic penalties."], ACCENT_ORANGE)
    add_bullets(
        s10, 0.7, 4.65, 11.9, 2.0,
        [
            "Note: The 60/100 threshold is an institutional assumption—not a universal scientific standard.",
            "Contrasting example: A student with 48% attendance & 44 assignment marks (predicted 53.2) triggers Guided Support.",
        ],
        font_size=15,
    )
    add_footer(s10, 10)

    # Slide 11: Ethical Risks, Fairness & Privacy
    s11 = prs.slides.add_slide(blank)
    add_header(s11, "Ethical Risks, Fairness & Privacy Rules", "Protecting student dignity, agency, and data rights")
    add_card(
        s11, 0.65, 1.45, 5.8, 5.2, "Self-Fulfilling Prophecies & Fairness",
        [
            "Labelling students 'weak' reduces confidence and motivation.",
            "Teacher expectations can unconsciously narrow opportunities.",
            "Platform data reflects unequal access (internet, work, commute).",
            "Synthetic data cannot prove real-world fairness—audit regularly.",
        ],
        ACCENT_ORANGE,
    )
    add_card(
        s11, 6.85, 1.45, 5.8, 5.2, "Consent & Privacy Guidelines",
        [
            "Informed Consent: Explain what is collected and why.",
            "Purpose Limitation: Support only—never grading or discipline.",
            "Data Minimisation & Security: Role-based access, term-end deletion.",
            "Right to Appeal: Students can correct inaccurate logs.",
        ],
        NAVY,
    )
    add_footer(s11, 11)

    # Slide 12: Conclusion & Final Recommendation
    s12 = prs.slides.add_slide(blank)
    add_header(s12, "Conclusion & Final Recommendation", "Transparent, human-centred early support for EdTech learners")
    add_bullets(
        s12, 0.75, 1.6, 11.8, 4.8,
        [
            "Selected Model: Linear Regression—matches Random Forest accuracy (R² = 0.6445) with complete transparency.",
            "Recommended Timing: Week 6 (Mid-Term) balances reliability (R² = 0.51) with 4 weeks left for mentoring.",
            "Responsible Policy: Use an assumed 60/100 trigger strictly for supportive mentor check-ins, never penalties.",
            "Core Takeaway: Machine learning should empower human mentors with early insight—not replace empathy or judgement.",
        ],
        font_size=18,
    )
    add_footer(s12, 12)

    prs.save(str(out_pptx))
    print(f"Generated {out_pptx} ({len(prs.slides)} slides)")


if __name__ == "__main__":
    generate_pptx()
