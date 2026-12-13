"""
Generate the 8-10 page academic PDF report (report/final_report.pdf)
for Case Study No. 6: Student Performance Predictor.

Uses actual computed metrics from outputs/ and embeds the generated charts.
Contains zero source code, adhering to the official case study submission guidelines.
"""

from pathlib import Path
from typing import List

import joblib
import pandas as pd
from pypdf import PdfReader
from reportlab.graphics.shapes import Drawing, Line, Polygon, Rect, String
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

NAVY = colors.HexColor("#1D4E89")
TEAL = colors.HexColor("#008B9E")
SLATE = colors.HexColor("#2D3748")
LIGHT_BG = colors.HexColor("#F0F4F8")
BORDER_GRAY = colors.HexColor("#CBD5E0")
ACCENT_BG = colors.HexColor("#EBF8FF")


def build_styles():
    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="ReportTitle",
            fontName="Helvetica-Bold",
            fontSize=20,
            leading=24,
            textColor=NAVY,
            alignment=TA_CENTER,
            spaceAfter=6,
        )
    )
    styles.add(
        ParagraphStyle(
            name="ReportSubtitle",
            fontName="Helvetica",
            fontSize=11,
            leading=15,
            textColor=TEAL,
            alignment=TA_CENTER,
            spaceAfter=14,
        )
    )
    styles.add(
        ParagraphStyle(
            name="SectionHeading",
            fontName="Helvetica-Bold",
            fontSize=12.5,
            leading=16,
            textColor=NAVY,
            spaceBefore=10,
            spaceAfter=4,
        )
    )
    styles.add(
        ParagraphStyle(
            name="SubHeading",
            fontName="Helvetica-Bold",
            fontSize=10.5,
            leading=14,
            textColor=TEAL,
            spaceBefore=6,
            spaceAfter=3,
        )
    )
    styles.add(
        ParagraphStyle(
            name="Body",
            fontName="Helvetica",
            fontSize=10.0,
            leading=14.8,
            textColor=SLATE,
            alignment=TA_JUSTIFY,
            spaceAfter=6.5,
        )
    )
    styles.add(
        ParagraphStyle(
            name="BulletItem",
            fontName="Helvetica",
            fontSize=9.7,
            leading=14.0,
            textColor=SLATE,
            leftIndent=14,
            bulletIndent=4,
            spaceAfter=4,
        )
    )
    styles.add(
        ParagraphStyle(
            name="Callout",
            fontName="Helvetica-Oblique",
            fontSize=9.2,
            leading=13,
            textColor=NAVY,
            backColor=ACCENT_BG,
            borderPadding=7,
            spaceBefore=4,
            spaceAfter=6,
        )
    )
    styles.add(
        ParagraphStyle(
            name="Caption",
            fontName="Helvetica-Oblique",
            fontSize=8.3,
            leading=11,
            textColor=colors.HexColor("#4A5568"),
            alignment=TA_CENTER,
            spaceBefore=2,
            spaceAfter=8,
        )
    )
    return styles


def make_table(data: List[List[str]], col_widths: List[float]) -> Table:
    hdr_style = ParagraphStyle(
        "TableHeader",
        fontName="Helvetica-Bold",
        fontSize=8.5,
        leading=11,
        textColor=colors.white,
    )
    cell_style = ParagraphStyle(
        "TableCell",
        fontName="Helvetica",
        fontSize=8.3,
        leading=11.2,
        textColor=SLATE,
    )
    wrapped_data = []
    for r_idx, row in enumerate(data):
        st = hdr_style if r_idx == 0 else cell_style
        wrapped_data.append([Paragraph(str(cell), st) for cell in row])

    t = Table(wrapped_data, colWidths=col_widths, repeatRows=1)
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
                ("GRID", (0, 0), (-1, -1), 0.45, BORDER_GRAY),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return t


def make_pipeline_flowchart() -> Drawing:
    """Create a clean horizontal flowchart of the leakage-free ML pipeline."""
    d = Drawing(480, 70)
    steps = [
        ("1. Load & Validate", "800 simulated rows"),
        ("2. Ethical Filter", "Exclude ID & sensitive"),
        ("3. 80:20 Split", "640 Train / 160 Test"),
        ("4. Fit Imputer", "Median on Train only"),
        ("5. Train & Evaluate", "MAE, RMSE, R2"),
    ]
    box_w = 84
    gap = 12
    for i, (title, sub) in enumerate(steps):
        x = i * (box_w + gap)
        d.add(
            Rect(
                x,
                14,
                box_w,
                42,
                rx=5,
                ry=5,
                fillColor=ACCENT_BG,
                strokeColor=NAVY,
                strokeWidth=1,
            )
        )
        d.add(
            String(
                x + box_w / 2,
                39,
                title,
                fontName="Helvetica-Bold",
                fontSize=7.2,
                fillColor=NAVY,
                textAnchor="middle",
            )
        )
        d.add(
            String(
                x + box_w / 2,
                25,
                sub,
                fontName="Helvetica",
                fontSize=6.6,
                fillColor=SLATE,
                textAnchor="middle",
            )
        )
        if i < len(steps) - 1:
            ax1 = x + box_w + 1
            ax2 = x + box_w + gap - 2
            d.add(Line(ax1, 35, ax2, 35, strokeColor=TEAL, strokeWidth=1.2))
            d.add(
                Polygon(
                    [ax2 - 3, 38, ax2 + 1, 35, ax2 - 3, 32],
                    fillColor=TEAL,
                    strokeColor=TEAL,
                )
            )
    return d


def make_mentoring_flowchart() -> Drawing:
    """Create a 3-layer human-in-the-loop mentoring decision flowchart."""
    d = Drawing(480, 68)
    boxes = [
        ("Layer 1: Model Estimate", "Predicted Score (e.g. 54.2)", ACCENT_BG),
        ("Layer 2: Support Trigger", "Below 60? Flag for Review", LIGHT_BG),
        ("Layer 3: Human Decision", "Mentor + Student Dialogue", colors.HexColor("#E6FFFA")),
    ]
    w, gap = 144, 24
    for i, (t, s, bg) in enumerate(boxes):
        x = i * (w + gap)
        d.add(Rect(x, 12, w, 44, rx=5, ry=5, fillColor=bg, strokeColor=NAVY, strokeWidth=1))
        d.add(String(x + w / 2, 39, t, fontName="Helvetica-Bold", fontSize=8.0, fillColor=NAVY, textAnchor="middle"))
        d.add(String(x + w / 2, 24, s, fontName="Helvetica", fontSize=7.3, fillColor=SLATE, textAnchor="middle"))
        if i < len(boxes) - 1:
            ax1, ax2 = x + w + 2, x + w + gap - 3
            d.add(Line(ax1, 34, ax2, 34, strokeColor=TEAL, strokeWidth=1.4))
            d.add(Polygon([ax2 - 4, 37, ax2 + 1, 34, ax2 - 4, 31], fillColor=TEAL, strokeColor=TEAL))
    return d


def header_footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#718096"))
    canvas.drawString(
        0.65 * inch,
        A4[1] - 0.42 * inch,
        "Case Study No. 6 | Student Performance Predictor (Regression for an EdTech Platform)",
    )
    canvas.drawRightString(
        A4[0] - 0.65 * inch,
        A4[1] - 0.42 * inch,
        "B.Tech CSE Sem III | ML Fundamentals",
    )
    canvas.drawString(
        0.65 * inch,
        0.40 * inch,
        "Note: Experimental results use a simulated synthetic dataset (n = 800, seed = 42).",
    )
    canvas.drawRightString(
        A4[0] - 0.65 * inch,
        0.40 * inch,
        f"Page {doc.page}",
    )
    canvas.restoreState()


def generate_pdf() -> None:
    root = Path(__file__).resolve().parent.parent
    out_pdf = root / "report" / "final_report.pdf"
    out_pdf.parent.mkdir(parents=True, exist_ok=True)

    comp_df = pd.read_csv(root / "outputs" / "model_comparison.csv")
    stage_df = pd.read_csv(root / "outputs" / "early_vs_late_comparison.csv")
    bundle = joblib.load(root / "models" / "trained_model.pkl")
    lr_reg = bundle["selected_pipeline"].named_steps["regressor"]

    styles = build_styles()
    doc = SimpleDocTemplate(
        str(out_pdf),
        pagesize=A4,
        leftMargin=0.65 * inch,
        rightMargin=0.65 * inch,
        topMargin=0.65 * inch,
        bottomMargin=0.62 * inch,
    )

    story = []

    # --- Cover / Title Block ---
    story.append(Spacer(1, 14))
    story.append(Paragraph("Student Performance Predictor", styles["ReportTitle"]))
    story.append(
        Paragraph(
            "Regression for an EdTech Platform | Case Study No. 6<br/>"
            "B.Tech CSE (2025-29) | Semester III | Machine Learning Fundamentals",
            styles["ReportSubtitle"],
        )
    )
    meta_rows = [
        ["Project Attribute", "Details"],
        ["Case Study Title", "Student Performance Predictor (Regression for an EdTech Platform)"],
        ["Problem Type", "Supervised Machine Learning — Continuous Regression"],
        ["Dataset Status", "Synthetic / Simulated (n = 800 students, seed = 42, 80:20 train-test split)"],
        ["Models Compared", "Linear Regression (Selected), Decision Tree Regressor, Random Forest Regressor"],
        ["Selected Model Metrics", "Week 10 Test MAE = 6.386 | RMSE = 8.144 | R2 = 0.6445 (n = 160 unseen)"],
        ["Recommended Checkpoint", "Week 6 (Mid-Term) for mentoring balance; Week 10 for pre-final review"],
    ]
    story.append(make_table(meta_rows, [1.85 * inch, 5.05 * inch]))
    story.append(Spacer(1, 8))
    story.append(
        Paragraph(
            "<b>Academic Disclosure:</b> No real student dataset was supplied with this case study. "
            "All quantitative results in this report are computed from a reproducible synthetic dataset "
            "of 800 simulated students (random seed = 42), created solely for educational demonstration.",
            styles["Callout"],
        )
    )
    story.append(Paragraph("Executive Summary", styles["SectionHeading"]))
    story.append(
        Paragraph(
            "This report presents an end-to-end, ethically grounded machine learning solution for Case Study No. 6 "
            "(Student Performance Predictor). Using four non-sensitive, term-time educational indicators—attendance, "
            "assignment marks, quiz attempts, and study hours—we formulate score estimation as a supervised regression "
            "task to help mentors offer timely academic support without labelling or discouraging learners. Across an "
            "unseen 20% test split (n = 160), an interpretable Linear Regression model achieves MAE = 6.386, RMSE = 8.144, "
            "and R<super>2</super> = 0.6445, matching Random Forest accuracy while remaining fully transparent. Comparing "
            "Week 2, Week 6, and Week 10 checkpoints demonstrates why Week 6 offers the best practical balance between "
            "predictive reliability and time remaining for mentoring.",
            styles["Body"],
        )
    )
    story.append(PageBreak())

    # 1. Introduction & Problem Understanding
    story.append(Paragraph("1. Introduction and Problem Understanding", styles["SectionHeading"]))
    story.append(
        Paragraph(
            "Online learning and EdTech platforms routinely record engagement signals such as class attendance, "
            "assignment marks, practice quiz attempts, and study hours. When reviewed early enough in an academic term, "
            "these signals can help academic mentors identify learners who may benefit from timely guidance before the final "
            "examination. However, predictive analytics in education carries real human risks: labelling a student as a "
            "'weak performer' or 'likely failure' can harm confidence and create self-fulfilling prophecies.",
            styles["Body"],
        )
    )

    # 2. Problem Statement & Objectives
    story.append(Paragraph("2. Problem Statement and Objectives", styles["SectionHeading"]))
    story.append(
        Paragraph(
            "The goal is to estimate a student's continuous final examination score (0 to 100) using term-time learning "
            "indicators so mentors can offer supportive, non-punitive intervention. Because the target variable is a "
            "continuous numerical score, this is a <b>supervised regression</b> problem. Why regression rather than "
            "classification or clustering? Classification forces an arbitrary pass/fail boundary early on and discards how "
            "close a student is to a support threshold, while clustering has no target score to calibrate mentoring actions.",
            styles["Body"],
        )
    )
    for b in [
        "<b>Data Objective:</b> Select indicators available early in the term and justify excluding sensitive attributes.",
        "<b>Model Objective:</b> Explain how regression estimates scores and what a low R<super>2</super> implies.",
        "<b>Evaluation Objective:</b> Select metrics and define when predictions are reliable enough to trigger mentoring.",
        "<b>Decision Objective:</b> Communicate predictions supportively and demonstrate a complete student profile.",
    ]:
        story.append(Paragraph(f"&bull; {b}", styles["BulletItem"]))

    # 3. Assumptions & Dataset Description
    story.append(Paragraph("3. Assumptions and Dataset Description", styles["SectionHeading"]))
    story.append(
        Paragraph(
            "Because no dataset was provided, we generated 800 synthetic student records across a 10-week term "
            "(with checkpoints at Week 2, Week 6, and Week 10). Key assumptions: (a) attendance, assignment marks, and "
            "final exam scores lie in [0, 100]; (b) quiz attempts range from 0 to 12 by Week 10; (c) study hours average "
            "0.3 to 6.0 hours/day; (d) ~1.5% missingness occurs in self-reported study hours (12 rows) and mid-term "
            "assignments (10 rows) to reflect real logging gaps; and (e) unobserved factors (exam anxiety, health, prior "
            "preparation) add realistic variance (std = 7.5 points) so scores are not a deterministic formula.",
            styles["Body"],
        )
    )
    dd_rows = [
        ["Column", "Stage / Role", "Range / Type", "Description"],
        ["student_id", "Identifier (Excluded)", "STU0001-STU0800", "Unique ID; never used as a model feature."],
        ["attendance_pct", "Week 10 Predictor", "18.0 - 100.0 (%)", "Cumulative class attendance percentage by Week 10."],
        ["assignment_marks", "Week 10 Predictor", "15.0 - 100.0", "Average score across term assignments (out of 100)."],
        ["quiz_attempts", "Week 10 Predictor", "0 - 12 (integer)", "Total formative practice quizzes attempted by Week 10."],
        ["study_hours", "Week 10 Predictor", "0.3 - 6.0 (hrs/day)", "Average daily self-study hours logged on platform."],
        ["final_exam_score", "Target Variable", "12.0 - 99.0", "Continuous final examination score (never an input)."],
    ]
    story.append(make_table(dd_rows, [1.15 * inch, 1.25 * inch, 1.15 * inch, 3.35 * inch]))
    story.append(Spacer(1, 5))

    # 4. Data & Feature Analysis + Ethical Exclusions
    story.append(Paragraph("4. Data, Feature Analysis, and Ethical Exclusions", styles["SectionHeading"]))
    story.append(
        Paragraph(
            "Only educational engagement indicators are used. Sensitive attributes—religion, caste, race/ethnicity, "
            "gender, family income, and disability status—are strictly excluded. Including them risks encoding historical "
            "inequities into automated predictions and violating student privacy. Furthermore, <b>correlation is not "
            "causation</b>: low attendance or fewer quiz attempts may be <i>signs</i> of an underlying difficulty (such as "
            "commuting barriers, illness, or caregiving duties) rather than direct causes of lower exam scores.",
            styles["Body"],
        )
    )
    excl_rows = [
        ["Excluded Category", "Examples", "Reason for Exclusion"],
        ["Personal / Sensitive", "Gender, religion, caste, race, income, disability", "Prevents algorithmic discrimination and protects student privacy."],
        ["Identifiers", "student_id", "Arbitrary label with zero genuine predictive meaning."],
        ["Future / Target", "final_exam_score, post-exam grades", "Prevents target leakage; unavailable at prediction time."],
    ]
    story.append(make_table(excl_rows, [1.35 * inch, 2.35 * inch, 3.2 * inch]))
    story.append(Spacer(1, 5))
    story.append(Image(str(root / "outputs" / "eda_relationships.png"), width=6.7 * inch, height=2.15 * inch))
    story.append(
        Paragraph(
            "Figure 1: Positive statistical associations between Week 10 indicators and final exam scores (n = 800 simulated students).",
            styles["Caption"],
        )
    )

    # 5. Feature Availability at Weeks 2, 6, 10
    story.append(Paragraph("5. Feature Availability at Weeks 2, 6, and 10", styles["SectionHeading"]))
    story.append(
        Paragraph(
            "An early-warning model must only use data that actually exists at the moment of prediction. Using Week 10 "
            "marks to predict at Week 2 would constitute future-information leakage.",
            styles["Body"],
        )
    )
    wk_rows = [
        ["Stage", "Available Features", "Not Yet Available", "Why Useful & Expected Quality"],
        [
            "Week 2\n(Early-Term)",
            "Attendance %, Initial Quiz Attempts (0-3), Early Study Hours",
            "Graded Assignments, Mid-term / Final Scores",
            "Spots early disengagement; noisy because habits are still forming.",
        ],
        [
            "Week 6\n(Mid-Term)",
            "Cumulative Attendance %, Assignment Marks (1-2), Quizzes (0-8), Study Hours",
            "Late-term Assignments, Final Exam Score",
            "First graded assignment marks sharply improve reliability while leaving 4 weeks for support.",
        ],
        [
            "Week 10\n(Late-Term)",
            "Full-term Attendance %, Assignment Marks, Quizzes (0-12), Study Hours",
            "Final Exam Score",
            "Highest accuracy, but minimal time remains before the exam for deep remediation.",
        ],
    ]
    story.append(make_table(wk_rows, [0.95 * inch, 2.05 * inch, 1.5 * inch, 2.4 * inch]))
    story.append(Spacer(1, 5))

    # 6. Data Preprocessing
    story.append(Paragraph("6. Data Preprocessing Pipeline", styles["SectionHeading"]))
    story.append(
        Paragraph(
            "Validation confirmed 0 duplicate rows, 0 duplicate student IDs, and 0 out-of-range values. To prevent "
            "<b>data leakage</b>, the 800 records are split 80:20 (640 training, 160 testing, random state = 42) "
            "<i>before</i> fitting any preprocessing step. Median imputation is fitted strictly on training data to fill "
            "the 12 missing study-hour and 10 missing Week 6 assignment values. Feature scaling is intentionally omitted "
            "for the primary Linear Regression model so coefficients remain directly readable in natural units.",
            styles["Body"],
        )
    )
    story.append(make_pipeline_flowchart())
    story.append(
        Paragraph(
            "Figure 2: Leakage-free preprocessing and modelling pipeline (imputer fitted on training split only).",
            styles["Caption"],
        )
    )

    # 7. Regression Model Explanation
    story.append(Paragraph("7. Regression Model Explanation", styles["SectionHeading"]))
    story.append(
        Paragraph(
            "<b>Linear Regression</b> fits a weighted linear equation that minimizes the sum of squared errors between "
            "actual and predicted exam scores on the training set. Using our Week 10 training data (n = 640), the learned equation is:",
            styles["Body"],
        )
    )
    story.append(
        Paragraph(
            f"<b>Predicted Score = {lr_reg.intercept_:.2f} + ({lr_reg.coef_[0]:+.4f} &times; Attendance) "
            f"+ ({lr_reg.coef_[1]:+.4f} &times; Assignment Marks) + ({lr_reg.coef_[2]:+.4f} &times; Quiz Attempts) "
            f"+ ({lr_reg.coef_[3]:+.4f} &times; Study Hours)</b>",
            styles["Callout"],
        )
    )
    story.append(
        Paragraph(
            f"Here, the intercept ({lr_reg.intercept_:.2f}) represents the baseline mathematical offset when all inputs are zero "
            "(not a meaningful real-world student). Each coefficient shows the expected score change for a 1-unit increase "
            "in that indicator while holding others constant—for instance, +10 assignment marks corresponds to +5.16 predicted "
            "exam points. Linear Regression is transparent and easy to audit, though its main limitation is assuming additive, "
            "linear relationships.",
            styles["Body"],
        )
    )

    # 8. Comparison of Simple vs Richer Models
    story.append(Paragraph("8. Comparison of Simple vs Richer Models", styles["SectionHeading"]))
    story.append(
        Paragraph(
            "We compared Linear Regression against a depth-controlled <b>Decision Tree Regressor</b> (max_depth = 4, "
            "min_samples_leaf = 15 to curb overfitting) and a <b>Random Forest Regressor</b> (100 trees, max_depth = 6, "
            "min_samples_leaf = 10). Decision Trees split data into rectangular regions and capture nonlinearities, while "
            "Random Forests average 100 trees to reduce variance at the cost of individual-prediction transparency.",
            styles["Body"],
        )
    )
    m_rows = [["Algorithm", "MAE", "RMSE", "R2", "Interpretability", "Mentoring Suitability"]]
    for _, r in comp_df.iterrows():
        m_rows.append(
            [
                r["Algorithm"],
                f"{r['MAE']:.3f}",
                f"{r['RMSE']:.3f}",
                f"{r['R2']:.4f}",
                r["Interpretability"],
                r["Suitability_for_Mentoring"],
            ]
        )
    story.append(make_table(m_rows, [1.35 * inch, 0.55 * inch, 0.58 * inch, 0.58 * inch, 1.85 * inch, 1.99 * inch]))
    story.append(Spacer(1, 5))
    story.append(Image(str(root / "outputs" / "model_comparison.png"), width=6.6 * inch, height=2.0 * inch))
    story.append(
        Paragraph(
            "Figure 3: Unseen test-set performance across the three regression models (n = 160).",
            styles["Caption"],
        )
    )
    story.append(
        Paragraph(
            "<b>Model Selection Justification:</b> Why Linear Regression? It achieved the highest R<super>2</super> (0.6445) "
            "and lowest RMSE (8.144), while remaining within 0.084 MAE points of Random Forest (6.386 vs 6.302). Why not "
            "Random Forest or Decision Tree? Random Forest sacrifices equation-level clarity for virtually zero accuracy gain, "
            "and the Decision Tree produced coarser step-wise errors (R<super>2</super> = 0.6121). In educational mentoring, "
            "being able to explain <i>why</i> a score was estimated outweighs a 0.08-point MAE difference.",
            styles["Body"],
        )
    )

    # 9. Model Evaluation & Metric Interpretation
    story.append(Paragraph("9. Model Evaluation and Metric Interpretation", styles["SectionHeading"]))
    for b in [
        "<b>MAE (6.386 points):</b> On average, predictions differ from actual exam scores by ~6.4 points—intuitive for mentors.",
        "<b>RMSE (8.144 points):</b> Squares errors before averaging, penalising large misses more heavily than MAE.",
        "<b>R<super>2</super> Score (0.6445):</b> The model explains 64.5% of exam score variance on unseen test data.",
    ]:
        story.append(Paragraph(f"&bull; {b}", styles["BulletItem"]))
    story.append(
        Paragraph(
            "<b>What does a low R<super>2</super> imply?</b> A low R<super>2</super> (such as 0.38 at Week 2) means most "
            "score variation comes from factors outside the platform logs—such as prior conceptual foundation, personal "
            "stress, or exam-day conditions. Conversely, a high R<super>2</super> never guarantees fairness: a model can "
            "fit historical data closely while still systematically under-predicting disadvantaged learners. Evaluating on "
            "an unseen test split and inspecting residuals prevents overconfidence.",
            styles["Body"],
        )
    )
    story.append(
        Paragraph(
            "<b>Hand-Worked Illustrative Metric Example (3 Students):</b> Suppose three illustrative students have actual "
            "scores [70, 60, 80] and model predictions [66, 68, 78]. The errors are [+4, -8, +2]. Thus, "
            "<b>MAE</b> = (4 + 8 + 2) / 3 = <b>4.67 points</b>, while <b>RMSE</b> = sqrt((16 + 64 + 4) / 3) = "
            "sqrt(28) = <b>5.29 points</b>. Notice how the single 8-point error raises RMSE noticeably above MAE.",
            styles["Callout"],
        )
    )
    story.append(Image(str(root / "outputs" / "actual_vs_predicted.png"), width=4.0 * inch, height=3.25 * inch))
    story.append(
        Paragraph(
            "Figure 4: Actual vs Predicted scores on the unseen test set (Linear Regression).",
            styles["Caption"],
        )
    )
    story.append(Image(str(root / "outputs" / "residual_analysis.png"), width=6.5 * inch, height=2.3 * inch))
    story.append(
        Paragraph(
            "Figure 5: Residuals are roughly centred near zero without severe bias, though spread (~8 pts) underscores prediction uncertainty.",
            styles["Caption"],
        )
    )

    # 10. Early-Term vs Late-Term Prediction
    story.append(Paragraph("10. Early-Term vs Late-Term Prediction (Weeks 2, 6, and 10)", styles["SectionHeading"]))
    wk_perf_rows = [["Checkpoint", "Inputs", "MAE", "RMSE", "R2", "Mentoring Utility"]]
    for _, r in stage_df.iterrows():
        wk_perf_rows.append(
            [
                r["Stage"],
                str(int(r["Num_Features"])),
                f"{r['MAE']:.3f}",
                f"{r['RMSE']:.3f}",
                f"{r['R2']:.4f}",
                r["Intervention_Utility"],
            ]
        )
    story.append(make_table(wk_perf_rows, [1.2 * inch, 0.62 * inch, 0.55 * inch, 0.58 * inch, 0.58 * inch, 3.37 * inch]))
    story.append(Spacer(1, 5))
    story.append(Image(str(root / "outputs" / "early_vs_late_prediction.png"), width=6.4 * inch, height=2.3 * inch))
    story.append(
        Paragraph(
            "Figure 6: Prediction error drops and R<super>2</super> rises from Week 2 to Week 10, creating an accuracy-vs-time trade-off.",
            styles["Caption"],
        )
    )
    story.append(
        Paragraph(
            "Week 2 predictions have high error (MAE = 8.75, R<super>2</super> = 0.38) because no graded assignments exist yet. "
            "Week 6 provides a practical sweet spot: adding Assignments 1-2 boosts R<super>2</super> to 0.51 while still leaving "
            "four weeks for mentoring.",
            styles["Body"],
        )
    )

    # 11. Student Profile & Feature Contribution
    story.append(Paragraph("11. Student Profile and Feature Contribution Demonstration", styles["SectionHeading"]))
    story.append(
        Paragraph(
            "Consider the case-study profile: <b>Attendance = 65%</b>, <b>Assignment Marks = 58/100</b>, "
            "<b>Quiz Attempts = 6</b>, and <b>Study Hours = 1.5 hrs/day</b>. Passing these values into our trained "
            "Linear Regression model yields:",
            styles["Body"],
        )
    )
    prof_rows = [
        ["Component", "Student Value", "Learned Weight", "Contribution to Score"],
        ["Intercept (b0)", "-", "-", "+15.22 pts"],
        ["Attendance (%)", "65.0%", "+0.2526 / %", "+16.42 pts"],
        ["Assignment Marks", "58.0 / 100", "+0.5157 / mark", "+29.91 pts"],
        ["Quiz Attempts", "6 quizzes", "+0.9722 / quiz", "+5.83 pts"],
        ["Study Hours", "1.5 hrs/day", "+0.2852 / hr", "+0.43 pts"],
        ["Predicted Final Score", "-", "-", "67.8 / 100 (Test MAE +/- 6.4)"],
    ]
    story.append(make_table(prof_rows, [1.8 * inch, 1.3 * inch, 1.5 * inch, 2.3 * inch]))
    story.append(Spacer(1, 4))
    story.append(
        Paragraph(
            "<b>Supportive Interpretation & Suggested Actions:</b> This student is <i>not</i> failing, yet indicator checks "
            "show they may benefit from additional academic support: (1) empathically check for any attendance barriers and "
            "share recorded lectures; (2) offer guided assignment office hours; (3) suggest low-stakes practice quizzes; and "
            "(4) co-create a manageable daily study routine. For contrast, a student with 48% attendance, 44/100 assignment "
            "marks, 3 quiz attempts, and 0.8 hrs/day study time receives a predicted score of <b>53.2 / 100</b>, which falls "
            "below the 60.0 threshold and triggers a <i>Guided Academic Support</i> mentor check-in. Remember: feature weights "
            "show statistical association, not causation.",
            styles["Body"],
        )
    )
    story.append(Image(str(root / "outputs" / "feature_analysis.png"), width=6.4 * inch, height=2.25 * inch))
    story.append(
        Paragraph(
            "Figure 7: Standardized Linear Regression effect sizes vs Decision Tree feature importances.",
            styles["Caption"],
        )
    )

    # 12. Mentoring Decision & Intervention Threshold
    story.append(Paragraph("12. Mentoring Decision and Intervention Threshold", styles["SectionHeading"]))
    story.append(
        Paragraph(
            "We separate three distinct layers: (1) <b>Model Prediction</b> (statistical estimate with ~6.4-point MAE), "
            "(2) <b>Mentoring Recommendation</b> (support-triggering guideline), and (3) <b>Final Human Decision</b> (mentor + student). "
            "As an illustrative institutional assumption—<i>not</i> a universal standard—we propose triggering a supportive "
            "mentor check-in whenever a predicted score falls below <b>60.0 / 100</b> (with Priority Check-In below <b>50.0</b>). "
            "Why 60.0? Accounting for a ~6.4-point MAE, a 60.0 trigger catches students whose true trajectory may be near a 50-55 "
            "pass/borderline zone early enough to help, without overwhelming mentors. Predictions must never trigger punitive action.",
            styles["Body"],
        )
    )
    story.append(make_mentoring_flowchart())
    story.append(
        Paragraph(
            "Figure 8: Separation of automated estimation, support trigger, and final human mentoring decision.",
            styles["Caption"],
        )
    )

    # 13. Ethical Risks & Self-Fulfilling Prophecies
    story.append(Paragraph("13. Ethical Risks, Fairness, and Self-Fulfilling Prophecies", styles["SectionHeading"]))
    story.append(
        Paragraph(
            "<b>Self-Fulfilling Prophecies:</b> As Rosenthal and Jacobson (1968) demonstrated, expectations shape outcomes. "
            "If a student is labelled 'at-risk' or 'weak', their confidence and motivation can drop while instructors may "
            "unconsciously offer fewer challenging opportunities—causing the prediction to bring about the very outcome it feared. "
            "Mitigation requires framing outputs strictly as <i>'may benefit from additional support'</i> and keeping raw scores "
            "away from automated student-facing labels.",
            styles["Body"],
        )
    )
    story.append(
        Paragraph(
            "<b>Fairness & Synthetic Data Limits:</b> Educational data often reflects unequal access to quiet study spaces, "
            "internet bandwidth, or part-time work obligations. Because our dataset is synthetic, it cannot prove real-world "
            "fairness; any deployed system must audit prediction errors across student groups where legally and ethically permitted.",
            styles["Body"],
        )
    )

    # 14. Consent & Privacy Recommendations
    story.append(Paragraph("14. Consent and Privacy Recommendations", styles["SectionHeading"]))
    for b in [
        "<b>Informed Consent & Transparency:</b> Clearly inform students what indicators are collected, how predictions are computed, and that mentors—not algorithms—make decisions.",
        "<b>Purpose Limitation & Data Minimisation:</b> Use engagement logs strictly for academic support, never for grading, discipline, or admissions.",
        "<b>Security, Retention & Appeal:</b> Store data with role-based access control, delete predictive logs after term completion, and provide a simple channel for students to correct inaccurate attendance or study logs.",
    ]:
        story.append(Paragraph(f"&bull; {b}", styles["BulletItem"]))

    # 15. Final Recommendation & Decision Justification Summary
    story.append(Paragraph("15. Final Recommendation and Decision Justification", styles["SectionHeading"]))
    story.append(
        Paragraph(
            "We recommend deploying <b>Linear Regression</b> at <b>Week 6 (Mid-Term)</b> as a transparent decision-support aid "
            "for academic mentors, paired with a supportive, non-punitive check-in policy below an assumed 60/100 threshold. "
            "Linear Regression matches Random Forest accuracy (R<super>2</super> = 0.6445 vs 0.6442) while remaining fully "
            "auditable. Used responsibly with human judgement and student consent, it empowers early encouragement without "
            "reducing learners to numbers.",
            styles["Body"],
        )
    )
    just_rows = [
        ["Decision Area", "Why This Choice?", "Why Not the Alternatives?"],
        [
            "Task Formulation:\nRegression",
            "Target score (0-100) is continuous; preserves how close a student is to support thresholds.",
            "Classification loses score granularity; clustering lacks a target exam score.",
        ],
        [
            "Dataset:\nSimulated (n=800)",
            "Reproducible (seed=42), realistic noise, and excludes all sensitive attributes.",
            "No real dataset was provided; real sensitive attributes risk unfair bias.",
        ],
        [
            "Model:\nLinear Regression",
            "Highest R2 (0.6445), lowest RMSE (8.144), and direct equation-level transparency.",
            "Random Forest is opaque for zero gain; Decision Tree has coarser step errors.",
        ],
        [
            "Timing:\nWeek 6 Checkpoint",
            "Balances predictive reliability (R2=0.5115) with 4 weeks left for mentoring.",
            "Week 2 is too noisy (R2=0.3827); Week 10 leaves too little time to intervene.",
        ],
        [
            "Metrics:\nMAE, RMSE, R2",
            "MAE shows average error in marks; RMSE flags large errors; R2 shows variance explained.",
            "Single-metric evaluation hides large misses or overstates fairness.",
        ],
        [
            "Threshold:\nAssumed 60/100",
            "Buffers +/-6.4 MAE to catch borderline learners early for supportive review.",
            "Strict pass/fail cutoffs or automated penalties risk self-fulfilling prophecies.",
        ],
    ]
    story.append(make_table(just_rows, [1.3 * inch, 2.75 * inch, 2.85 * inch]))
    story.append(Spacer(1, 6))

    # 16. References
    refs = [
        "1. James, G., Witten, D., Hastie, T., & Tibshirani, R. (2021). <i>An Introduction to Statistical Learning</i> (2nd ed.). Springer.",
        "2. Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. <i>Journal of Machine Learning Research</i>, 12, 2825-2830.",
        "3. Rosenthal, R., & Jacobson, L. (1968). <i>Pygmalion in the Classroom: Teacher Expectation and Pupils' Intellectual Development</i>. Holt, Rinehart & Winston.",
        "4. UNESCO (2021). <i>AI and Education: Guidance for Policy-makers</i>. United Nations Educational, Scientific and Cultural Organization.",
    ]
    story.append(
        KeepTogether(
            [Paragraph("16. References", styles["SectionHeading"])]
            + [Paragraph(ref, styles["BulletItem"]) for ref in refs]
        )
    )

    doc.build(story, onFirstPage=header_footer, onLaterPages=header_footer)

    pages = len(PdfReader(str(out_pdf)).pages)
    print(f"Generated {out_pdf} ({pages} pages)")


if __name__ == "__main__":
    generate_pdf()
