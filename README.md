# Student Performance Predictor (Case Study No. 6)

**Subject:** Machine Learning Fundamentals | **Program:** B.Tech CSE (Semester III)  
**Case Study Title:** Student Performance Predictor (Regression for an EdTech Platform)

> **Important Disclosure:** No dataset was supplied with the official case study (`ml cs.pdf`). All data in `data/student_performance.csv` is **100% synthetic/simulated** (`n = 800`, `random_seed = 42`) for academic demonstration and is **not** collected from real students.

---

## 1. Problem Overview & ML Approach

An EdTech platform wants to estimate a student's final examination score (`0–100`) using term-time learning indicators so mentors can offer timely, supportive guidance without unfairly labelling or discouraging students.

- **Task Type:** Supervised Machine Learning **Regression** (continuous numerical target).
- **Inputs:** Attendance percentage, Assignment marks, Quiz attempts, and Study hours.
- **Strict Exclusions:** `student_id`, `final_exam_score` (target), future checkpoint data, and all sensitive personal attributes (religion, caste, race/ethnicity, gender, family income, disability status).
- **Models Compared:**
  1. **Linear Regression** (Primary interpretable baseline — **Selected**)
  2. **Decision Tree Regressor** (`max_depth=4, min_samples_leaf=15`)
  3. **Random Forest Regressor** (`n_estimators=100, max_depth=6, min_samples_leaf=10`)

---

## 2. Folder Structure

```text
Majorp/
├── ml cs.pdf                         # Official case study problem statement (source of truth)
├── README.md                         # Project documentation & reproducibility guide
├── requirements.txt                  # Python dependencies
├── data/
│   └── student_performance.csv       # Simulated dataset (800 students, seed=42)
├── notebooks/
│   └── model_training.ipynb          # Interactive walkthrough notebook
├── src/
│   ├── generate_dataset.py           # Generates synthetic dataset (Week 2, 6, 10 + target)
│   ├── data_preprocessing.py         # Validation, leakage-free 80:20 split, median imputer
│   ├── train_model.py                # Trains Linear Regression, Decision Tree, Random Forest
│   ├── evaluate_model.py             # Evaluates models, Week 2/6/10 comparison, generates plots
│   ├── mentoring_recommendations.py  # Supportive mentoring policy (assumed 60/100 trigger)
│   ├── prediction.py                 # Individual student profile prediction demonstration
│   ├── generate_report.py            # Builds 8-page academic PDF report (no code in PDF)
│   └── generate_presentation.py      # Builds 12-slide non-technical PowerPoint deck
├── models/
│   └── trained_model.pkl             # Saved Scikit-learn pipelines & metadata
├── outputs/
│   ├── model_comparison.csv          # MAE, RMSE, R² across all 3 models
│   ├── early_vs_late_comparison.csv  # Week 2 vs Week 6 vs Week 10 metrics
│   ├── eda_relationships.png         # Attendance, Assignment Marks, Study Hours vs Final Score
│   ├── model_comparison.png          # Model comparison bar charts
│   ├── actual_vs_predicted.png       # Actual vs Predicted scatter plot (Linear Regression)
│   ├── residual_analysis.png         # Residual diagnostics
│   ├── feature_analysis.png          # Standardized coefficients vs Decision Tree importance
│   └── early_vs_late_prediction.png  # Week 2 vs Week 6 vs Week 10 progression
├── report/
│   └── final_report.pdf              # Official deliverable: 8-page structured PDF report
└── presentation/
    └── final_presentation.pptx       # Official deliverable: 12-slide PowerPoint deck
```

---

## 3. Installation & Reproducibility

### Prerequisites
- Python 3.10+ (tested on Python 3.14.2)

### Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Run the Complete Pipeline (Exact Commands)
```bash
# 1. Generate the synthetic dataset (800 students, seed=42)
python src/generate_dataset.py

# 2. Validate preprocessing and leakage-free 80:20 split
python src/data_preprocessing.py

# 3. Train regression models and save models/trained_model.pkl
python src/train_model.py

# 4. Evaluate models, run Week 2/6/10 experiments, and generate all charts in outputs/
python src/evaluate_model.py

# 5. Run the individual student profile prediction & mentoring demo
python src/prediction.py

# 6. Regenerate the 8-page PDF report and 12-slide PowerPoint presentation
python src/generate_report.py
python src/generate_presentation.py
```

---

## 4. Key Experimental Results (Unseen Test Set, n = 160)

| Algorithm | MAE | RMSE | R² | Interpretability |
|---|---:|---:|---:|---|
| **Linear Regression (Selected)** | **6.386** | **8.144** | **0.6445** | High (explicit equation) |
| Decision Tree Regressor | 6.831 | 8.507 | 0.6121 | Moderate-High (depth=4) |
| Random Forest Regressor | 6.302 | 8.147 | 0.6442 | Low (100-tree ensemble) |

### Early-Term vs. Late-Term Prediction (Linear Regression)
| Stage | Features Used | MAE | RMSE | R² |
|---|---|---:|---:|---:|
| Week 2 (Early-Term) | 3 (Attendance, Quizzes, Study Hours) | 8.746 | 10.731 | 0.3827 |
| Week 6 (Mid-Term) | 4 (+ Assignments 1–2) | 7.385 | 9.546 | 0.5115 |
| Week 10 (Late-Term) | 4 (Full-term indicators) | 6.386 | 8.144 | 0.6445 |

---

## 5. Assumptions & Limitations
- **Simulated Data:** Generated with realistic noise (`std = 7.5`); does not represent real students or real-world demographic fairness.
- **Correlation vs. Causation:** Indicators such as attendance or study hours show statistical associations with exam scores, not causal proof.
- **Assumed Mentoring Threshold:** The `60.0 / 100` support-trigger threshold is an illustrative institutional assumption, not a universal standard. Predictions must never be used for punitive action and always require human mentor review.
