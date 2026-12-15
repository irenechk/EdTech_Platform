# Student Performance Predictor

## 1. Project Overview

The Student Performance Predictor is a machine learning model that predicts a student's final examination score (0–100) using academic performance indicators.

The system uses attendance, assignment marks, quiz attempts, and study hours to estimate student performance and help mentors identify students who may need additional academic support.

**Dataset Disclosure:** Project uses a completely synthetic dataset of 800 student records generated using `random_seed = 42`. No real student data was collected or used.

## 2. Problem Statement

To develop a supervised machine learning regression model that estimates students' final examination scores using academic indicators collected during the term.

## 3. Machine Learning Approach

- **Learning Type:** Supervised Learning
- **Problem Type:** Regression
- **Target Variable:** `final_exam_score`
- **Dataset Size:** 800 records
- **Training-Test Split:** 80:20 (640 training, 160 testing)
- **Random Seed:** 42

### Input Features

| Feature | Description |
|---|---|
| Attendance | Attendance percentage |
| Assignment Marks | Marks obtained in assignments |
| Quiz Attempts | Number of quiz attempts |
| Study Hours | Time spent studying |

**Excluded Features:**
- `student_id` (identifier)
- `final_exam_score` (target variable)
- Future checkpoint information
- Sensitive personal attributes such as religion, caste, race/ethnicity, gender, family income, and disability status.

## 4. Algorithms Implemented

Three regression algorithms are trained and compared.

| Algorithm | Configuration |
|---|---|
| Linear Regression | Primary baseline model |
| Decision Tree Regressor | `max_depth=4`, `min_samples_leaf=15` |
| Random Forest Regressor | `n_estimators=100`, `max_depth=6`, `min_samples_leaf=10` |

**Selected Model:** Linear Regression, based on its competitive performance and high interpretability.

## 5. Project Folder Structure

```text
Majorp/
│
├── app.py
├── ml cs.pdf
├── README.md
├── requirements.txt
│
├── data/
│   └── student_performance.csv
│
├── notebooks/
│   └── model_training.ipynb
│
├── src/
│   ├── generate_dataset.py
│   ├── data_preprocessing.py
│   ├── train_model.py
│   ├── evaluate_model.py
│   ├── mentoring_recommendations.py
│   ├── prediction.py
│   ├── generate_report.py
│   └── generate_presentation.py
│
├── models/
│   └── trained_model.pkl
│
├── outputs/
│   ├── model_comparison.csv
│   ├── early_vs_late_comparison.csv
│   ├── eda_relationships.png
│   ├── model_comparison.png
│   ├── actual_vs_predicted.png
│   ├── residual_analysis.png
│   ├── feature_analysis.png
│   └── early_vs_late_prediction.png
│
├── report/
│   └── final_report.pdf
│
└── presentation/
    └── final_presentation.pptx
```

## 6. Technologies Used

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Jupyter Notebook
- Pickle
- ReportLab
- python-pptx

## 7. Installation and Setup

**Prerequisites:** Python 3.10 or above.

Navigate to the project directory:

```bash
cd Majorp
```

Create a virtual environment:

```bash
python3 -m venv .venv
```

Activate the environment (macOS/Linux):

```bash
source .venv/bin/activate
```

Install the required libraries:

```bash
pip install -r requirements.txt
```

## 8. Execution

Run the following commands from the root project directory in the given order.

**1. Generate Dataset**

```bash
python src/generate_dataset.py
```

**2. Preprocess Dataset**

```bash
python src/data_preprocessing.py
```

**3. Train Regression Models**

```bash
python src/train_model.py
```

**4. Evaluate Models and Generate Visualizations**

```bash
python src/evaluate_model.py
```

**5. Run Individual Student Prediction and Mentoring Demonstration**

```bash
python src/prediction.py
```

**6. Generate PDF Report**

```bash
python src/generate_report.py
```

**7. Generate PowerPoint Presentation**

```bash
python src/generate_presentation.py
```

### Run the Interactive Streamlit Web Application

Launch the interactive dashboard after installing dependencies (`pip install -r requirements.txt`) and ensuring `models/trained_model.pkl` exists:

```bash
streamlit run app.py
```

**Using the Dashboard:**
1. Review the overview KPI cards (Selected Model: Linear Regression, Test MAE: `6.386`, RMSE: `8.144`, R²: `0.6445` on simulated data).
2. Enter a student's **Attendance (%)**, **Assignment Marks (/100)**, **Quiz Attempts**, and **Daily Study Hours**, or click **Load Example Student Profile** (`65%`, `58`, `6`, `1.5 hrs/day`).
3. Click **Predict Performance** to compute the score using the saved model (`models/trained_model.pkl`), view linear feature contributions, and inspect supportive mentoring recommendations (using the illustrative `60/100` threshold).

### Run the Jupyter Notebook (Optional)

```bash
jupyter notebook notebooks/model_training.ipynb
```

## 9. Experimental Results

The models were evaluated on an unseen test dataset containing 160 records.

| Algorithm | MAE | RMSE | R² |
|---|---:|---:|---:|
| **Linear Regression** | **6.386** | **8.144** | **0.6445** |
| Decision Tree Regressor | 6.831 | 8.507 | 0.6121 |
| Random Forest Regressor | 6.302 | 8.147 | 0.6442 |

### Evaluation Metrics

- **MAE:** Mean Absolute Error; measures the average prediction error.
- **RMSE:** Root Mean Squared Error; gives greater weight to larger prediction errors.
- **R²:** Measures how much variation in the target variable is explained by the model.

### Selected Model

Linear Regression is selected because it provides competitive prediction performance while being easier to interpret and explain.

## 10. Early-Term vs. Late-Term Prediction

The project compares prediction performance at three academic stages.

| Stage | Features Used | MAE | RMSE | R² |
|---|---|---:|---:|---:|
| Week 2 | Attendance, Quizzes, Study Hours | 8.746 | 10.731 | 0.3827 |
| Week 6 | Week 2 features + Assignments 1–2 | 7.385 | 9.546 | 0.5115 |
| Week 10 | Full-term indicators | 6.386 | 8.144 | 0.6445 |

**Observation:** Prediction performance improves as more academic information becomes available during the term.

## 11. Visualizations and Outputs

The project generates the following visualizations:

| File | Description |
|---|---|
| `eda_relationships.png` | Relationships between academic indicators and final scores |
| `model_comparison.png` | Performance comparison of the three models |
| `actual_vs_predicted.png` | Actual scores versus predicted scores |
| `residual_analysis.png` | Analysis of prediction errors |
| `feature_analysis.png` | Comparison of feature coefficients and importance |
| `early_vs_late_prediction.png` | Prediction performance across academic stages |

The project also generates CSV files containing model evaluation and early-versus-late prediction results.

## 12. Conclusion

The Student Performance Predictor demonstrates the application of supervised machine learning regression to estimate student examination performance.

Three regression algorithms were implemented and compared. Linear Regression was selected as the primary model because of its interpretability and competitive performance.

The project also demonstrates how prediction accuracy changes across different academic stages as more learning information becomes available.

Overall, the system provides an academic demonstration of how machine learning can support student mentoring and performance analysis.