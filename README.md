# 🎓 Student Performance Analysis & Prediction
### Python (pandas · scikit-learn) + Tableau · with an interactive Streamlit dashboard

An end-to-end academic analytics system. It cleans raw student records, segments students
by behaviour (clustering), tracks score trends (regression) and predicts pass/fail outcomes
early enough to intervene (classification). Results go to Tableau-ready tables and an
interactive web dashboard.

- **Repository:** https://github.com/MAYANK1976/student-performance-analytics
- **Dashboard:** `streamlit run app/streamlit_app.py` (see *Quick start*)
- **Tableau workbook:** `tableau/Student_Performance_Dashboard.twbx`

**Team:** Mayank Bansal (590018606) · Sangam Sharma (590013997) · Yash Kankani (590012103)
B.Tech CSE · UPES Dehradun

---

## Key results

| | Result |
|---|---|
| Data | 2,460 raw rows → **2,376 clean records**, 600 students, 5 departments, 4 semesters |
| Pass/fail model | **Logistic Regression**: accuracy **83.5 %**, recall for at-risk students **84.7 %**, ROC-AUC **0.923** (5-fold CV, grouped by student) |
| Score model | **Linear Regression**: R² **0.70**, mean absolute error **5.8 marks** |
| Segmentation | KMeans k = 3: **At-Risk 15 %** (38 % pass) · **Borderline 46 %** (81 %) · **High Achiever 39 %** (99 %) |
| Attendance effect | Pass rate is **21 %** below 60 % attendance vs **97 %** above 85 % |
| Trends | Computer Science **+1.35** marks/semester · Mechanical **−2.03** marks/semester |

The model catches about **5 of every 6** students who later fail. That's the number that
matters for early intervention. It trades some precision (53 %) for this. For a mentoring
programme, a false alarm costs a conversation, while a missed student costs a failed semester.

---

## Features

- **Reproducible pipeline:** one command rebuilds every table, figure and model
- **Real data cleaning:** duplicates, `"78%"` text, out-of-range values, 20+ department spellings, missing values; every step counted in `cleaning_log.csv`
- **Three ML tasks:** KMeans segmentation, linear/polynomial regression, Logistic Regression vs Random Forest classification
- **Honest evaluation:** student-grouped CV (no student is in both train and test), out-of-fold probabilities, no target leakage, fairness check by gender and department
- **Tableau data model:** fact table + 3 dimensions + metric tables, calculated fields, 5 dashboards and a story, with a step-by-step build guide
- **Interactive dashboard:** 7-tab Streamlit app with filters, drill-down to a student, a downloadable at-risk watch list and a **What-If predictor** that tests interventions
- **12 automated tests** covering cleaning rules, leakage, metric consistency, Tableau relationship keys and the app

---

## Quick start

```bash
git clone https://github.com/MAYANK1976/student-performance-analytics.git
cd student-performance-analytics

python -m venv .venv
.venv\Scripts\activate            # Windows
# source .venv/bin/activate       # macOS / Linux

pip install -r requirements.txt
python run_pipeline.py            # ~10 s: data → clean → EDA → models → Tableau tables
streamlit run app/streamlit_app.py
pytest                            # 12 tests
```

Python 3.10+ required.

### Use your own data
Put a CSV with the same columns at `data/raw/student_performance_raw.csv` and run:
```bash
python run_pipeline.py --use-existing-raw
```

---

## Project structure

```
student-performance-analytics/
├── run_pipeline.py              # runs every step in order
├── src/
│   ├── config.py                # paths, feature lists, pass mark, risk thresholds
│   ├── generate_data.py         # synthetic raw dataset (seeded, deliberately messy)
│   ├── clean.py                 # cleaning + cleaning log
│   ├── eda.py                   # 6 EDA figures + correlation table
│   ├── clustering.py            # KMeans segmentation
│   ├── regression.py            # score prediction + semester trend slopes
│   ├── classification.py        # pass/fail models, metrics, importance, fairness
│   └── export.py                # Tableau data model + model card
├── app/streamlit_app.py         # interactive dashboard
├── tableau/
│   ├── TABLEAU_GUIDE.md         # step-by-step dashboard build instructions
│   └── Student_Performance_Dashboard.twbx   # the Tableau workbook
├── data/raw/ · data/processed/  # raw and cleaned CSV
├── outputs/tableau/             # 15 CSV tables for Tableau
├── reports/figures/             # 10 PNG figures used in the report
├── report/                      # project report (.docx + .pdf)
├── models/                      # trained models (.joblib) + model_card.json
└── tests/test_pipeline.py
```

---

## Methodology

### 1. Dataset
Grain: one row per **student × semester**.

| Column | Meaning |
|---|---|
| `Student_ID`, `Department`, `Semester`, `Gender`, `Mentor_ID` | identifiers |
| `Attendance_Pct` | attendance % |
| `Internal_Marks_1`, `Internal_Marks_2` | mid-semester assessments (0–100) |
| `Assignment_Score` | assignment average (0–100) |
| `Study_Hours` | self-reported weekly study hours |
| `Previous_GPA` | CGPA before this semester (10-point) |
| `Backlog_Count` | subjects failed in earlier semesters |
| `Final_Score` | end-semester score (0–100); **Pass if ≥ 40** |

**About the data:** institutional records are confidential, and the public Kaggle/UCI
student datasets have no Department, Semester or Backlog fields. So the dataset is
**synthetic**, generated by `src/generate_data.py` from documented assumptions (for example,
attendance and internals drive scores, backlogs drag performance, departments differ in
difficulty) with random noise and a fixed seed (42). The cleaning code is written for real
exports and works unchanged on a real CSV with these columns.

### 2. Cleaning (`cleaning_log.csv`)
| Step | Rows |
|---|---|
| Exact duplicates removed | 60 |
| `"78.4%"` text converted to numbers | 120 |
| Out-of-range values clipped (attendance > 100, negative hours) | 13 |
| Department spellings standardised (`" cse"`, `"Comp. Sci."` …) | 287 |
| Missing department recovered from the same student's other semesters | 12 |
| Missing gender → `Unknown` | 24 |
| Rows without `Final_Score` **dropped (target never imputed)** | 24 |
| Missing numeric features → department-semester median | 72 / 46 / 48 / 96 |

### 3. Models
| Task | Inputs | Method | Evaluation |
|---|---|---|---|
| Segmentation | attendance, internals, assignment, study hours, previous GPA, backlogs | StandardScaler + KMeans (k = 3; k = 2…6 compared by silhouette) | clusters named by average final score after fitting |
| Score regression | same + semester + department | Linear vs polynomial (degree 2, ridge) | 5-fold student-grouped CV + 20 % student holdout |
| Pass/fail | same as regression | Logistic Regression vs Random Forest, class-balanced | selected on CV ROC-AUC |

**Leakage controls:** `Final_Score` (the source of `Pass_Fail`) and anything derived from it
are never inputs. `pass_prob` in the dashboard is **out-of-fold**: each record is scored by
a model that never saw that student.

### 4. Results

| Model | Evaluation | Accuracy | Precision (Fail) | Recall (Fail) | F1 (Fail) | ROC-AUC |
|---|---|---|---|---|---|---|
| **Logistic Regression** ✔ | 5-fold grouped CV | 0.835 | 0.533 | **0.847** | 0.654 | **0.923** |
| Random Forest | 5-fold grouped CV | 0.846 | 0.558 | 0.799 | 0.657 | 0.908 |
| Logistic Regression | 20 % student holdout | 0.819 | 0.528 | 0.798 | 0.636 | 0.895 |
| Random Forest | 20 % student holdout | 0.830 | 0.549 | 0.777 | 0.643 | 0.885 |

Logistic Regression was selected on cross-validated **ROC-AUC**, because the dashboard ranks students by risk and AUC measures
ranking quality independently of the 0.5 threshold. It also catches more failing students (84.7 % vs 79.9 %) and has
interpretable coefficients. Random Forest is slightly more accurate overall but misses more at-risk students.
CV folds use a seeded student-to-fold mapping, so the selected model's numbers are identical on every scikit-learn version.
Random Forest scores can differ in the second or third decimal between scikit-learn releases.

| Score model | R² | MAE | RMSE |
|---|---|---|---|
| **Linear Regression** ✔ (CV) | **0.702** | **5.81** | **7.26** |
| Polynomial deg 2 (CV) | 0.700 | 5.80 | 7.27 |

The polynomial model adds 91 interaction terms (13 → 104 inputs) for no gain, so the simpler linear model is kept.

---

## Tableau dashboards

1. Run the pipeline.
2. Follow **[`tableau/TABLEAU_GUIDE.md`](tableau/TABLEAU_GUIDE.md)**. It covers the data model (relationships), calculated fields, about 20 worksheets, 5 dashboards with filters and a drill-down action, and a story.
3. Check that **Model Accuracy** shows **83.5 %** with no filters. It must match the pipeline.
4. Tableau's own linear trend lines confirm the Python trend slopes (Computer Science ≈ +1.35, Mechanical ≈ −2.03 marks per semester).

## Run the dashboard

```bash
streamlit run app/streamlit_app.py
```
It opens at http://localhost:8501. The trained models and Tableau tables are committed, so the
app starts instantly; if your scikit-learn version differs, it retrains the models on first launch (~10 s).

## Tests
```bash
pytest -q
```
The tests check that cleaning removes duplicates, fixes types and never imputes the target;
that no leaked feature is used; that probabilities are out-of-fold; that the reported
accuracy equals the Tableau calculated-field accuracy; that every Tableau relationship key is valid;
that segments are ordered; that the What-If model responds sensibly; and that the app runs
without errors.

## Limitations and future work
- Synthetic data: findings illustrate the method, not real UPES outcomes. Replace with anonymised records to draw institutional conclusions.
- The 0.5 decision threshold favours recall; a programme with limited mentor time could raise precision by lowering the threshold.
- Next steps: LMS activity features, SHAP explanations per student, semester-ahead forecasting, scheduled retraining.

## Tech stack
Python 3 · pandas · NumPy · scikit-learn · matplotlib · seaborn · Streamlit · Plotly · Tableau · pytest
