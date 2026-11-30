"""Correctness tests.  Run:  pytest -q

They run the full pipeline once (≈10 s) and then check the rules the report
claims: clean data, no leakage, honest probabilities, consistent outputs.
"""
import json

import joblib
import numpy as np
import pandas as pd
import pytest

import run_pipeline
from src.clean import clean, standardise_department
from src.config import (
    ROOT, CLEAN_FILE, MODEL_DIR, MODEL_FEATURES, PASS_MARK, TABLEAU_DIR, RAW_FILE, VALID_RANGES,
)


@pytest.fixture(scope="session")
def fact():
    run_pipeline.main()
    return pd.read_csv(TABLEAU_DIR / "fact_student_semester.csv")


# ---------------------------------------------------------------- cleaning
def test_department_aliases():
    s = pd.Series([" CSE ", "computer science", "Comp. Sci.", "MECHANICAL", "Civil Engg",
                   "E.C.E", "I.T.", None])
    assert standardise_department(s).tolist()[:-1] == ["CSE", "CSE", "CSE", "ME", "CE", "ECE", "IT"]
    assert pd.isna(standardise_department(s).iloc[-1])


def test_clean_handles_dirty_rows():
    raw = pd.DataFrame({
        "Student_ID": ["S1", "S1", "S1", "S2", "S3"],
        "Department": ["cse", "cse", None, "civil", "it"],
        "Semester": [1, 1, 2, 1, 1],
        "Gender": ["Male", "Male", "Male", None, "Female"],
        "Mentor_ID": ["CSE-F01"] * 3 + ["CE-F01", "IT-F01"],
        "Attendance_Pct": ["80%", "80%", 110, None, 70],
        "Internal_Marks_1": [50, 50, 60, 40, 55], "Internal_Marks_2": [55, 55, 62, 42, 58],
        "Assignment_Score": [60, 60, 65, 50, 66], "Study_Hours": [10, 10, -2, 8, 9],
        "Previous_GPA": [7, 7, 7.2, 6, 6.5], "Backlog_Count": [0, 0, 0, 0, 0],
        "Final_Score": [55, 55, 61, 45, None],
    })
    df, log = clean(raw)
    assert len(df) == 3                                     # 1 duplicate + 1 missing target removed
    assert df.loc[df.Student_ID.eq("S1") & df.Semester.eq(2), "Dept_Code"].iat[0] == "CSE"  # recovered
    assert df.Attendance_Pct.between(0, 100).all()          # 110 clipped, "80%" parsed
    assert (df.Study_Hours >= 0).all()
    assert df.loc[df.Student_ID == "S2", "Gender"].iat[0] == "Unknown"
    assert "S3" not in set(df.Student_ID)                   # target never imputed


def test_clean_output_quality(fact):
    df = pd.read_csv(CLEAN_FILE)
    assert not df.duplicated(["Student_ID", "Semester"]).any()
    assert df.isna().sum().sum() == 0
    for col, (lo, hi) in VALID_RANGES.items():
        assert df[col].between(lo, hi).all(), col
    assert set(df.Department) <= {"Computer Science", "Information Technology",
                                  "Electronics & Communication", "Mechanical", "Civil", "Unknown"}
    assert ((df.Final_Score >= PASS_MARK) == (df.Pass_Fail == "Pass")).all()
    assert len(df) < len(pd.read_csv(RAW_FILE))            # cleaning actually removed rows


# ---------------------------------------------------------------- leakage & honesty
def test_no_target_leakage():
    for leak in ["Final_Score", "Pass_Fail", "Grade", "Predicted_Score", "pass_prob",
                 "Segment", "perf_cluster"]:
        assert leak not in MODEL_FEATURES
    clf = joblib.load(MODEL_DIR / "pass_classifier.joblib")
    assert "Final_Score" not in clf["features"]


def test_probabilities_are_out_of_fold(fact):
    """In-sample probabilities would be nearly perfect; out-of-fold ones are not."""
    acc = (fact.Pass_Fail == fact.Predicted_Pass_Fail).mean()
    assert 0.70 < acc < 0.97
    assert fact.pass_prob.between(0, 1).all()


def test_metrics_table_matches_fact_table(fact):
    m = pd.read_csv(TABLEAU_DIR / "model_metrics.csv")
    sel = m[(m.Selected == "Yes") & m.Evaluation.str.startswith("5-fold")].iloc[0]
    acc = (fact.Pass_Fail == fact.Predicted_Pass_Fail).mean()
    assert abs(sel.Accuracy - acc) < 1e-3                  # Tableau calculated field == reported number
    assert sel.ROC_AUC > 0.80


def test_model_beats_majority_baseline(fact):
    """Always predicting 'Pass' gets ~82% accuracy but catches zero at-risk students."""
    pass_share = (fact.Pass_Fail == "Pass").mean()
    baseline_macro_f1 = (2 * pass_share / (1 + pass_share)) / 2   # F1(Pass), F1(Fail)=0
    m = pd.read_csv(TABLEAU_DIR / "model_metrics.csv")
    sel = m[(m.Selected == "Yes") & m.Evaluation.str.startswith("5-fold")].iloc[0]
    assert sel.Recall_Fail > 0.6                            # baseline recall would be 0
    assert sel.Macro_F1 > baseline_macro_f1 + 0.2


# ---------------------------------------------------------------- outputs
def test_tableau_outputs_exist(fact):
    for f in ["fact_student_semester", "dim_department", "dim_faculty", "dim_student",
              "model_metrics", "model_metrics_long", "confusion_matrix", "feature_importance",
              "cluster_profile", "dept_semester_trend", "regression_metrics", "cleaning_log",
              "fairness_by_group", "eda_correlations", "cluster_k_selection"]:
        assert (TABLEAU_DIR / f"{f}.csv").exists(), f
    assert set(fact.Segment) == {"At-Risk", "Borderline", "High Achiever"}
    assert set(fact.Risk_Band) <= {"High", "Medium", "Low"}
    card = json.loads((MODEL_DIR / "model_card.json").read_text())
    assert card["rows"] == len(fact)


def test_relationships_are_valid(fact):
    """Every key in the fact table exists in its dimension (Tableau many-to-one relationships)."""
    dept = pd.read_csv(TABLEAU_DIR / "dim_department.csv")
    fac = pd.read_csv(TABLEAU_DIR / "dim_faculty.csv")
    stu = pd.read_csv(TABLEAU_DIR / "dim_student.csv")
    assert dept.Dept_Code.is_unique and fac.Mentor_ID.is_unique and stu.Student_ID.is_unique
    assert set(fact.Dept_Code) <= set(dept.Dept_Code)
    assert set(fact.Mentor_ID) <= set(fac.Mentor_ID)
    assert set(fact.Student_ID) == set(stu.Student_ID)


def test_segments_ordered_by_score(fact):
    means = fact.groupby("Segment").Final_Score.mean()
    assert means["At-Risk"] < means["Borderline"] < means["High Achiever"]


def test_what_if_prediction_is_monotonic_in_attendance():
    clf = joblib.load(MODEL_DIR / "pass_classifier.joblib")
    base = {"Attendance_Pct": 60, "Internal_Marks_1": 45, "Internal_Marks_2": 45,
            "Assignment_Score": 55, "Study_Hours": 6, "Previous_GPA": 6, "Backlog_Count": 0,
            "Semester": 2, "Dept_Code": "CSE"}
    probs = [clf["model"].predict_proba(pd.DataFrame([{**base, "Attendance_Pct": a}])[clf["features"]])[0, 1]
             for a in (50, 70, 90)]
    assert np.all(np.diff(probs) > 0)


def test_streamlit_app_runs(fact):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=120).run()
    assert not at.exception
    at.button[0].click().run()          # submit What-If form
    assert not at.exception
