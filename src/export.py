"""Write the Tableau data model + a model card.

outputs/tableau/
  fact_student_semester.csv   one row per student x semester (main table)
  dim_department.csv          department master
  dim_faculty.csv             mentor master
  dim_student.csv             one row per student: latest semester status (for drillthrough)
  + metric / profile tables written by the other steps
"""
import json
import platform
from datetime import date

import pandas as pd
import sklearn

from src.config import DEPARTMENTS, MODEL_DIR, MODEL_FEATURES, PASS_MARK, TABLEAU_DIR


def run(df: pd.DataFrame) -> None:
    fact_cols = [
        "Student_ID", "Dept_Code", "Department", "Semester", "Semester_Label", "Gender",
        "Mentor_ID", "Attendance_Pct", "Attendance_Band", "Internal_Marks_1", "Internal_Marks_2",
        "Internal_Avg", "Assignment_Score", "Study_Hours", "Previous_GPA", "Backlog_Count",
        "Final_Score", "Grade", "Pass_Fail", "perf_cluster", "Segment", "Predicted_Score",
        "Score_Residual", "pass_prob", "Predicted_Pass_Fail", "Prediction_Correct", "Risk_Band",
    ]
    fact = df[fact_cols].copy()
    # Sort-order helpers: in Tableau use Sort -> Field -> *_Order so bands do not sort alphabetically
    fact["Risk_Order"] = fact["Risk_Band"].map({"High": 1, "Medium": 2, "Low": 3})
    fact["Attendance_Band_Order"] = fact["Attendance_Band"].map(
        {"<60%": 1, "60-75%": 2, "75-85%": 3, "85%+": 4})
    fact["Grade_Order"] = fact["Grade"].map({"O": 1, "A": 2, "B": 3, "C": 4, "D": 5, "F": 6})
    fact.to_csv(TABLEAU_DIR / "fact_student_semester.csv", index=False)

    pd.DataFrame([{"Dept_Code": k, "Department": v} for k, v in DEPARTMENTS.items()]
                 ).to_csv(TABLEAU_DIR / "dim_department.csv", index=False)

    fac = (fact.groupby("Mentor_ID")
               .agg(Dept_Code=("Dept_Code", lambda s: s.mode().iat[0]),
                    Mentees=("Student_ID", "nunique"))
               .reset_index())
    fac.to_csv(TABLEAU_DIR / "dim_faculty.csv", index=False)

    latest = fact.sort_values("Semester").groupby("Student_ID").tail(1)
    hist = fact.groupby("Student_ID").agg(Semesters_Recorded=("Semester", "count"),
                                          Avg_Final_Score=("Final_Score", "mean"),
                                          Fails_Total=("Pass_Fail", lambda s: (s == "Fail").sum()))
    dim_student = (latest[["Student_ID", "Dept_Code", "Department", "Gender", "Mentor_ID",
                           "Semester", "Segment", "pass_prob", "Risk_Band"]]
                   .rename(columns={"Semester": "Latest_Semester", "Segment": "Latest_Segment",
                                    "pass_prob": "Latest_Pass_Prob",
                                    "Risk_Band": "Latest_Risk_Band"})
                   .merge(hist.round(2), on="Student_ID"))
    dim_student.to_csv(TABLEAU_DIR / "dim_student.csv", index=False)

    metrics = pd.read_csv(TABLEAU_DIR / "model_metrics.csv")
    reg = pd.read_csv(TABLEAU_DIR / "regression_metrics.csv")
    card = {
        "generated_on": str(date.today()),
        "python": platform.python_version(),
        "scikit_learn": sklearn.__version__,
        "rows": int(len(fact)),
        "students": int(fact.Student_ID.nunique()),
        "pass_mark": PASS_MARK,
        "features": MODEL_FEATURES,
        "classification": metrics.to_dict(orient="records"),
        "regression": reg.to_dict(orient="records"),
    }
    (MODEL_DIR / "model_card.json").write_text(json.dumps(card, indent=2))
    print(f"[export] Tableau tables -> outputs/tableau/ ({len(fact):,} fact rows, "
          f"{dim_student.shape[0]} students)")
