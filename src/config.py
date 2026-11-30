"""Central configuration: paths, column groups, thresholds.

Every script imports from here so a change (e.g. pass mark) happens in one place.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# ---------- paths ----------
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
POWERBI_DIR = ROOT / "outputs" / "powerbi"
FIG_DIR = ROOT / "reports" / "figures"
MODEL_DIR = ROOT / "models"

RAW_FILE = RAW_DIR / "student_performance_raw.csv"
CLEAN_FILE = PROCESSED_DIR / "student_performance_clean.csv"

for _d in (RAW_DIR, PROCESSED_DIR, POWERBI_DIR, FIG_DIR, MODEL_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---------- reproducibility ----------
RANDOM_STATE = 42

# ---------- business rules ----------
PASS_MARK = 40            # Final_Score >= 40  -> Pass
HIGH_RISK_BELOW = 0.50    # pass probability below this -> High risk
MEDIUM_RISK_BELOW = 0.75  # 0.50 - 0.75 -> Medium risk, above -> Low risk

# ---------- department master (code -> name) ----------
DEPARTMENTS = {
    "CSE": "Computer Science",
    "IT": "Information Technology",
    "ECE": "Electronics & Communication",
    "ME": "Mechanical",
    "CE": "Civil",
}

# ---------- column groups ----------
ID_COLS = ["Student_ID", "Department", "Semester", "Gender", "Mentor_ID"]

# Measured BEFORE the final exam -> safe to use as model inputs
PRE_EXAM_FEATURES = [
    "Attendance_Pct",
    "Internal_Marks_1",
    "Internal_Marks_2",
    "Assignment_Score",
    "Study_Hours",
    "Previous_GPA",
    "Backlog_Count",
]

TARGET_SCORE = "Final_Score"   # regression target
TARGET_CLASS = "Pass_Fail"     # classification target (derived from Final_Score)

# Features used for KMeans segmentation (behaviour + history, never the outcome)
CLUSTER_FEATURES = PRE_EXAM_FEATURES

# Features for classification / regression. Final_Score and anything derived
# from it (Pass_Fail, Grade, Segment names) are deliberately excluded to avoid
# target leakage. Department and Semester are added because departments differ
# in difficulty and drift across semesters (adding them raised CV ROC-AUC ~0.02).
MODEL_NUMERIC = PRE_EXAM_FEATURES + ["Semester"]
MODEL_CATEGORICAL = ["Dept_Code"]
MODEL_FEATURES = MODEL_NUMERIC + MODEL_CATEGORICAL


def make_preprocessor():
    """Scale numeric inputs, one-hot encode department. Shared by all models."""
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    return ColumnTransformer([
        ("num", StandardScaler(), MODEL_NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), MODEL_CATEGORICAL),
    ])

# Valid ranges used to clip out-of-range data-entry errors
VALID_RANGES = {
    "Attendance_Pct": (0, 100),
    "Internal_Marks_1": (0, 100),
    "Internal_Marks_2": (0, 100),
    "Assignment_Score": (0, 100),
    "Study_Hours": (0, 40),       # self-reported hours per week
    "Previous_GPA": (0, 10),
    "Backlog_Count": (0, 20),
    "Final_Score": (0, 100),
}


def student_folds(groups, n_splits: int = 5):
    """Version-stable student-grouped CV folds.

    Every semester of a student lands in the same fold, and the student -> fold
    mapping comes from a seeded permutation, so the folds (and the reported
    numbers) are identical on every scikit-learn version. sklearn's GroupKFold
    changed its fold assignment between releases.
    """
    import numpy as np
    from sklearn.model_selection import PredefinedSplit

    students = np.array(sorted(set(groups)))
    perm = np.random.RandomState(RANDOM_STATE).permutation(len(students))
    fold_of = {s: int(i % n_splits) for s, i in zip(students, perm)}
    return PredefinedSplit([fold_of[g] for g in groups])
