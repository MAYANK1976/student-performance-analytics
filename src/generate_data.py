"""Generate a realistic (synthetic) student performance dataset.

Why synthetic: institutional records are confidential, and the public Kaggle/UCI
datasets do not contain Department, Semester, Attendance and Backlog together.
The generator builds the data from explicit, documented assumptions so every
pattern the dashboard shows can be traced back to a cause.

Grain: one row per Student x Semester (600 students x 4 semesters).

The raw file is deliberately "dirty" (duplicates, missing values, messy
department names, '78%' strings, out-of-range entries) so the cleaning step
has real work to do -- exactly as with real institutional exports.

To use a REAL dataset instead, skip this script and drop your CSV at
data/raw/student_performance_raw.csv with the same column names.
"""
import numpy as np
import pandas as pd

from src.config import DEPARTMENTS, RANDOM_STATE, RAW_FILE

N_STUDENTS = 600
N_SEMESTERS = 4

# Department mix, difficulty offset and per-semester drift (assumptions)
DEPT_SHARE = {"CSE": 0.30, "IT": 0.20, "ECE": 0.20, "ME": 0.15, "CE": 0.15}
DEPT_EFFECT = {"CSE": 2.0, "IT": 1.0, "ECE": 0.0, "ME": -3.0, "CE": -1.0}
DEPT_DRIFT = {"CSE": 1.5, "IT": 1.0, "ECE": 0.0, "ME": -2.0, "CE": 0.5}

# Messy spellings seen in real exports, used to dirty the Department column
DEPT_VARIANTS = {
    "CSE": ["cse", " CSE ", "computer science", "Computer Science ", "Comp. Sci."],
    "IT": ["it", "I.T.", "information technology", "Information Tech"],
    "ECE": ["ece", "Electronics", "electronics & communication", "E.C.E"],
    "ME": ["me", "mechanical", "MECHANICAL", "Mech"],
    "CE": ["ce", "civil", "CIVIL ", "Civil Engg"],
}


def _clip(x, lo, hi):
    return np.clip(x, lo, hi)


def build_clean_frame(rng: np.random.Generator) -> pd.DataFrame:
    depts = rng.choice(list(DEPT_SHARE), size=N_STUDENTS, p=list(DEPT_SHARE.values()))
    genders = rng.choice(["Male", "Female"], size=N_STUDENTS, p=[0.58, 0.42])

    # Latent traits: academic ability and engagement (moderately correlated)
    ability = rng.normal(0, 1, N_STUDENTS)
    engagement = 0.35 * ability + np.sqrt(1 - 0.35**2) * rng.normal(0, 1, N_STUDENTS)

    # 5 mentors per department
    mentor_of = {}
    for i, d in enumerate(depts):
        mentor_of[i] = f"{d}-F{rng.integers(1, 6):02d}"

    rows = []
    for i in range(N_STUDENTS):
        d = depts[i]
        past_scores = []
        backlogs = 0
        school_gpa = _clip(7.0 + 1.0 * ability[i] + rng.normal(0, 0.6), 4.0, 10.0)

        for sem in range(1, N_SEMESTERS + 1):
            eng = engagement[i] + rng.normal(0, 0.35)  # engagement varies by semester

            att = _clip(78 + 9 * eng + rng.normal(0, 5), 35, 100)
            hrs = _clip(11 + 3.5 * eng + 1.5 * ability[i] + rng.normal(0, 2.5), 0, 35)
            int1 = _clip(58 + 12 * ability[i] + 0.15 * (att - 78) + rng.normal(0, 8), 0, 100)
            int2 = _clip(int1 + 3 * eng + rng.normal(0, 7), 0, 100)
            asg = _clip(65 + 8 * eng + 5 * ability[i] + rng.normal(0, 8), 0, 100)

            prev_gpa = school_gpa if sem == 1 else _clip(np.mean(past_scores) / 10 + 1.2, 0, 10)

            final = (
                4
                + 0.32 * (int1 + int2) / 2
                + 0.22 * att
                + 0.60 * hrs
                + 0.08 * asg
                + DEPT_EFFECT[d]
                + DEPT_DRIFT[d] * (sem - 1)
                - (6 if att < 60 else 0)          # low-attendance penalty (non-linear)
                - 1.5 * backlogs                  # carried backlogs drag performance
                + rng.normal(0, 7)
            )
            final = float(_clip(final, 0, 100))

            rows.append(
                {
                    "Student_ID": f"S{1001 + i}",
                    "Department": DEPARTMENTS[d],
                    "Semester": sem,
                    "Gender": genders[i],
                    "Mentor_ID": mentor_of[i],
                    "Attendance_Pct": round(float(att), 1),
                    "Internal_Marks_1": round(float(int1), 1),
                    "Internal_Marks_2": round(float(int2), 1),
                    "Assignment_Score": round(float(asg), 1),
                    "Study_Hours": round(float(hrs), 1),
                    "Previous_GPA": round(float(prev_gpa), 2),
                    "Backlog_Count": backlogs,
                    "Final_Score": round(final, 1),
                }
            )
            past_scores.append(final)
            if final < 40:
                backlogs += 1
    return pd.DataFrame(rows)


def dirty(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Inject the kind of problems found in real academic exports."""
    df = df.copy()
    n = len(df)
    code_of = {v: k for k, v in DEPARTMENTS.items()}

    # 1. Inconsistent department spellings (12% of rows)
    idx = rng.choice(n, int(0.12 * n), replace=False)
    df.loc[idx, "Department"] = [
        rng.choice(DEPT_VARIANTS[code_of[df.at[j, "Department"]]]) for j in idx
    ]

    # 2. Missing values
    for col, frac in {
        "Attendance_Pct": 0.03,
        "Internal_Marks_2": 0.02,
        "Assignment_Score": 0.02,
        "Study_Hours": 0.04,
        "Department": 0.005,
        "Gender": 0.01,
        "Final_Score": 0.01,   # no result recorded -> row must be dropped, never imputed
    }.items():
        df.loc[rng.choice(n, int(frac * n), replace=False), col] = np.nan

    # 3. Attendance typed as text with a % sign (5% of rows)
    df["Attendance_Pct"] = df["Attendance_Pct"].astype(object)
    idx = rng.choice(df.index[df["Attendance_Pct"].notna()], int(0.05 * n), replace=False)
    df.loc[idx, "Attendance_Pct"] = [f"{v}%" for v in df.loc[idx, "Attendance_Pct"]]

    # 4. Out-of-range data-entry errors
    idx = rng.choice(n, 8, replace=False)
    df.loc[idx, "Attendance_Pct"] = rng.choice([104.0, 110.0, 101.5], size=8)
    idx = rng.choice(n, 5, replace=False)
    df.loc[idx, "Study_Hours"] = -rng.integers(1, 5, size=5).astype(float)

    # 5. Exact duplicate rows (double-uploaded records, 2.5%)
    dup = df.sample(frac=0.025, random_state=RANDOM_STATE)
    df = pd.concat([df, dup], ignore_index=True)

    # Shuffle like a real export
    return df.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)


def main() -> pd.DataFrame:
    rng = np.random.default_rng(RANDOM_STATE)
    raw = dirty(build_clean_frame(rng), rng)
    raw.to_csv(RAW_FILE, index=False)
    print(f"[generate] wrote {len(raw):,} raw rows -> {RAW_FILE.relative_to(RAW_FILE.parents[2])}")
    return raw


if __name__ == "__main__":
    main()
