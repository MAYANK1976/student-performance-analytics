"""Clean the raw export into an analysis-ready table.

Every step is counted and written to outputs/tableau/cleaning_log.csv so the
report can quote exact numbers instead of "handled missing values".
"""
import re

import numpy as np
import pandas as pd

from src.config import (
    CLEAN_FILE, DEPARTMENTS, PASS_MARK, TABLEAU_DIR, RAW_FILE, VALID_RANGES,
)

NUMERIC_COLS = list(VALID_RANGES)
IMPUTE_COLS = [c for c in NUMERIC_COLS if c != "Final_Score"]  # never impute the target


def _dept_key(s: str) -> str:
    """Reduce a messy department string to a comparable key."""
    return re.sub(r"[^a-z]", "", str(s).lower())


# Every known spelling -> canonical department code
_DEPT_ALIASES = {
    "cse": "CSE", "computerscience": "CSE", "compsci": "CSE",
    "it": "IT", "informationtechnology": "IT", "informationtech": "IT",
    "ece": "ECE", "electronics": "ECE", "electronicscommunication": "ECE",
    "me": "ME", "mechanical": "ME", "mech": "ME",
    "ce": "CE", "civil": "CE", "civilengg": "CE",
}


def standardise_department(series: pd.Series) -> pd.Series:
    return series.map(lambda v: _DEPT_ALIASES.get(_dept_key(v)) if pd.notna(v) else np.nan)


def clean(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = raw.copy()
    log = []

    def note(step, detail, rows_affected):
        log.append({"Step": step, "Detail": detail, "Rows_Affected": int(rows_affected)})

    note("0. Load", "Raw rows read", len(df))

    # 1. Exact duplicates
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    note("1. Duplicates", "Exact duplicate rows removed", before - len(df))

    # 2. Numeric coercion ("78.4%" -> 78.4)
    pct_strings = df["Attendance_Pct"].astype(str).str.contains("%", na=False).sum()
    for col in NUMERIC_COLS:
        df[col] = pd.to_numeric(df[col].astype(str).str.replace("%", "", regex=False).str.strip(),
                                errors="coerce")
    note("2. Type fix", "Attendance values stored as text with '%' converted to numbers", pct_strings)

    # 3. Out-of-range values -> clipped to valid range
    clipped = 0
    for col, (lo, hi) in VALID_RANGES.items():
        bad = df[col].notna() & ((df[col] < lo) | (df[col] > hi))
        clipped += bad.sum()
        df[col] = df[col].clip(lo, hi)
    note("3. Range check", "Out-of-range entries clipped (e.g. attendance 110%, negative study hours)", clipped)

    # 4. Department names -> one canonical code + name
    messy = (~df["Department"].isin(DEPARTMENTS.values()) & df["Department"].notna()).sum()
    df["Dept_Code"] = standardise_department(df["Department"])
    note("4. Standardise", "Inconsistent department spellings mapped to canonical names", messy)

    # 5. Missing department -> recovered from the same student's other semesters
    missing_dept = df["Dept_Code"].isna()
    recovered = df.groupby("Student_ID")["Dept_Code"].transform(
        lambda s: s.dropna().mode().iat[0] if s.notna().any() else np.nan)
    df.loc[missing_dept, "Dept_Code"] = recovered[missing_dept]
    note("5. Recover", "Missing departments recovered from the student's other records",
         (missing_dept & df["Dept_Code"].notna()).sum())
    df["Dept_Code"] = df["Dept_Code"].fillna("UNK")
    df["Department"] = df["Dept_Code"].map({**DEPARTMENTS, "UNK": "Unknown"})

    # 6. Missing gender -> "Unknown" (never guessed)
    note("6. Categorical", "Missing gender set to 'Unknown'", df["Gender"].isna().sum())
    df["Gender"] = df["Gender"].fillna("Unknown")

    # 7. Missing target -> drop. Imputing Final_Score would invent results.
    before = len(df)
    df = df[df["Final_Score"].notna()].reset_index(drop=True)
    note("7. Target", "Rows with no Final_Score dropped (target is never imputed)", before - len(df))

    # 8. Missing numeric features -> department + semester median
    for col in IMPUTE_COLS:
        n_missing = df[col].isna().sum()
        if n_missing:
            grp_median = df.groupby(["Dept_Code", "Semester"])[col].transform("median")
            df[col] = df[col].fillna(grp_median).fillna(df[col].median())
            note("8. Impute", f"{col}: missing filled with department-semester median", n_missing)

    # 9. Derived columns
    df["Pass_Fail"] = np.where(df["Final_Score"] >= PASS_MARK, "Pass", "Fail")
    df["Internal_Avg"] = df[["Internal_Marks_1", "Internal_Marks_2"]].mean(axis=1).round(1)
    df["Attendance_Band"] = pd.cut(df["Attendance_Pct"], [-1, 60, 75, 85, 100],
                                   labels=["<60%", "60-75%", "75-85%", "85%+"]).astype(str)
    df["Grade"] = pd.cut(df["Final_Score"], [-1, 39.99, 49.99, 59.99, 69.99, 79.99, 100],
                         labels=["F", "D", "C", "B", "A", "O"]).astype(str)
    df["Semester_Label"] = "Sem " + df["Semester"].astype(int).astype(str)
    df["Backlog_Count"] = df["Backlog_Count"].round().astype(int)
    df["Semester"] = df["Semester"].astype(int)
    note("9. Derive", "Pass_Fail, Internal_Avg, Attendance_Band, Grade, Semester_Label added", len(df))

    # Sanity checks -- fail loudly rather than export bad data
    assert not df.duplicated().any()
    assert df[NUMERIC_COLS].notna().all().all(), "unfilled numeric values remain"
    assert not df.duplicated(["Student_ID", "Semester"]).any(), "student-semester key not unique"

    note("10. Output", "Clean rows exported", len(df))
    cols = ["Student_ID", "Dept_Code", "Department", "Semester", "Semester_Label", "Gender",
            "Mentor_ID", "Attendance_Pct", "Attendance_Band", "Internal_Marks_1",
            "Internal_Marks_2", "Internal_Avg", "Assignment_Score", "Study_Hours",
            "Previous_GPA", "Backlog_Count", "Final_Score", "Grade", "Pass_Fail"]
    df = df[cols].sort_values(["Student_ID", "Semester"]).reset_index(drop=True)
    return df, pd.DataFrame(log)


def main() -> pd.DataFrame:
    raw = pd.read_csv(RAW_FILE)
    df, log = clean(raw)
    df.to_csv(CLEAN_FILE, index=False)
    log.to_csv(TABLEAU_DIR / "cleaning_log.csv", index=False)
    print(f"[clean] {len(raw):,} raw -> {len(df):,} clean rows")
    for _, r in log.iterrows():
        print(f"         {r.Step:<16} {r.Rows_Affected:>5}  {r.Detail}")
    return df


if __name__ == "__main__":
    main()
