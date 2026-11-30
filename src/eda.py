"""Exploratory data analysis: figures for the report + summary tables."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import CLEAN_FILE, FIG_DIR, PASS_MARK, POWERBI_DIR

PALETTE = {"Pass": "#2E7D6B", "Fail": "#C8553D"}
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({"figure.dpi": 130, "savefig.bbox": "tight", "axes.titleweight": "bold"})

CORR_COLS = ["Attendance_Pct", "Internal_Marks_1", "Internal_Marks_2", "Assignment_Score",
             "Study_Hours", "Previous_GPA", "Backlog_Count", "Final_Score"]


def _save(fig, name):
    fig.savefig(FIG_DIR / name)
    plt.close(fig)


def run(df: pd.DataFrame) -> pd.DataFrame:
    # 1. Score distribution
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.histplot(df, x="Final_Score", hue="Pass_Fail", bins=40, palette=PALETTE, ax=ax)
    ax.axvline(PASS_MARK, color="black", ls="--", lw=1)
    ax.text(PASS_MARK + 1, ax.get_ylim()[1] * 0.92, f"Pass mark = {PASS_MARK}", fontsize=9)
    ax.set(title="Distribution of Final Scores", xlabel="Final score", ylabel="Students")
    _save(fig, "01_score_distribution.png")

    # 2. Correlation heatmap
    corr = df[CORR_COLS].corr().round(2)
    fig, ax = plt.subplots(figsize=(8, 6.5))
    sns.heatmap(corr, annot=True, cmap="RdBu_r", center=0, vmin=-1, vmax=1, fmt=".2f",
                square=True, cbar_kws={"shrink": 0.8}, ax=ax)
    ax.set_title("Correlation Between Academic Indicators")
    _save(fig, "02_correlation_heatmap.png")

    # 3. Attendance vs final score
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.scatterplot(df, x="Attendance_Pct", y="Final_Score", hue="Pass_Fail",
                    palette=PALETTE, alpha=0.45, s=18, ax=ax)
    sns.regplot(df, x="Attendance_Pct", y="Final_Score", scatter=False, color="black",
                line_kws={"lw": 1.5}, ax=ax)
    r = df["Attendance_Pct"].corr(df["Final_Score"])
    ax.axhline(PASS_MARK, color="grey", ls=":", lw=1)
    ax.set(title=f"Attendance vs Final Score (r = {r:.2f})", xlabel="Attendance (%)",
           ylabel="Final score")
    _save(fig, "03_attendance_vs_score.png")

    # 4. Department x semester trend
    trend = df.groupby(["Department", "Semester"])["Final_Score"].mean().reset_index()
    fig, ax = plt.subplots(figsize=(8.5, 5))
    sns.lineplot(trend, x="Semester", y="Final_Score", hue="Department", marker="o", ax=ax)
    ax.set(title="Average Final Score by Semester and Department", xticks=[1, 2, 3, 4],
           ylabel="Average final score")
    ax.legend(fontsize=8, title=None, bbox_to_anchor=(1.02, 1), loc="upper left", frameon=False)
    _save(fig, "04_department_semester_trend.png")

    # 5. Pass rate by attendance band
    order = ["<60%", "60-75%", "75-85%", "85%+"]
    band = (df.assign(Pass=df["Pass_Fail"].eq("Pass"))
              .groupby("Attendance_Band")["Pass"].mean().reindex(order) * 100)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    bars = ax.bar(band.index, band.values, color=["#C8553D", "#E0A458", "#7FB7A4", "#2E7D6B"])
    ax.bar_label(bars, fmt="%.1f%%", padding=3)
    ax.set(title="Pass Rate by Attendance Band", ylabel="Pass rate (%)", ylim=(0, 105),
           xlabel="Attendance band")
    _save(fig, "05_pass_rate_by_attendance.png")

    # 6. Study hours vs score
    df = df.copy()
    df["Study_Band"] = pd.cut(df["Study_Hours"], [-1, 5, 10, 15, 100],
                              labels=["0-5 h", "5-10 h", "10-15 h", "15+ h"])
    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.boxplot(df, x="Study_Band", y="Final_Score", color="#7FB7A4", ax=ax)
    ax.axhline(PASS_MARK, color="grey", ls=":", lw=1)
    ax.set(title="Final Score by Weekly Study Hours", xlabel="Study hours per week",
           ylabel="Final score")
    _save(fig, "06_study_hours_vs_score.png")

    # Summary table: correlation of each indicator with the final score
    summary = (corr["Final_Score"].drop("Final_Score").sort_values(ascending=False)
               .rename("Correlation_with_Final_Score").reset_index()
               .rename(columns={"index": "Indicator"}))
    summary.to_csv(POWERBI_DIR / "eda_correlations.csv", index=False)
    print("[eda] 6 figures -> reports/figures/ ; strongest driver:",
          f"{summary.iloc[0].Indicator} (r={summary.iloc[0].Correlation_with_Final_Score:.2f})")
    return summary


if __name__ == "__main__":
    run(pd.read_csv(CLEAN_FILE))
