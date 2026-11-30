"""Regression: (a) predict Final_Score from pre-exam indicators,
(b) measure semester-over-semester score trends per department.

Evaluation uses student-grouped splits: all semesters of one student are kept
on the same side of the split, so the model is never tested on a student it
has already seen.
"""
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

from src.config import (
    FIG_DIR, MODEL_DIR, MODEL_FEATURES, POWERBI_DIR, RANDOM_STATE, TARGET_SCORE, make_preprocessor, student_folds,
)


def candidates():
    return {
        "Linear Regression": make_pipeline(make_preprocessor(), LinearRegression()),
        "Polynomial Regression (deg 2)": make_pipeline(
            make_preprocessor(), PolynomialFeatures(2, include_bias=False), Ridge(alpha=1.0)),
    }


def _metrics(y, p):
    return {"R2": r2_score(y, p), "MAE": mean_absolute_error(y, p),
            "RMSE": float(np.sqrt(mean_squared_error(y, p)))}


def run(df: pd.DataFrame) -> pd.DataFrame:
    X, y, groups = df[MODEL_FEATURES], df[TARGET_SCORE], df["Student_ID"]
    tr, te = next(GroupShuffleSplit(1, test_size=0.2, random_state=RANDOM_STATE)
                  .split(X, y, groups))
    cv = student_folds(groups)

    rows, oof_preds = [], {}
    for name, model in candidates().items():
        model.fit(X.iloc[tr], y.iloc[tr])
        rows.append({"Model": name, "Evaluation": "Holdout test (20% of students)",
                     **_metrics(y.iloc[te], model.predict(X.iloc[te]))})
        oof = cross_val_predict(candidates()[name], X, y, cv=cv, groups=groups)
        oof_preds[name] = oof
        rows.append({"Model": name, "Evaluation": "5-fold grouped CV (all rows)",
                     **_metrics(y, oof)})
    metrics = pd.DataFrame(rows).round(4)
    metrics.to_csv(POWERBI_DIR / "regression_metrics.csv", index=False)

    cvm = metrics[metrics.Evaluation.str.startswith("5-fold")].set_index("Model")
    best = cvm["RMSE"].idxmin()
    final_model = candidates()[best].fit(X, y)
    joblib.dump({"model": final_model, "name": best, "features": MODEL_FEATURES},
                MODEL_DIR / "score_regressor.joblib")

    out = df.copy()
    out["Predicted_Score"] = np.clip(oof_preds[best], 0, 100).round(1)
    out["Score_Residual"] = (out[TARGET_SCORE] - out["Predicted_Score"]).round(1)

    # Semester trend per department: slope of a straight line through the
    # semester averages = average change in score per semester.
    trend_rows = []
    for dept, g in out.groupby("Department"):
        means = g.groupby("Semester")[TARGET_SCORE].mean()
        slope, intercept = np.polyfit(means.index, means.values, 1)
        for sem, val in means.items():
            pr = (g.loc[g.Semester == sem, "Pass_Fail"] == "Pass").mean() * 100
            trend_rows.append({"Department": dept, "Semester": sem,
                               "Avg_Final_Score": round(val, 2), "Pass_Rate": round(pr, 2),
                               "Trend_Line": round(intercept + slope * sem, 2),
                               "Slope_per_Semester": round(slope, 2),
                               "Trend": "Improving" if slope > 0.5
                               else "Declining" if slope < -0.5 else "Stable"})
    trend = pd.DataFrame(trend_rows)
    trend.to_csv(POWERBI_DIR / "dept_semester_trend.csv", index=False)

    # Figure: predicted vs actual
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(out[TARGET_SCORE], out["Predicted_Score"], s=8, alpha=0.4, color="#2E5E8C")
    ax.plot([0, 100], [0, 100], "k--", lw=1)
    r = cvm.loc[best]
    ax.set(title=f"{best}: Predicted vs Actual\nCV R² = {r.R2:.3f}, MAE = {r.MAE:.2f}",
           xlabel="Actual final score", ylabel="Predicted final score (out-of-fold)",
           xlim=(0, 100), ylim=(0, 100))
    fig.savefig(FIG_DIR / "08_regression_pred_vs_actual.png", bbox_inches="tight", dpi=130)
    plt.close(fig)

    slopes = trend.drop_duplicates("Department").set_index("Department")["Slope_per_Semester"]
    print(f"[regress] best={best}  CV R2={r.R2:.3f} MAE={r.MAE:.2f} RMSE={r.RMSE:.2f}")
    print("          slope/semester:", slopes.to_dict())
    return out


if __name__ == "__main__":
    from src.config import CLEAN_FILE
    run(pd.read_csv(CLEAN_FILE))
