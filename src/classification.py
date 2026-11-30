"""Pass/Fail classification with an at-risk focus.

* Positive class for precision/recall/F1 = "Fail" (i.e. at-risk): recall answers
  "of the students who actually failed, how many did we flag in advance?"
* pass_prob stored for every row is OUT-OF-FOLD: each row is scored by a model
  that never saw it (5-fold, grouped by student). Scoring the training rows with
  the final model would give overconfident ~0/1 probabilities.
* Final_Score and Pass_Fail are never inputs (target leakage).
"""
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit, cross_val_predict
from sklearn.pipeline import make_pipeline

from src.config import (
    FIG_DIR, HIGH_RISK_BELOW, MEDIUM_RISK_BELOW, MODEL_DIR, MODEL_FEATURES, POWERBI_DIR,
    RANDOM_STATE, TARGET_CLASS, make_preprocessor, student_folds,
)


def candidates():
    return {
        "Logistic Regression": make_pipeline(
            make_preprocessor(), LogisticRegression(class_weight="balanced", max_iter=2000)),
        "Random Forest": make_pipeline(
            make_preprocessor(), RandomForestClassifier(
                n_estimators=300, min_samples_leaf=5, class_weight="balanced",
                random_state=RANDOM_STATE, n_jobs=-1)),
    }


def _metrics(y_pass, prob_pass):
    """y_pass: 1 = Pass. Metrics computed with Fail (at-risk) as the positive class."""
    pred_pass = (prob_pass >= 0.5).astype(int)
    y_fail, pred_fail = 1 - y_pass, 1 - pred_pass
    return {
        "Accuracy": accuracy_score(y_pass, pred_pass),
        "Precision_Fail": precision_score(y_fail, pred_fail, zero_division=0),
        "Recall_Fail": recall_score(y_fail, pred_fail),
        "F1_Fail": f1_score(y_fail, pred_fail),
        "Macro_F1": f1_score(y_pass, pred_pass, average="macro"),
        "ROC_AUC": roc_auc_score(y_pass, prob_pass),
    }


def risk_band(p: float) -> str:
    if p < HIGH_RISK_BELOW:
        return "High"
    if p < MEDIUM_RISK_BELOW:
        return "Medium"
    return "Low"


def run(df: pd.DataFrame) -> pd.DataFrame:
    X, groups = df[MODEL_FEATURES], df["Student_ID"]
    y = (df[TARGET_CLASS] == "Pass").astype(int)
    tr, te = next(GroupShuffleSplit(1, test_size=0.2, random_state=RANDOM_STATE)
                  .split(X, y, groups))
    cv = student_folds(groups)

    rows, oof_prob, holdout = [], {}, {}
    for name, model in candidates().items():
        model.fit(X.iloc[tr], y.iloc[tr])
        p_te = model.predict_proba(X.iloc[te])[:, 1]
        holdout[name] = (model, p_te)
        rows.append({"Model": name, "Evaluation": "Holdout test (20% of students)",
                     **_metrics(y.iloc[te].values, p_te)})
        p_oof = cross_val_predict(candidates()[name], X, y, cv=cv, groups=groups,
                                  method="predict_proba")[:, 1]
        oof_prob[name] = p_oof
        rows.append({"Model": name, "Evaluation": "5-fold grouped CV (all rows)",
                     **_metrics(y.values, p_oof)})
    metrics = pd.DataFrame(rows).round(4)

    # Select on cross-validated ROC-AUC: the dashboard ranks students by risk,
    # and AUC measures ranking quality independent of the 0.5 threshold.
    cvm = metrics[metrics.Evaluation.str.startswith("5-fold")].set_index("Model")
    best = cvm["ROC_AUC"].idxmax()
    metrics["Selected"] = np.where(metrics.Model == best, "Yes", "No")
    metrics.to_csv(POWERBI_DIR / "model_metrics.csv", index=False)

    # Long format (Model, Evaluation, Metric, Value) -- easiest for Power BI cards
    (metrics.melt(id_vars=["Model", "Evaluation", "Selected"], var_name="Metric",
                  value_name="Value")
     .to_csv(POWERBI_DIR / "model_metrics_long.csv", index=False))

    # Confusion matrix of the selected model on the holdout students
    _, p_te = holdout[best]
    cm = confusion_matrix(y.iloc[te], (p_te >= 0.5).astype(int), labels=[0, 1])
    labels = ["Fail", "Pass"]
    pd.DataFrame([{"Actual": labels[i], "Predicted": labels[j], "Count": int(cm[i, j])}
                  for i in range(2) for j in range(2)]
                 ).to_csv(POWERBI_DIR / "confusion_matrix.csv", index=False)

    fig, ax = plt.subplots(figsize=(4.8, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set(title=f"{best}\nHoldout confusion matrix", xlabel="Predicted", ylabel="Actual")
    fig.savefig(FIG_DIR / "09_confusion_matrix.png", bbox_inches="tight", dpi=130)
    plt.close(fig)

    # Permutation importance on holdout (model-agnostic, honest)
    model_te, _ = holdout[best]
    pi = permutation_importance(model_te, X.iloc[te], y.iloc[te], scoring="roc_auc",
                                n_repeats=20, random_state=RANDOM_STATE)
    imp = (pd.DataFrame({"Feature": MODEL_FEATURES, "Importance": pi.importances_mean,
                         "Std": pi.importances_std})
           .sort_values("Importance", ascending=False).round(4))
    imp.to_csv(POWERBI_DIR / "feature_importance.csv", index=False)

    fig, ax = plt.subplots(figsize=(7, 4))
    sns.barplot(imp, y="Feature", x="Importance", color="#2E5E8C", ax=ax)
    ax.set(title="What drives the pass/fail prediction?\n(permutation importance, drop in ROC-AUC)",
           xlabel="Drop in ROC-AUC when feature is shuffled", ylabel="")
    fig.savefig(FIG_DIR / "10_feature_importance.png", bbox_inches="tight", dpi=130)
    plt.close(fig)

    # Final model on all data -> used by the live demo's what-if predictor
    final = candidates()[best].fit(X, y)
    joblib.dump({"model": final, "name": best, "features": MODEL_FEATURES,
                 "cv_metrics": cvm.loc[best].to_dict()},
                MODEL_DIR / "pass_classifier.joblib")

    out = df.copy()
    out["pass_prob"] = oof_prob[best].round(4)
    out["Predicted_Pass_Fail"] = np.where(out["pass_prob"] >= 0.5, "Pass", "Fail")
    out["Prediction_Correct"] = np.where(out["Predicted_Pass_Fail"] == out[TARGET_CLASS],
                                         "Correct", "Incorrect")
    out["Risk_Band"] = out["pass_prob"].map(risk_band)

    # Fairness check: does the model work equally well across groups?
    fair_rows = []
    for col in ["Gender", "Department"]:
        for val, g in out.groupby(col):
            yg = (g[TARGET_CLASS] == "Pass").astype(int).values
            if len(np.unique(yg)) < 2:
                continue
            m = _metrics(yg, g["pass_prob"].values)
            fair_rows.append({"Group_Type": col, "Group": val, "Rows": len(g),
                              "Actual_Fail_Rate": round((1 - yg.mean()) * 100, 2),
                              "Flagged_High_Risk_Rate": round((g.Risk_Band == "High").mean() * 100, 2),
                              "Accuracy": round(m["Accuracy"], 4),
                              "Recall_Fail": round(m["Recall_Fail"], 4)})
    pd.DataFrame(fair_rows).to_csv(POWERBI_DIR / "fairness_by_group.csv", index=False)

    b = cvm.loc[best]
    print(f"[classify] selected={best}  CV acc={b.Accuracy:.3f} recall(Fail)={b.Recall_Fail:.3f} "
          f"precision(Fail)={b.Precision_Fail:.3f} F1(Fail)={b.F1_Fail:.3f} AUC={b.ROC_AUC:.3f}")
    print(metrics.to_string(index=False))
    return out


if __name__ == "__main__":
    from src.config import CLEAN_FILE
    run(pd.read_csv(CLEAN_FILE))
