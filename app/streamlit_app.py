"""Student Performance Analytics - live demo.

    streamlit run app/streamlit_app.py

Mirrors the Tableau dashboards (Overview, Performance Tracker, Segmentation,
Prediction, Student Detail) and adds a What-If predictor that scores a new
student with the trained models.
"""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import (  # noqa: E402
    DEPARTMENTS, HIGH_RISK_BELOW, MEDIUM_RISK_BELOW, MODEL_DIR, PASS_MARK, TABLEAU_DIR,
)

st.set_page_config(page_title="Student Performance Analytics", page_icon="🎓", layout="wide")

SEG_ORDER = ["At-Risk", "Borderline", "High Achiever"]
SEG_COLORS = {"At-Risk": "#C8553D", "Borderline": "#E0A458", "High Achiever": "#2E7D6B"}
RISK_ORDER = ["High", "Medium", "Low"]
RISK_COLORS = {"High": "#C8553D", "Medium": "#E0A458", "Low": "#2E7D6B"}
PF_COLORS = {"Pass": "#2E7D6B", "Fail": "#C8553D"}
GRADE_ORDER = ["O", "A", "B", "C", "D", "F"]
BAND_ORDER = ["<60%", "60-75%", "75-85%", "85%+"]
W = "stretch"


# ---------------------------------------------------------------- data loading
def _ensure_outputs():
    needed = [TABLEAU_DIR / "fact_student_semester.csv", MODEL_DIR / "pass_classifier.joblib"]
    if not all(p.exists() for p in needed):
        with st.spinner("First run: building dataset and training models (~20 s)..."):
            import run_pipeline
            run_pipeline.main()


@st.cache_data
def load_tables():
    _ensure_outputs()
    t = {name: pd.read_csv(TABLEAU_DIR / f"{name}.csv") for name in [
        "fact_student_semester", "model_metrics", "confusion_matrix", "feature_importance",
        "cluster_profile", "dept_semester_trend", "cleaning_log", "regression_metrics",
        "fairness_by_group", "cluster_k_selection"]}
    return t


@st.cache_resource
def load_models():
    _ensure_outputs()
    try:
        return {n: joblib.load(MODEL_DIR / f"{n}.joblib")
                for n in ["pass_classifier", "score_regressor", "segmenter"]}
    except Exception:  # e.g. scikit-learn version mismatch on a new machine -> retrain
        import run_pipeline
        run_pipeline.main(use_existing_raw=True)
        return {n: joblib.load(MODEL_DIR / f"{n}.joblib")
                for n in ["pass_classifier", "score_regressor", "segmenter"]}


T = load_tables()
M = load_models()
fact = T["fact_student_semester"]

# ---------------------------------------------------------------- sidebar
st.sidebar.title("🎓 Filters")
f_dept = st.sidebar.multiselect("Department", sorted(fact.Department.unique()))
f_sem = st.sidebar.multiselect("Semester", sorted(fact.Semester.unique()))
f_seg = st.sidebar.multiselect("Segment", SEG_ORDER)
f_risk = st.sidebar.multiselect("Risk band", RISK_ORDER)
st.sidebar.caption("Empty filter = all values. Filters apply to every tab except What-If.")

df = fact.copy()
for col, sel in [("Department", f_dept), ("Semester", f_sem), ("Segment", f_seg),
                 ("Risk_Band", f_risk)]:
    if sel:
        df = df[df[col].isin(sel)]

st.sidebar.divider()
st.sidebar.markdown(f"**{len(df):,}** records · **{df.Student_ID.nunique():,}** students in view")
st.sidebar.caption("Synthetic, reproducible dataset (seed 42). See README for details.")

st.title("Student Performance Analysis & Prediction")
st.caption("Python (pandas, scikit-learn) pipeline → Tableau-ready tables → this interactive dashboard")

if df.empty:
    st.warning("No records match the selected filters.")
    st.stop()


def pct(s):
    return (s == "Pass").mean() * 100


tabs = st.tabs(["📊 Overview", "📈 Performance Tracker", "🧩 Segmentation", "🎯 Prediction",
                "👤 Student Detail", "🔮 What-If Predictor", "🧹 Data & Method"])

# ================================================================ 1. OVERVIEW
with tabs[0]:
    c = st.columns(5)
    c[0].metric("Students", f"{df.Student_ID.nunique():,}")
    c[1].metric("Student-semester records", f"{len(df):,}")
    c[2].metric("Average final score", f"{df.Final_Score.mean():.1f}")
    c[3].metric("Pass rate", f"{pct(df.Pass_Fail):.1f}%")
    c[4].metric("High-risk records", f"{(df.Risk_Band == 'High').sum():,}",
                help=f"Predicted pass probability below {HIGH_RISK_BELOW:.0%}")

    a, b = st.columns(2)
    dep = (df.groupby("Department").agg(Pass_Rate=("Pass_Fail", pct),
                                        Avg_Score=("Final_Score", "mean"),
                                        Records=("Student_ID", "count"))
             .reset_index().sort_values("Pass_Rate"))
    fig = px.bar(dep, x="Pass_Rate", y="Department", orientation="h", text_auto=".1f",
                 color="Pass_Rate", color_continuous_scale=["#C8553D", "#E0A458", "#2E7D6B"],
                 range_color=[50, 100], title="Pass rate by department (%)",
                 hover_data={"Avg_Score": ":.1f", "Records": True},
                 labels={"Pass_Rate": "Pass rate (%)", "Avg_Score": "Avg score"})
    fig.update_layout(coloraxis_showscale=False, xaxis_range=[0, 100], yaxis_title=None)
    a.plotly_chart(fig, width=W)

    band = (df.groupby("Attendance_Band").agg(Pass_Rate=("Pass_Fail", pct),
                                              Records=("Student_ID", "count"))
              .reindex(BAND_ORDER).dropna().reset_index())
    fig = px.bar(band, x="Attendance_Band", y="Pass_Rate", text_auto=".1f",
                 title="Pass rate by attendance band (%)", color="Attendance_Band",
                 color_discrete_sequence=["#C8553D", "#E0A458", "#7FB7A4", "#2E7D6B"],
                 hover_data=["Records"], labels={"Pass_Rate": "Pass rate (%)"})
    fig.update_layout(showlegend=False, yaxis_range=[0, 105], xaxis_title="Attendance")
    b.plotly_chart(fig, width=W)

    a, b = st.columns(2)
    fig = px.histogram(df, x="Final_Score", color="Pass_Fail", nbins=40,
                       color_discrete_map=PF_COLORS, title="Final score distribution",
                       labels={"Final_Score": "Final score", "Pass_Fail": "Result"})
    fig.add_vline(PASS_MARK, line_dash="dash", annotation_text=f"Pass mark {PASS_MARK}")
    a.plotly_chart(fig, width=W)

    g = df.Grade.value_counts().reindex(GRADE_ORDER).fillna(0).reset_index()
    g.columns = ["Grade", "Records"]
    fig = px.bar(g, x="Grade", y="Records", text_auto=True, title="Grade distribution",
                 color_discrete_sequence=["#2E5E8C"])
    b.plotly_chart(fig, width=W)

    st.subheader("Top performers")
    top = (df.sort_values("Final_Score", ascending=False)
             [["Student_ID", "Department", "Semester", "Final_Score", "Attendance_Pct",
               "Internal_Avg", "Study_Hours", "Grade"]].head(10))
    st.dataframe(top, hide_index=True, width=W)

# ================================================================ 2. PERFORMANCE TRACKER
with tabs[1]:
    st.markdown("Average final score per semester. Dashed lines are linear trendlines; the slope "
                "is the average change in score per semester.")
    tr = (df.groupby(["Department", "Semester"])
            .agg(Avg_Final_Score=("Final_Score", "mean"), Pass_Rate=("Pass_Fail", pct))
            .reset_index())
    fig = go.Figure()
    palette = px.colors.qualitative.Safe
    slope_rows = []
    for i, (dept, g) in enumerate(tr.groupby("Department")):
        col = palette[i % len(palette)]
        fig.add_scatter(x=g.Semester, y=g.Avg_Final_Score, mode="lines+markers", name=dept,
                        line=dict(color=col, width=3))
        if len(g) >= 2:
            m, c0 = np.polyfit(g.Semester, g.Avg_Final_Score, 1)
            fig.add_scatter(x=g.Semester, y=c0 + m * g.Semester, mode="lines", showlegend=False,
                            line=dict(color=col, dash="dash", width=1), hoverinfo="skip")
            slope_rows.append({"Department": dept, "Slope / semester": round(m, 2),
                               "Trend": "Improving" if m > 0.5 else
                               "Declining" if m < -0.5 else "Stable",
                               f"Sem {g.Semester.min()} avg": round(g.Avg_Final_Score.iloc[0], 1),
                               f"Sem {g.Semester.max()} avg": round(g.Avg_Final_Score.iloc[-1], 1)})
    fig.update_layout(title="Score trend across semesters", xaxis=dict(dtick=1, title="Semester"),
                      yaxis_title="Average final score", height=460)
    st.plotly_chart(fig, width=W)

    a, b = st.columns([3, 2])
    if slope_rows:
        a.dataframe(pd.DataFrame(slope_rows).sort_values("Slope / semester"), hide_index=True,
                    width=W)
    fig = px.line(tr, x="Semester", y="Pass_Rate", color="Department", markers=True,
                  title="Pass rate by semester (%)",
                  labels={"Pass_Rate": "Pass rate (%)"})
    fig.update_layout(xaxis_dtick=1, height=330, legend=dict(font=dict(size=9)))
    b.plotly_chart(fig, width=W)

    st.subheader("Score regression model")
    st.dataframe(T["regression_metrics"], hide_index=True, width=W)
    fig = px.scatter(df, x="Final_Score", y="Predicted_Score", opacity=0.4,
                     color="Department", title="Predicted (out-of-fold) vs actual final score")
    fig.add_shape(type="line", x0=0, y0=0, x1=100, y1=100, line=dict(dash="dash", color="black"))
    st.plotly_chart(fig, width=W)

# ================================================================ 3. SEGMENTATION
with tabs[2]:
    st.markdown("KMeans (k = 3) on attendance, internals, assignments, study hours, previous GPA "
                "and backlogs. Clusters are named by their average final score.")
    seg = (df.groupby("Segment")
             .agg(Records=("Student_ID", "count"), Attendance=("Attendance_Pct", "mean"),
                  Internal_Avg=("Internal_Avg", "mean"), Study_Hours=("Study_Hours", "mean"),
                  Backlogs=("Backlog_Count", "mean"), Avg_Final=("Final_Score", "mean"),
                  Pass_Rate=("Pass_Fail", pct), Avg_Pass_Prob=("pass_prob", "mean"))
             .reindex(SEG_ORDER).dropna(how="all").round(2).reset_index())
    c = st.columns(len(seg))
    for col, (_, r) in zip(c, seg.iterrows()):
        col.metric(r.Segment, f"{int(r.Records):,} records",
                   f"{r.Pass_Rate:.0f}% pass", delta_color="off")
    st.dataframe(seg, hide_index=True, width=W)

    a, b = st.columns(2)
    gs = df.groupby(["Segment", "Grade"]).size().reset_index(name="Records")
    fig = px.bar(gs, x="Segment", y="Records", color="Grade", title="Grade distribution by segment",
                 category_orders={"Segment": SEG_ORDER, "Grade": GRADE_ORDER},
                 color_discrete_sequence=px.colors.sequential.Tealgrn_r)
    a.plotly_chart(fig, width=W)
    fig = px.treemap(df, path=["Segment", "Department"], color="Segment",
                     color_discrete_map={**SEG_COLORS, "(?)": "#999"},
                     title="Segment mix by department")
    b.plotly_chart(fig, width=W)

    fig = px.scatter(df, x="Attendance_Pct", y="Final_Score", color="Segment",
                     color_discrete_map=SEG_COLORS, opacity=0.55,
                     category_orders={"Segment": SEG_ORDER},
                     hover_data=["Student_ID", "Department", "Semester"],
                     title="Attendance vs final score, coloured by segment",
                     labels={"Attendance_Pct": "Attendance (%)", "Final_Score": "Final score"})
    fig.add_hline(PASS_MARK, line_dash="dot")
    st.plotly_chart(fig, width=W)
    with st.expander("Why k = 3? (silhouette scores)"):
        st.dataframe(T["cluster_k_selection"], hide_index=True)
        st.caption("k = 2 has the highest silhouette but only separates 'strong' from 'weak'. "
                   "k = 3 is kept because it isolates a distinct borderline group that mentors "
                   "can act on, with only a small loss in separation.")

# ================================================================ 4. PREDICTION
with tabs[3]:
    mm = T["model_metrics"]
    sel = mm[(mm.Selected == "Yes") & mm.Evaluation.str.startswith("5-fold")].iloc[0]
    st.markdown(f"**Selected model: {sel.Model}** · evaluated with 5-fold cross-validation "
                "grouped by student (no student appears in both training and test folds). "
                "Precision/recall/F1 treat **Fail = at-risk** as the positive class.")
    c = st.columns(5)
    c[0].metric("Accuracy", f"{sel.Accuracy:.1%}")
    c[1].metric("Recall (Fail)", f"{sel.Recall_Fail:.1%}", help="Share of actual failures flagged")
    c[2].metric("Precision (Fail)", f"{sel.Precision_Fail:.1%}",
                help="Share of flagged students who actually failed")
    c[3].metric("F1 (Fail)", f"{sel.F1_Fail:.3f}")
    c[4].metric("ROC-AUC", f"{sel.ROC_AUC:.3f}")

    a, b = st.columns([2, 3])
    cm = pd.crosstab(df.Pass_Fail, df.Predicted_Pass_Fail).reindex(
        index=["Fail", "Pass"], columns=["Fail", "Pass"]).fillna(0).astype(int)
    fig = px.imshow(cm, text_auto=True, color_continuous_scale="Blues",
                    labels=dict(x="Predicted", y="Actual", color="Records"),
                    title=f"Confusion matrix (filtered view) · accuracy "
                          f"{(df.Pass_Fail == df.Predicted_Pass_Fail).mean():.1%}")
    fig.update_layout(coloraxis_showscale=False)
    a.plotly_chart(fig, width=W)
    fig = px.histogram(df, x="pass_prob", color="Pass_Fail", nbins=30, barmode="overlay",
                       color_discrete_map=PF_COLORS, title="Predicted pass probability vs actual result",
                       labels={"pass_prob": "Predicted pass probability", "Pass_Fail": "Actual"})
    fig.add_vline(HIGH_RISK_BELOW, line_dash="dash", annotation_text="High risk")
    fig.add_vline(MEDIUM_RISK_BELOW, line_dash="dot", annotation_text="Medium")
    b.plotly_chart(fig, width=W)

    a, b = st.columns([3, 2])
    with a:
        st.subheader("At-risk watch list")
        watch = (df[df.Risk_Band.isin(["High", "Medium"])]
                 .sort_values("pass_prob")
                 [["Student_ID", "Department", "Semester", "Mentor_ID", "Attendance_Pct",
                   "Internal_Avg", "Study_Hours", "Backlog_Count", "pass_prob", "Risk_Band",
                   "Pass_Fail"]])
        st.dataframe(watch, hide_index=True, width=W, height=380,
                     column_config={"pass_prob": st.column_config.ProgressColumn(
                         "Pass probability", min_value=0, max_value=1, format="%.2f")})
        st.download_button("Download watch list (CSV)", watch.to_csv(index=False),
                           "at_risk_watch_list.csv", "text/csv")
    with b:
        fi = T["feature_importance"].sort_values("Importance")
        fig = px.bar(fi, x="Importance", y="Feature", orientation="h", error_x="Std",
                     title="Feature importance (drop in ROC-AUC)",
                     color_discrete_sequence=["#2E5E8C"])
        st.plotly_chart(fig, width=W)

    with st.expander("All model results (holdout + cross-validation)"):
        st.dataframe(mm, hide_index=True, width=W)
    with st.expander("Fairness check by gender and department"):
        st.dataframe(T["fairness_by_group"], hide_index=True, width=W)
        st.caption("Recall for the Fail class is similar across genders, so the model does not "
                   "systematically miss at-risk students of one gender. Higher flag rates in "
                   "Mechanical reflect its genuinely higher fail rate.")

# ================================================================ 5. STUDENT DETAIL
with tabs[4]:
    ids = sorted(df.Student_ID.unique())
    default = df.sort_values("pass_prob").Student_ID.iloc[0]
    sid = st.selectbox("Student ID", ids, index=ids.index(default),
                       help="Defaults to the highest-risk student in the current filter")
    h = fact[fact.Student_ID == sid].sort_values("Semester")
    last = h.iloc[-1]
    c = st.columns(5)
    c[0].metric("Department", last.Department)
    c[1].metric("Mentor", last.Mentor_ID)
    c[2].metric("Latest segment", last.Segment)
    c[3].metric("Latest pass probability", f"{last.pass_prob:.0%}")
    c[4].metric("Risk band", last.Risk_Band)
    a, b = st.columns(2)
    fig = go.Figure()
    fig.add_scatter(x=h.Semester, y=h.Final_Score, name="Actual", mode="lines+markers",
                    line=dict(width=3, color="#2E5E8C"))
    fig.add_scatter(x=h.Semester, y=h.Predicted_Score, name="Predicted", mode="lines+markers",
                    line=dict(dash="dash", color="#E0A458"))
    fig.add_hline(PASS_MARK, line_dash="dot", annotation_text="Pass mark")
    fig.update_layout(title="Final score by semester", xaxis_dtick=1, yaxis_range=[0, 100])
    a.plotly_chart(fig, width=W)
    fig = px.line(h, x="Semester", y=["Attendance_Pct", "Internal_Avg", "Assignment_Score"],
                  markers=True, title="Engagement indicators")
    fig.update_layout(xaxis_dtick=1, yaxis_range=[0, 100], legend_title=None)
    b.plotly_chart(fig, width=W)
    st.dataframe(h.drop(columns=["Dept_Code", "Semester_Label", "perf_cluster"]),
                 hide_index=True, width=W)

# ================================================================ 6. WHAT-IF
with tabs[5]:
    st.markdown("Enter a student's **pre-exam** indicators to get a pass probability, predicted "
                "score and segment from the trained models. Use it to test interventions.")
    clf, reg, segm = M["pass_classifier"], M["score_regressor"], M["segmenter"]
    with st.form("whatif"):
        c1, c2, c3 = st.columns(3)
        dept_name = c1.selectbox("Department", list(DEPARTMENTS.values()))
        sem = c1.selectbox("Semester", [1, 2, 3, 4], index=1)
        backlogs = c1.number_input("Backlogs carried", 0, 10, 0)
        att = c2.slider("Attendance (%)", 30.0, 100.0, 72.0, 0.5)
        int1 = c2.slider("Internal marks 1", 0.0, 100.0, 48.0, 0.5)
        int2 = c2.slider("Internal marks 2", 0.0, 100.0, 46.0, 0.5)
        asg = c3.slider("Assignment score", 0.0, 100.0, 58.0, 0.5)
        hrs = c3.slider("Study hours / week", 0.0, 35.0, 7.0, 0.5)
        gpa = c3.slider("Previous GPA (10-pt)", 0.0, 10.0, 6.0, 0.1)
        go_btn = st.form_submit_button("Predict", type="primary")

    code = {v: k for k, v in DEPARTMENTS.items()}[dept_name]

    def row(**over):
        r = {"Attendance_Pct": att, "Internal_Marks_1": int1, "Internal_Marks_2": int2,
             "Assignment_Score": asg, "Study_Hours": hrs, "Previous_GPA": gpa,
             "Backlog_Count": backlogs, "Semester": sem, "Dept_Code": code}
        r.update(over)
        return pd.DataFrame([r])[clf["features"]]

    x = row()
    p = float(clf["model"].predict_proba(x)[0, 1])
    score = float(np.clip(reg["model"].predict(x[reg["features"]])[0], 0, 100))
    seg_feats = list(segm["pipeline"][0].feature_names_in_)
    seg_name = segm["names"][segm["rank"][int(segm["pipeline"].predict(x[seg_feats])[0])]]
    band = "High" if p < HIGH_RISK_BELOW else "Medium" if p < MEDIUM_RISK_BELOW else "Low"

    a, b = st.columns([2, 3])
    with a:
        fig = go.Figure(go.Indicator(
            mode="gauge+number", value=p * 100, number={"suffix": "%"},
            title={"text": "Pass probability"},
            gauge={"axis": {"range": [0, 100]}, "bar": {"color": "#2E5E8C"},
                   "steps": [{"range": [0, HIGH_RISK_BELOW * 100], "color": "#F2C4B8"},
                             {"range": [HIGH_RISK_BELOW * 100, MEDIUM_RISK_BELOW * 100],
                              "color": "#F6E0BC"},
                             {"range": [MEDIUM_RISK_BELOW * 100, 100], "color": "#C6E2D8"}]}))
        fig.update_layout(height=280, margin=dict(t=60, b=10))
        st.plotly_chart(fig, width=W)
        c = st.columns([1, 1])
        c[0].metric("Risk band", band)
        c[1].metric("Predicted score", f"{score:.1f}")
        st.metric("Segment", seg_name)
    with b:
        st.markdown("**Intervention scenarios** (one change at a time)")
        scen = [
            ("Current inputs", {}),
            ("Attendance raised to 85%", {"Attendance_Pct": max(att, 85.0)}),
            ("+4 study hours / week", {"Study_Hours": min(hrs + 4, 35.0)}),
            ("Internal 2 improved by 10", {"Internal_Marks_2": min(int2 + 10, 100.0)}),
            ("All three together", {"Attendance_Pct": max(att, 85.0),
                                    "Study_Hours": min(hrs + 4, 35.0),
                                    "Internal_Marks_2": min(int2 + 10, 100.0)}),
        ]
        out = []
        for name, over in scen:
            xi = row(**over)
            out.append({"Scenario": name,
                        "Pass probability": float(clf["model"].predict_proba(xi)[0, 1]),
                        "Predicted score": round(float(np.clip(
                            reg["model"].predict(xi[reg["features"]])[0], 0, 100)), 1)})
        out = pd.DataFrame(out)
        out["Change vs current"] = (out["Pass probability"] - p).map(lambda v: f"{v:+.0%}")
        st.dataframe(out, hide_index=True, width=W,
                     column_config={"Pass probability": st.column_config.ProgressColumn(
                         min_value=0, max_value=1, format="%.2f")})
        st.caption(f"Models: {clf['name']} (classification), {reg['name']} (score). "
                   "Associations learned from data, not guaranteed causal effects.")

# ================================================================ 7. DATA & METHOD
with tabs[6]:
    st.subheader("Cleaning log")
    st.dataframe(T["cleaning_log"], hide_index=True, width=W)
    st.subheader("Pipeline")
    st.markdown("""
1. **Generate / load** raw export → `data/raw/student_performance_raw.csv`
2. **Clean** – remove duplicates, fix `"78%"` text, clip out-of-range values, standardise
   department names, recover missing departments from the student's other semesters,
   **drop** rows without a final score (the target is never imputed), impute remaining
   numeric gaps with the department-semester median.
3. **EDA** – distributions, correlations, attendance and study-hour effects.
4. **Clustering** – KMeans (k = 3) on standardised pre-exam indicators.
5. **Regression** – linear vs polynomial; also per-department semester trend slopes.
6. **Classification** – Logistic Regression vs Random Forest, class-balanced, evaluated with
   student-grouped CV; out-of-fold `pass_prob` stored for every record.
7. **Export** – star schema CSVs in `outputs/tableau/` for the Tableau dashboards.
""")
    st.download_button("Download fact table (CSV)",
                       fact.to_csv(index=False), "fact_student_semester.csv", "text/csv")
