# Power BI Build Guide

Build time: about 60–90 minutes in **Power BI Desktop** (free, Windows).
Everything Power BI needs is in `outputs/powerbi/`, produced by `python run_pipeline.py`.

Save the finished file as `powerbi/Student_Performance_Dashboard.pbix` and commit it.

---

## 1. Load the data

**Home → Get data → Text/CSV** and load these files (load each one; don't combine them):

| File | Role | Grain |
|---|---|---|
| `fact_student_semester.csv` | Fact table | 1 row per student × semester (2,376 rows) |
| `dim_department.csv` | Dimension | 1 row per department |
| `dim_faculty.csv` | Dimension | 1 row per mentor |
| `dim_student.csv` | Dimension | 1 row per student (latest status) |
| `dept_semester_trend.csv` | Trend table | department × semester, with trendline values |
| `cluster_profile.csv` | Segment profile | 1 row per segment |
| `model_metrics_long.csv` | Model results | Model × Evaluation × Metric |
| `confusion_matrix.csv` | Holdout confusion matrix | 4 rows |
| `feature_importance.csv` | Model drivers | 1 row per feature |
| `fairness_by_group.csv` | Fairness check | gender / department |
| `cleaning_log.csv` | Data-quality evidence | 1 row per cleaning step |

In **Transform data (Power Query)**, check these types, then **Close & Apply**:

- `Student_ID`, `Dept_Code`, `Mentor_ID`: **Text**
- `Semester`, `Backlog_Count`, `perf_cluster`, `*_Order`: **Whole number**
- All scores, `pass_prob`, `Predicted_Score`: **Decimal number**

> If decimals load as whole numbers, your Windows locale uses a comma as the decimal
> separator. In Power Query: right-click the column → **Change Type → Using Locale →
> Decimal Number, English (United States)**.

## 2. Model view: relationships

Draw these relationships, all **Many-to-one (\*:1)**, cross-filter direction **Single**:

```
fact_student_semester[Dept_Code]   *──1  dim_department[Dept_Code]
fact_student_semester[Mentor_ID]   *──1  dim_faculty[Mentor_ID]
fact_student_semester[Student_ID]  *──1  dim_student[Student_ID]
dept_semester_trend[Department]    *──1  dim_department[Department]
```

The other tables are standalone. They feed specific cards and tables only.

**Sort-by-column** (select the column → Column tools → Sort by column):

| Column | Sort by |
|---|---|
| `fact_student_semester[Risk_Band]` | `Risk_Order` |
| `fact_student_semester[Attendance_Band]` | `Attendance_Band_Order` |
| `fact_student_semester[Grade]` | `Grade_Order` |
| `fact_student_semester[Segment]` | `perf_cluster` |

Hide the `*_Order` columns and `perf_cluster` from report view (right-click → Hide).

## 3. Measures

1. **Home → Enter data** → name the table `_Measures` → **Load**.
2. Add every measure in `powerbi/dax_measures.dax` (**Modeling → New measure**, paste one at a time).
3. Format `Pass Rate %`, `High Risk %`, `Avg Pass Probability`, `Model Accuracy`, `Recall (Fail)`,
   `Precision (Fail)` and `Avg Attendance %` as **Percentage, 1 decimal**.

Sanity check: with no filters, `Model Accuracy` must show **83.5 %**. That is the same number
the pipeline reports for 5-fold cross-validation. If it doesn't, a column type is wrong.

## 4. Theme and canvas

- **View → Themes → Browse for themes** → `powerbi/theme.json`
- Page size: **16:9 (1280 × 720)**
- On every page, put the same slicer panel on the left:
  `dim_department[Department]`, `fact_student_semester[Semester]` (tile style),
  `fact_student_semester[Segment]`, `fact_student_semester[Risk_Band]`.
  Then **View → Sync slicers** → sync all four across the four main pages.

> Use `dim_department[Department]` for the slicer, **not** the fact column. The dimension
> filters the fact table *and* the trend table at the same time.

---

## Page 1: Overview

| Visual | Fields | Notes |
|---|---|---|
| Text box / card | `Overview Title` | dynamic title |
| 5 × Card | `Total Students`, `Avg Final Score`, `Pass Rate %`, `Avg Attendance %`, `High Risk Count` | top row |
| Clustered bar | Y: `dim_department[Department]`, X: `Pass Rate %` | Bars colour → fx → Field value → `Pass Rate Colour`; sort descending |
| Clustered column | X: `Attendance_Band`, Y: `Pass Rate %` | shows attendance effect |
| Column chart | X: `Grade`, Y: `Total Records` | grade distribution |
| Table | `Student_ID`, `Department`, `Semester`, `Final_Score`, `Attendance_Pct`, `Grade` | **Filters pane → Student_ID → Top N = 10 by Final_Score** (top performers) |

## Page 2: Performance Tracker (regression)

| Visual | Fields | Notes |
|---|---|---|
| Line chart | X: `dept_semester_trend[Semester]`, Y: `Avg_Final_Score` **and** `Trend_Line`, **Small multiples**: `Department` | Format `Trend_Line` as a dashed line. The trend line is the fitted linear regression from Python, so it matches the report exactly. |
| Table | `Department`, `Slope_per_Semester`, `Trend` (from `dept_semester_trend`, set aggregation to *Don't summarize* / *First*) | conditional icon on `Trend` |
| Line chart | X: `fact[Semester]`, Y: `Pass Rate %`, Legend: `dim_department[Department]` | pass-rate trend |
| Matrix | Rows: `Department`, Columns: `Semester`, Values: `Avg Final Score`, `Score Change vs Previous Semester` | semester-over-semester change |
| Scatter | X: `Final_Score`, Y: `Predicted_Score`, Details: `Student_ID`, `Semester` | Analytics pane → add an X = Y reference line if available |

Expected story: Computer Science improves (+1.35 per semester), Mechanical declines (−2.03),
and the others stay stable.

## Page 3: Student Segmentation (clustering)

| Visual | Fields | Notes |
|---|---|---|
| 3 × Card | `Total Records` filtered to each Segment (visual-level filter) | |
| Stacked bar | Y: `Segment`, X: `Total Records`, Legend: `Grade` | grade mix per cluster |
| Treemap | Category: `Segment`, Details: `Department`, Values: `Total Records` | replaces the "map" visual: departments are not geographic |
| Table | all columns of `cluster_profile` | summary of each cluster |
| Scatter | X: `Attendance_Pct`, Y: `Final_Score`, Legend: `Segment`, Details: `Student_ID`, `Semester` | colours: At-Risk #C8553D, Borderline #E0A458, High Achiever #2E7D6B |

## Page 4: Prediction Dashboard (classification)

| Visual | Fields | Notes |
|---|---|---|
| Card | `Selected Model` | shows "Logistic Regression" |
| 4 × Card | `Model Accuracy`, `Recall (Fail)`, `Precision (Fail)`, `ROC AUC (CV)` | the first three respond to slicers |
| Gauge | Value: `Avg Pass Probability`, Min 0, Max 1, Target 0.75 | average model confidence |
| Matrix (confusion matrix) | Rows: `Pass_Fail`, Columns: `Predicted_Pass_Fail`, Values: `Total Records` | Cell elements → Background colour → gradient |
| Slicer | `pass_prob` (style **Between**) | probability-range filter |
| Table (watch list) | `Student_ID`, `Department`, `Semester`, `Mentor_ID`, `Attendance_Pct`, `Internal_Avg`, `pass_prob`, `Risk_Band` | Filter `Risk_Band` = High, Medium; sort by `pass_prob` ascending; title = `Watch List Title` (fx) |
| Bar chart | `feature_importance[Feature]` vs `Importance` | why students get flagged |
| Table (optional) | `fairness_by_group` | fairness check |

## Page 5: Student Detail (drillthrough)

1. Add a new page and name it `Student Detail`.
2. In **Visualizations → Drill through**, drag `fact_student_semester[Student_ID]` into the well.
3. Add these visuals:
   - Cards: `Department`, `Mentor_ID`, `Segment`, `Avg Pass Probability`
   - Line chart: X `Semester`, Y `Final_Score` and `Predicted_Score`
   - Line chart: X `Semester`, Y `Attendance_Pct`, `Internal_Avg`, `Assignment_Score`
   - Table: every semester row for the student
4. Test it: on Page 4, right-click a student in the watch list → **Drill through → Student Detail**.

## Page 6 (hidden): Segment tooltip

1. Add a new page and set **Page information → Allow use as tooltip = On**, Canvas size = **Tooltip**.
2. Add cards for `Avg Final Score`, `Pass Rate %`, `Avg Attendance %` and a small bar of `Grade`.
3. On the Page 3 scatter: Format → Tooltips → Type = Report page → pick this page.
4. Hide the page.

## Interactivity checklist (what the evaluator will click)

- [ ] Slicers synced across pages 1–4
- [ ] Clicking a bar cross-filters the other visuals (Format → Edit interactions if needed)
- [ ] Drillthrough from the watch list to Student Detail works
- [ ] Custom tooltip appears on the segmentation scatter
- [ ] Probability-range slicer changes the watch list
- [ ] `Model Accuracy` = 83.5 % with no filters

## Sharing / live demo

- **In class:** open the `.pbix` in Power BI Desktop and present it in Reading view.
- **Online:** **File → Publish → Publish to Power BI** (needs your university Microsoft account).
  "Publish to web" is often disabled by university admins. If it is, use the Streamlit
  app (see README) as the public live-demo link and show the `.pbix` from your laptop.
- **Backup:** **File → Export → Export to PDF** and keep the PDF in `powerbi/`.
