# Tableau Build Guide: Student Performance Dashboard

**Result:** `tableau/Student_Performance_Dashboard.twbx`, with 4 dashboards, a student drill-down dashboard and a story.

**Software:** Tableau Desktop Public Edition (free, public.tableau.com) or Tableau Desktop.
**Time:** about 75 minutes.

All data comes from `outputs/tableau/`, written by `python run_pipeline.py`.

> **Field names:** Tableau tidies CSV column names automatically. Underscores become spaces, so
> `Attendance_Pct` shows as **Attendance Pct** and `pass_prob` as **Pass Prob**. This guide uses
> the tidied names. In the calculation editor, type `[` and pick the field from the list rather
> than typing it out.

---

## 1. Connect the data (10 min)

### 1.1 Main data source: the data model
1. **Connect → To a File → Text file** → `outputs/tableau/fact_student_semester.csv`.
2. The other CSVs in the folder appear on the left. Drag each of these next to `fact_student_semester.csv` on the canvas. A relationship line ("noodle") appears each time; set the fields as shown:

| Drag in | Relate `fact_student_semester` field | = | Field in the new table | Meaning |
|---|---|---|---|---|
| `dim_department.csv` | Dept Code | = | Dept Code | many students → one department |
| `dim_faculty.csv` | Mentor ID | = | Mentor ID | many students → one mentor |
| `dim_student.csv` | Student ID | = | Student ID | many semesters → one student |

3. Drag `dept_semester_trend.csv` next to **dim_department** (not the fact table), and relate **Department = Department**.
4. For each relationship, open **Performance Options** and set Cardinality to **Many** (fact side) and **One** (dimension side).
5. Rename the data source (top-left) to **Student Performance**.

✅ The data grid shows **2,376 rows** for `fact_student_semester`.

### 1.2 Small standalone data sources
These tables feed single sheets and have no relationships. For each one, use **Data → New Data Source → Text file**:
- `model_metrics_long.csv` → rename it **Model Metrics**
- `feature_importance.csv` → **Feature Importance**
- `cluster_profile.csv` → **Segment Profile**
- `fairness_by_group.csv` → **Fairness**
- `cleaning_log.csv` → **Cleaning Log**

### 1.3 Field settings (main source, in any worksheet's Data pane)
- **Semester:** right-click → **Convert to Dimension**.
- **Sort orders.** For each field below, right-click → Default Properties → **Sort** → *Sort By: Field* → choose the field → *Aggregation: Minimum*, ascending:
  - Risk Band by **Risk Order**
  - Attendance Band by **Attendance Band Order**
  - Grade by **Grade Order**
  - Segment by **Perf Cluster**
- **Colours.** Right-click → Default Properties → **Color**, and double-click each value to set its hex code:

| Field | Value → colour |
|---|---|
| Pass Fail | Pass `#2E7D6B` · Fail `#C8553D` |
| Segment | High Achiever `#2E7D6B` · Borderline `#E0A458` · At-Risk `#C8553D` |
| Risk Band | Low `#2E7D6B` · Medium `#E0A458` · High `#C8553D` |
| Predicted Pass Fail | Pass `#2E7D6B` · Fail `#C8553D` |

- Hide fields you won't use: right-click → Hide **Risk Order**, **Attendance Band Order**, **Grade Order** and **Score Residual**.

## 2. Calculated fields (10 min)

Create these in the **Student Performance** source via **Analysis → Create Calculated Field**. Set the format of the percentage fields to **Percentage, 1 decimal** (right-click → Default Properties → Number Format).

```
Records            = COUNT([Student ID])
Students           = COUNTD([Student ID])
Avg Final Score    = AVG([Final Score])
Pass Rate          = SUM(IF [Pass Fail] = "Pass" THEN 1 ELSE 0 END) / COUNT([Pass Fail])
Avg Attendance     = AVG([Attendance Pct]) / 100
High Risk Records  = SUM(IF [Risk Band] = "High" THEN 1 ELSE 0 END)

Model Accuracy     = SUM(IF [Prediction Correct] = "Correct" THEN 1 ELSE 0 END) / COUNT([Prediction Correct])
Fails Caught       = SUM(IF [Pass Fail] = "Fail" AND [Predicted Pass Fail] = "Fail" THEN 1 ELSE 0 END)
Recall (Fail)      = [Fails Caught] / SUM(IF [Pass Fail] = "Fail" THEN 1 ELSE 0 END)
Precision (Fail)   = [Fails Caught] / SUM(IF [Predicted Pass Fail] = "Fail" THEN 1 ELSE 0 END)
Avg Pass Probability = AVG([Pass Prob])

Score Change vs Previous Semester = [Avg Final Score] - LOOKUP([Avg Final Score], -1)
```
These format as Percentage: **Pass Rate, Avg Attendance, Model Accuracy, Recall (Fail), Precision (Fail), Avg Pass Probability**.

**Pass Prob bins:** right-click **Pass Prob** → Create → Bins → size **0.05**.

✅ **Check:** drag **Model Accuracy** onto an empty sheet. It must show **83.5%**, the same as the Python pipeline. If not, a field type is wrong.

---

## 3. Worksheets (35 min)

Make one worksheet per row below. **Name each sheet exactly as shown** (double-click the tab). Defaults: Marks = Automatic, labels on, tooltips left as they are.

### Overview
| Sheet | Build |
|---|---|
| `KPI Overview` | Columns: **Measure Names**. Text: **Measure Values**. Filter Measure Names to Students, Avg Final Score, Pass Rate, Avg Attendance, High Risk Records. Format Measure Values at 20 pt. |
| `Pass Rate by Department` | Rows: Department. Columns: Pass Rate. Sort descending. Color: Pass Rate (Red-Green Diverging, center 0.75). Label on. |
| `Pass Rate by Attendance` | Columns: Attendance Band. Rows: Pass Rate. Color: Attendance Band (red → green). Label on. |
| `Grade Distribution` | Columns: Grade. Rows: Records. Label on. |
| `Top Performers` | Rows: Student ID, Department. Text: **MAX**(Final Score). Filter Student ID → Top → **10 by Final Score, Maximum**. Sort descending. |

### Performance Tracker (regression)
| Sheet | Build |
|---|---|
| `Score Trend` | Columns: **Semester** (right-click on the shelf → *Continuous*). Rows: Avg Final Score. Color: Department. Marks: Line. **Analytics pane → drag Trend Line → Linear.** Hover each trend line to see its slope. |
| `Trend Slopes` | Uses **dept_semester_trend** fields. Rows: Department (dept_semester_trend), Trend. Text: AVG(Slope per Semester). Sort ascending. |
| `Pass Rate Trend` | Columns: Semester. Rows: Pass Rate. Color: Department. Marks: Line. |
| `Semester Change` | Rows: Department. Columns: Semester. Text: Score Change vs Previous Semester. Right-click the pill → **Compute Using → Semester**. |
| `Predicted vs Actual` | **Analysis → uncheck Aggregate Measures.** Columns: Final Score. Rows: Predicted Score. Color: Department. Opacity 40%. Analytics → Trend Line. |

✅ **Check:** the Score Trend slopes match the Python pipeline: Computer Science **≈ +1.35** and Mechanical **≈ −2.03** marks per semester. Tableau's own regression confirms the Python result.

### Segmentation (clustering)
| Sheet | Build |
|---|---|
| `Segment Grades` | Rows: Segment. Columns: Records. Color: Grade. (Stacked bar.) |
| `Segment Treemap` | Marks: **Square**. Color: Segment. Size: Records. Label: Segment, Department, Records. Detail: Department. |
| `Attendance vs Score` | Aggregate Measures **off**. Columns: Attendance Pct. Rows: Final Score. Color: Segment. Detail: Student ID, Semester. Analytics → Reference Line → constant **40** on Final Score ("Pass mark"). |
| `Segment Profile` | **Segment Profile** source. Rows: Segment. Columns: Measure Names. Text: Measure Values (keep Students, Avg Attendance, Avg Study Hours, Avg Backlogs, Avg Final Score, Pass Rate). |

### Prediction (classification)
| Sheet | Build |
|---|---|
| `Model KPIs` | Columns: Measure Names. Text: Measure Values. Filter to Model Accuracy, Recall (Fail), Precision (Fail), Avg Pass Probability. |
| `ROC-AUC` | **Model Metrics** source. Filters: Selected = Yes, Evaluation = 5-fold grouped CV (all rows), Metric = ROC_AUC. Text: SUM(Value), 3 decimals. |
| `Confusion Matrix` | Rows: Pass Fail ("Actual"). Columns: Predicted Pass Fail. Marks: **Square**. Color: Records (Blue). Label: Records. |
| `Pass Probability Distribution` | Columns: Pass Prob (bin). Rows: Records. Color: Pass Fail. |
| `At-Risk Watch List` | Rows: Student ID, Department, Semester, Mentor ID, Risk Band. Text: **MIN**(Pass Prob) and AVG(Attendance Pct). Filter Risk Band = High, Medium. Sort by Pass Prob ascending. |
| `Feature Importance` | **Feature Importance** source. Rows: Feature. Columns: SUM(Importance). Sort descending. |
| `Fairness` (optional) | **Fairness** source. Rows: Group Type, Group. Text: Measure Values (Accuracy, Recall Fail). |

### Student Detail (drill-down)
| Sheet | Build |
|---|---|
| `Student History` | Columns: Semester. Rows: **Measure Values**. Filter Measure Names to Final Score and Predicted Score (AVG). Color: Measure Names. Marks: Line. Analytics → Reference Line → constant 40. |
| `Student Record` | Rows: Semester. Columns: Measure Names. Text: Measure Values (Attendance Pct, Internal Avg, Assignment Score, Study Hours, Final Score, Pass Prob, Segment as a row dimension). |

---

## 4. Dashboards (15 min)

For each dashboard: click **New Dashboard**, set Size → **Fixed, 1200 × 800**, and drag in the sheets. Add a **Text** object with the title.

| Dashboard | Sheets |
|---|---|
| **1 Overview** | KPI Overview (top) · Pass Rate by Department · Pass Rate by Attendance · Grade Distribution · Top Performers |
| **2 Performance Tracker** | Score Trend · Trend Slopes · Pass Rate Trend · Semester Change |
| **3 Segmentation** | Segment Grades · Segment Treemap · Attendance vs Score · Segment Profile |
| **4 Prediction** | Model KPIs + ROC-AUC (top) · Confusion Matrix · Pass Probability Distribution · At-Risk Watch List · Feature Importance |
| **5 Student Detail** | Student History · Student Record |

**Filters** (dashboards 1–4):
1. On one sheet, right-click Department → **Show Filter**. Do the same for Semester, Segment and Risk Band. On dashboard 4, also show **Pass Prob** as a *range* filter.
2. On each filter card, open the ▾ menu → **Apply to Worksheets → All Using Related Data Sources**. One click then filters every chart.

**Interactivity:**
- **Use as filter:** on dashboards 1–3, select a chart → click the funnel icon. Clicking a bar then filters the other charts.
- **Drill-down action:** Dashboard → **Actions → Add Action → Filter…**
  - Source: dashboard *4 Prediction*, sheet *At-Risk Watch List*. Run action on: **Select**.
  - Target: dashboard *5 Student Detail*, both sheets.
  - Target filters: Selected Fields → **Student ID**.
  - Clearing the selection will: **Keep filtered values**.

  Clicking a student in the watch list now opens their semester history.
- **Viz in tooltip** (optional): on *Attendance vs Score*, Tooltip → Insert → Sheets → *Segment Grades*.

## 5. Story (5 min)

Click **New Story** → title **Student Performance Insights**, and add 5 story points with these captions:
1. **1 Overview:** "81.6% pass. Attendance below 60% means only 21% pass."
2. **2 Performance Tracker:** "Computer Science +1.35 marks per semester; Mechanical −2.03."
3. **3 Segmentation:** "15% of records are At-Risk, with a 38% pass rate."
4. **4 Prediction:** "Logistic Regression catches 85% of students who fail."
5. **5 Student Detail:** "Drill into any flagged student."

## 6. Save and check

1. **Data → Student Performance → Extract Data → Extract** (repeat for each data source). This makes the packaged file self-contained.
2. **File → Save As → Tableau Packaged Workbook (*.twbx)** → `tableau/Student_Performance_Dashboard.twbx`.
3. Export images for the report: on each dashboard, **Dashboard → Export Image** → save into `tableau/`.
4. Close Tableau, reopen the `.twbx` and click through every dashboard.

**Final checks**
- [ ] Model Accuracy = **83.5%**, Recall (Fail) = **84.7%**, Pass Rate = **81.6%**, Students = **600** (no filters)
- [ ] Trend line slopes: Computer Science ≈ +1.35, Mechanical ≈ −2.03
- [ ] Department filter changes every chart on a dashboard
- [ ] Clicking a student in the watch list opens Student Detail for that student
