# Student Academic Performance Analysis

**Prepared:** 28 November 2026  ·  **Dataset:** `data/raw/student_performance.csv`
**Stack:** Python · NumPy · Pandas · Matplotlib

---

## 1. Executive summary

We analysed **960 subject-level records** covering
**240 students** across 4 subjects
(English, Computer Science, Mathematics, Physics).

| Metric | Value |
|---|---|
| Mean mark | 73.0 |
| Median mark | 74.4 |
| Standard deviation | 12.0 |
| Pass rate (mark ≥ 60) | 86.6% |
| Distinction rate (mark ≥ 90) | 6.6% |
| Students failing ≥ 1 subject | 72 |

**The headline finding:** the modifiable behaviours in this dataset move with marks far
more strongly than anything else measured. **study hours per week**
is the strongest correlate of marks (r = 0.64), and moving a
student from the lowest attendance band to the highest is associated with a
**21.6-mark** difference in the average mark
(60.5 → 82.1) and a rise in pass rate from
**56% to 100%**.

---

## 2. Data and cleaning

The raw CSV is deliberately imperfect — as real institutional extracts are. The pipeline
records every decision rather than silently repairing the file:

| Step | Detail |
|---|---|
| load | 970 rows x 11 columns read from CSV |
| profile missing values | 112 missing cells across 4 columns |
| drop duplicates | 10 duplicate records removed |
| standardise `gender` | 6 raw spellings ('FEMALE', 'Female', 'M', 'Male', 'female', 'male') collapsed to 2 categories; 16 rows relabelled |
| fix dtypes | numeric cast applied to attendance_pct, study_hours_per_week, sleep_hours, marks |
| null out-of-range values | 4 rows had impossible values in attendance_pct, study_hours_per_week, sleep_hours, marks |
| impute `marks` | 23 gaps filled with the subject median |
| impute `attendance_pct` | 47 gaps filled with the column median |
| impute `study_hours_per_week` | 37 gaps filled with the column median |
| impute `sleep_hours` | 18 gaps filled with the column median |
| derive columns | `grade`, `pass`, `attendance_band` added |
| result | 960 clean records x 13 columns |

Key decisions worth defending:

- **Duplicates removed on `(student_id, subject)`.** A student has one record per subject, so
  a second row is a re-entry, not a second sitting. Exact and near-duplicates were both removed.
- **Impossible values nulled, then imputed.** Attendance of 142% or −8% and a mark of 108 are
  data-entry errors; they were set to missing rather than clipped, because clipping to 100 would
  fabricate a top score that was never earned.
- **Marks imputed with the *subject* median, not the global median.** Physics runs harder than
  English, so a global median would systematically inflate missing Physics marks.
- **Median rather than mean imputation** for the continuous features, so the handful of extreme
  values cannot drag the fill value.
- **Text labels canonicalised** — `female`, `FEMALE`, `F`, `male ` (trailing space) all mapped to
  two clean categories, otherwise the same student group splits into five.

> **Limitation to state plainly:** imputation assumes missingness is random. If weak students are
> the ones who skipped attendance records, the imputed values slightly flatter the cohort. With
> ~1.0% of cells missing the effect is small, but the
> at-risk list should be confirmed against source records before any intervention.

---

## 3. Results

### 3.1 Grade distribution

| grade | count | pct |
|---|---|---|
| A | 63 | 6.60 |
| B | 228 | 23.80 |
| C | 301 | 31.40 |
| D | 239 | 24.90 |
| F | 129 | 13.40 |

![Grade distribution](figures/01_grade_distribution.png)

87% of subject records earn a passing grade (D or above).
The distribution is centred on a C, with a long tail of 129
failing records (13.4%) — the group that drives Section 5.

### 3.2 Performance by subject

| subject | n | mean | median | std | min | max | pass_rate_pct | cv_pct |
|---|---|---|---|---|---|---|---|---|
| English | 240 | 77.41 | 78.60 | 11.19 | 41.40 | 97.00 | 91.67 | 14.46 |
| Computer Science | 240 | 75.45 | 76.65 | 11.50 | 45.10 | 97.00 | 90.42 | 15.24 |
| Mathematics | 240 | 70.84 | 70.50 | 11.55 | 37.20 | 97.00 | 84.17 | 16.30 |
| Physics | 240 | 68.44 | 69.30 | 11.74 | 36.30 | 96.30 | 80.00 | 17.15 |

![Mean marks by subject](figures/02_subject_means.png)

**English** is the strongest subject (mean 77.4, pass rate
92%) and **Physics** the weakest
(mean 68.4, pass rate 80%) — a **9.0-mark gap**.
The widest relative spread is in **Physics**
(cv = 17.1%), meaning its students are the least uniform.

![Marks spread by subject](figures/08_subject_boxplot.png)

### 3.3 What actually drives marks

| factor | pearson_r | abs_r | r_squared_pct | strength |
|---|---|---|---|---|
| study_hours_per_week | 0.64 | 0.64 | 41.07 | moderate |
| attendance_pct | 0.57 | 0.57 | 32.36 | moderate |
| sleep_hours | 0.07 | 0.07 | 0.48 | negligible |
| part_time_job | -0.06 | 0.06 | 0.38 | negligible |

![Factor correlations](figures/06_factor_correlations.png)

Reading this honestly: **correlation is not causation, and these two drivers are correlated with
each other** — students who attend also tend to study. So neither coefficient should be read as an
independent causal effect. What the data does support is that the *behavioural* variables move with
marks while sleep duration and part-time work show almost no relationship in this cohort
(r = 0.07 and
-0.06).

### 3.4 Attendance is the clearest actionable lever

| attendance_band | students | records | mean_marks | pass_rate_pct |
|---|---|---|---|---|
| <60% | 32 | 123 | 60.49 | 56.10 |
| 60-75% | 88 | 333 | 69.66 | 82.00 |
| 75-85% | 102 | 323 | 76.22 | 95.40 |
| 85%+ | 47 | 181 | 82.08 | 100.00 |

![Attendance vs marks](figures/03_attendance_vs_marks.png)

![Attendance band performance](figures/05_attendance_band_performance.png)

A least-squares fit (NumPy `polyfit`) gives:

- Slope: **0.554 marks per percentage point** of attendance
  (≈ **5.5 marks per 10 pp**), R² = 0.32
- Study hours: **2.155 marks per extra weekly hour**, R² = 0.41

The step from the `<60%` band to the `85%+` band is worth **21.6 mean marks** and
**44 percentage points of pass rate**.
That is a far larger swing than any subject-level difference, which is why attendance recovery is
the recommendation that follows.

### 3.5 Study hours show diminishing returns

![Study hours vs marks](figures/04_study_hours_vs_marks.png)

The relationship is concave: the first several hours a week buy a lot, later hours buy much less.
This is why the intervention in Section 5 targets students under ~5 hours/week — that is where the
marginal return per hour is highest.

### 3.6 Subject × gender and semester trends

| subject | Female | Male |
|---|---|---|
| Computer Science | 76.74 | 74.18 |
| English | 77.04 | 77.77 |
| Mathematics | 71.21 | 70.47 |
| Physics | 69.24 | 67.68 |

![Subject by gender](figures/07_subject_gender_heatmap.png)

| semester | records | mean_marks | mean_attendance |
|---|---|---|---|
| 1 | 144 | 75.70 | 76.53 |
| 2 | 160 | 74.82 | 75.97 |
| 3 | 132 | 72.99 | 73.98 |
| 4 | 184 | 73.07 | 75.04 |
| 5 | 168 | 70.61 | 75.06 |
| 6 | 172 | 71.51 | 72.39 |

![Semester trend](figures/09_semester_trend.png)

Differences by gender are small (within a few marks in every subject) and should not be
over-interpreted given the sample size per cell. The semester series shows no collapse in
performance over time — marks and attendance stay in a narrow band.

### 3.7 Outliers (IQR rule)

Using NumPy quartiles with the 1.5 × IQR rule, **4** subject records fall outside the
expected range. These are worth a manual check rather than automatic deletion: a genuinely
exceptional mark and a data-entry error look identical to the algorithm.

---

## 4. Student-level summary

Per-student averages are exported to `reports/tables/student_summary.csv`, including each
student's best and weakest subject, a z-score against the cohort, and a position band
(Below / At / Above cohort level).

Top of the cohort (by average mark):

| student_id | name | average_marks | attendance_pct | study_hours_per_week | grade | best_subject |
|---|---|---|---|---|---|---|
| S1240 | Student 240 | 93.80 | 100.00 | 17.30 | A | Computer Science |
| S1030 | Student 030 | 93.32 | 89.88 | 13.30 | A | English |
| S1208 | Student 208 | 93.15 | 100.00 | 14.90 | A | Mathematics |
| S1161 | Student 161 | 90.42 | 93.00 | 15.80 | A | Computer Science |
| S1204 | Student 204 | 90.38 | 85.70 | 8.10 | A | English |

---

## 5. Students at risk and recommended actions

A rule-based screen flags students failing at least one subject (mark < 60), then
annotates the two modifiable behaviours. **72 students** qualify. Highest priority
(most subjects failed, then lowest average):

| ID | Name | Average | Attendance % | Study hrs/wk | Subjects failed | Failing |
|---|---|---|---|---|---|---|
| S1027 | Student 027 | 43.85 | 44.70 | 2.45 | 4 | Computer Science, English, Mathematics, Physics |
| S1034 | Student 034 | 44.62 | 48.25 | 0.50 | 4 | Computer Science, English, Mathematics, Physics |
| S1123 | Student 123 | 45.05 | 46.10 | 0.50 | 4 | Computer Science, English, Mathematics, Physics |
| S1203 | Student 203 | 45.15 | 63.00 | 0.80 | 4 | Computer Science, English, Mathematics, Physics |
| S1186 | Student 186 | 46.98 | 70.70 | 0.50 | 4 | Computer Science, English, Mathematics, Physics |
| S1085 | Student 085 | 49.80 | 72.50 | 3.50 | 2 | English, Physics |
| S1159 | Student 159 | 53.32 | 59.20 | 2.70 | 3 | Computer Science, Mathematics, Physics |
| S1074 | Student 074 | 53.45 | 56.60 | 0.50 | 2 | Computer Science, Mathematics |
| S1225 | Student 225 | 54.08 | 70.20 | 3.80 | 2 | Mathematics, Physics |
| S1026 | Student 026 | 54.35 | 68.60 | 2.50 | 2 | Mathematics, Physics |

The full list is in **`reports/at_risk_students.csv`**.

### Recommendations

1. 72 students are failing at least one subject (mark below 60). These are the priority list for mentor reviews.
2. 64 of the 72 attend below 75%. Attendance is one of the two strongest levers available, so an attendance-recovery plan belongs at the centre of the intervention.
3. 42 of the 72 study under 5 hours a week. Study hours correlate most strongly with marks, so weekly study-hour coaching is the single highest-leverage action.
4. Failures cluster in Physics (50 students) — a targeted revision block there covers the largest single group.

Additional, lower-priority actions:

5. **Review Physics delivery.** It has both the lowest mean and the
largest share of failures; a revision block there covers the biggest single group.
6. **Set an attendance alert at 75%.** The `<60%` band has a pass rate of only
56%, so early warning should fire well before that point.
7. **Confirm the at-risk list with pastoral staff** before contacting students — the
screen uses marks and attendance only, and cannot see circumstances outside the dataset.

---

## 6. Limitations

1. **Synthetic data.** This dataset was generated for the project, so the relationships are real but
   constructed. Every number here is reproducible from `src/make_dataset.py` with a fixed seed, but
   the conclusions are about *this* dataset, not about education in general.
2. **Correlated predictors.** Attendance and study hours are entangled; the analysis reports
   marginal correlations, not a multivariate causal model. A proper treatment would need
   regression with interaction terms, or panel data.
3. **No prior attainment.** Without a baseline (e.g. previous-semester marks), we cannot separate
   "this student is struggling" from "this student has always scored here".
4. **Imputation.** ~1.0% of cells were imputed; results
   should be re-run once the source gaps are filled.
5. **Pass mark is a convention.** `PASS_MARK = 60` lives in `cleaning.py`; change it and
   every downstream figure updates, which is the point of keeping it in one place.

---

## 7. Reproducing this analysis

```bash
git clone <your-repo-url>
cd student-performance-analyzer
pip install -r requirements.txt

python src/make_dataset.py   # regenerate the raw CSV (fixed seed)
python src/charts.py         # rebuild all 9 figures
python src/report.py         # rebuild this report + appendix tables
python -m pytest -q          # run the test suite
```

Project layout:

```
student-performance-analyzer/
├── data/raw/            raw CSV (with the deliberate quality problems)
├── data/clean/          cleaned CSV produced by the pipeline
├── src/                 make_dataset, cleaning, analysis, charts, report
├── notebooks/           exploratory notebook
├── reports/             REPORT.md / REPORT.html, figures, tables
└── tests/               pytest suite for the cleaning + analysis logic
```

---

*Report generated automatically by `src/report.py`. Figures and tables are rebuilt from the same
cleaned dataset, so the numbers in the prose always match the charts.*
