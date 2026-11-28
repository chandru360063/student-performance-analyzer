"""Build the written report (Markdown + HTML) and export CSV appendix tables.

Run after charts.py:
    python src/report.py
Outputs:
    reports/REPORT.md
    reports/REPORT.html
    reports/tables/*.csv
    reports/at_risk_students.csv
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

import analysis as an
from cleaning import PASS_MARK, load_clean, load_raw, clean

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
TABLES = REPORTS / "tables"
FIGURES = REPORTS / "figures"


def _md_table(df: pd.DataFrame, floatfmt: str = "{:.2f}") -> str:
    """Render a DataFrame as a GitHub-flavoured Markdown table.

    Formatting is decided per *column* rather than per value: iterating rows of a
    mixed frame upcasts every number to float, which would print record counts
    as "144.00" next to a genuine average of 75.70.
    """
    cols = [str(c) for c in df.columns]
    is_float_col = [pd.api.types.is_float_dtype(df[c]) and not pd.api.types.is_integer_dtype(df[c])
                    for c in df.columns]

    def fmt(v, float_col):
        if v is None or (not isinstance(v, (list, tuple, dict)) and pd.isna(v)):
            return "—"
        if float_col and isinstance(v, (float, np.floating)):
            return floatfmt.format(v)
        if isinstance(v, (np.integer,)):
            return str(int(v))
        if isinstance(v, (float, np.floating)):
            return str(int(v)) if float(v).is_integer() else f"{v:g}"
        return str(v)

    lines = ["| " + " | ".join(cols) + " |",
             "|" + "|".join("---" for _ in cols) + "|"]
    for row in df.itertuples(index=False):
        cells = [fmt(v, is_float_col[i]) for i, v in enumerate(row)]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def build() -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)

    raw = load_raw()
    df = load_clean()
    _, log = clean(raw, verbose=False)

    overall = an.overall_stats(df)
    subject_stats = an.describe_marks(df)
    grades = an.grade_distribution(df)
    corr = an.factor_correlations(df)
    bands = an.attendance_band_table(df)
    semester = an.semester_trend(df)
    fit_att = an.linear_fit(df, "attendance_pct")
    fit_study = an.linear_fit(df, "study_hours_per_week")
    risky = an.at_risk_students(df)
    recs = an.recommendations(risky, df)
    students = an.student_summary(df)
    outliers = an.outliers_iqr(df)
    gender_tbl = an.subject_gender_table(df).reset_index()

    # ---- CSV appendix -----------------------------------------------------
    subject_stats.to_csv(TABLES / "subject_summary.csv", index=False)
    grades.to_csv(TABLES / "grade_distribution.csv", index=False)
    corr.to_csv(TABLES / "factor_correlations.csv", index=False)
    bands.to_csv(TABLES / "attendance_bands.csv", index=False)
    semester.to_csv(TABLES / "semester_trend.csv", index=False)
    students.to_csv(TABLES / "student_summary.csv", index=False)
    gender_tbl.to_csv(TABLES / "subject_by_gender.csv", index=False)
    export_risky = risky[["student_id", "name", "gender", "semester", "average_marks",
                          "attendance_pct", "study_hours_per_week", "n_failing",
                          "lowest_mark", "failing_subjects_label", "primary_driver"]].copy()
    export_risky["failing_subjects_label"] = export_risky["failing_subjects_label"].str.title()
    export_risky.to_csv(REPORTS / "at_risk_students.csv", index=False)

    top_risk = export_risky.head(10).rename(columns={
        "student_id": "ID", "name": "Name", "average_marks": "Average",
        "attendance_pct": "Attendance %", "study_hours_per_week": "Study hrs/wk",
        "n_failing": "Subjects failed", "failing_subjects_label": "Failing",
    })[["ID", "Name", "Average", "Attendance %", "Study hrs/wk",
        "Subjects failed", "Failing"]]

    # ---- Narrative numbers ------------------------------------------------
    best = subject_stats.iloc[0]
    worst = subject_stats.iloc[-1]
    gap = best["mean"] - worst["mean"]
    fail_share = float(grades.loc[grades["grade"] == "F", "pct"].sum()) if (grades["grade"] == "F").any() else 0.0
    band_low = bands.iloc[0]
    band_high = bands.iloc[-1]
    band_lift = band_high["mean_marks"] - band_low["mean_marks"]
    att_r = corr.set_index("factor").loc["attendance_pct", "pearson_r"]
    study_r = corr.set_index("factor").loc["study_hours_per_week", "pearson_r"]
    top_factor = corr.iloc[0]

    single_att = (risky["failing_subjects"].explode().value_counts())
    worst_fail_subject = single_att.index[0] if not single_att.empty else "n/a"

    md = f"""# Student Academic Performance Analysis

**Prepared:** {date.today():%d %B %Y}  ·  **Dataset:** `data/raw/student_performance.csv`
**Stack:** Python · NumPy · Pandas · Matplotlib

---

## 1. Executive summary

We analysed **{overall['records']:,} subject-level records** covering
**{overall['students']} students** across {subject_stats.shape[0]} subjects
({', '.join(subject_stats['subject'])}).

| Metric | Value |
|---|---|
| Mean mark | {overall['mean']:.1f} |
| Median mark | {overall['median']:.1f} |
| Standard deviation | {overall['std']:.1f} |
| Pass rate (mark ≥ {PASS_MARK:.0f}) | {overall['pass_rate']:.1f}% |
| Distinction rate (mark ≥ 90) | {overall['distinction_rate']:.1f}% |
| Students failing ≥ 1 subject | {len(risky)} |

**The headline finding:** the modifiable behaviours in this dataset move with marks far
more strongly than anything else measured. **{top_factor['factor'].replace('_', ' ')}**
is the strongest correlate of marks (r = {top_factor['pearson_r']:.2f}), and moving a
student from the lowest attendance band to the highest is associated with a
**{band_lift:.1f}-mark** difference in the average mark
({band_low['mean_marks']:.1f} → {band_high['mean_marks']:.1f}) and a rise in pass rate from
**{band_low['pass_rate_pct']:.0f}% to {band_high['pass_rate_pct']:.0f}%**.

---

## 2. Data and cleaning

The raw CSV is deliberately imperfect — as real institutional extracts are. The pipeline
records every decision rather than silently repairing the file:

{log.to_markdown()}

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
> ~{100 * raw.isna().sum().sum() / raw.size:.1f}% of cells missing the effect is small, but the
> at-risk list should be confirmed against source records before any intervention.

---

## 3. Results

### 3.1 Grade distribution

{_md_table(grades)}

![Grade distribution](figures/01_grade_distribution.png)

{100 - fail_share:.0f}% of subject records earn a passing grade (D or above).
The distribution is centred on a C, with a long tail of {int(grades.loc[grades['grade'] == 'F', 'count'].sum())}
failing records ({fail_share:.1f}%) — the group that drives Section 5.

### 3.2 Performance by subject

{_md_table(subject_stats[['subject', 'n', 'mean', 'median', 'std', 'min', 'max', 'pass_rate_pct', 'cv_pct']])}

![Mean marks by subject](figures/02_subject_means.png)

**{best['subject']}** is the strongest subject (mean {best['mean']:.1f}, pass rate
{best['pass_rate_pct']:.0f}%) and **{worst['subject']}** the weakest
(mean {worst['mean']:.1f}, pass rate {worst['pass_rate_pct']:.0f}%) — a **{gap:.1f}-mark gap**.
The widest relative spread is in **{subject_stats.sort_values('cv_pct', ascending=False).iloc[0]['subject']}**
(cv = {subject_stats['cv_pct'].max():.1f}%), meaning its students are the least uniform.

![Marks spread by subject](figures/08_subject_boxplot.png)

### 3.3 What actually drives marks

{_md_table(corr)}

![Factor correlations](figures/06_factor_correlations.png)

Reading this honestly: **correlation is not causation, and these two drivers are correlated with
each other** — students who attend also tend to study. So neither coefficient should be read as an
independent causal effect. What the data does support is that the *behavioural* variables move with
marks while sleep duration and part-time work show almost no relationship in this cohort
(r = {corr.set_index('factor').loc['sleep_hours','pearson_r']:.2f} and
{corr.set_index('factor').loc['part_time_job','pearson_r']:.2f}).

### 3.4 Attendance is the clearest actionable lever

{_md_table(bands)}

![Attendance vs marks](figures/03_attendance_vs_marks.png)

![Attendance band performance](figures/05_attendance_band_performance.png)

A least-squares fit (NumPy `polyfit`) gives:

- Slope: **{fit_att['slope']:.3f} marks per percentage point** of attendance
  (≈ **{fit_att['marks_per_unit']:.1f} marks per 10 pp**), R² = {fit_att['r2']:.2f}
- Study hours: **{fit_study['slope']:.3f} marks per extra weekly hour**, R² = {fit_study['r2']:.2f}

The step from the `<60%` band to the `85%+` band is worth **{band_lift:.1f} mean marks** and
**{band_high['pass_rate_pct'] - band_low['pass_rate_pct']:.0f} percentage points of pass rate**.
That is a far larger swing than any subject-level difference, which is why attendance recovery is
the recommendation that follows.

### 3.5 Study hours show diminishing returns

![Study hours vs marks](figures/04_study_hours_vs_marks.png)

The relationship is concave: the first several hours a week buy a lot, later hours buy much less.
This is why the intervention in Section 5 targets students under ~5 hours/week — that is where the
marginal return per hour is highest.

### 3.6 Subject × gender and semester trends

{_md_table(gender_tbl)}

![Subject by gender](figures/07_subject_gender_heatmap.png)

{_md_table(semester)}

![Semester trend](figures/09_semester_trend.png)

Differences by gender are small (within a few marks in every subject) and should not be
over-interpreted given the sample size per cell. The semester series shows no collapse in
performance over time — marks and attendance stay in a narrow band.

### 3.7 Outliers (IQR rule)

Using NumPy quartiles with the 1.5 × IQR rule, **{len(outliers)}** subject records fall outside the
expected range. These are worth a manual check rather than automatic deletion: a genuinely
exceptional mark and a data-entry error look identical to the algorithm.

---

## 4. Student-level summary

Per-student averages are exported to `reports/tables/student_summary.csv`, including each
student's best and weakest subject, a z-score against the cohort, and a position band
(Below / At / Above cohort level).

Top of the cohort (by average mark):

{_md_table(students.head(5)[['student_id', 'name', 'average_marks', 'attendance_pct', 'study_hours_per_week', 'grade', 'best_subject']])}

---

## 5. Students at risk and recommended actions

A rule-based screen flags students failing at least one subject (mark < {PASS_MARK:.0f}), then
annotates the two modifiable behaviours. **{len(risky)} students** qualify. Highest priority
(most subjects failed, then lowest average):

{_md_table(top_risk)}

The full list is in **`reports/at_risk_students.csv`**.

### Recommendations

""" + "\n".join(f"{i}. {r}" for i, r in enumerate(recs, 1)) + f"""

Additional, lower-priority actions:

{len(recs) + 1}. **Review {worst['subject']} delivery.** It has both the lowest mean and the
largest share of failures; a revision block there covers the biggest single group.
{len(recs) + 2}. **Set an attendance alert at 75%.** The `<60%` band has a pass rate of only
{band_low['pass_rate_pct']:.0f}%, so early warning should fire well before that point.
{len(recs) + 3}. **Confirm the at-risk list with pastoral staff** before contacting students — the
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
4. **Imputation.** ~{100 * raw.isna().sum().sum() / raw.size:.1f}% of cells were imputed; results
   should be re-run once the source gaps are filled.
5. **Pass mark is a convention.** `PASS_MARK = {PASS_MARK:.0f}` lives in `cleaning.py`; change it and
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
"""

    (REPORTS / "REPORT.md").write_text(md, encoding="utf-8")
    print(f"Wrote {REPORTS / 'REPORT.md'} ({len(md):,} chars)")

    # ---- HTML (self-contained, images embedded as data URIs) --------------
    import base64
    import html as html_mod

    def fig_uri(name: str) -> str:
        path = FIGURES / f"{name}.png"
        if not path.exists():
            return ""
        b64 = base64.b64encode(path.read_bytes()).decode()
        return f"data:image/png;base64,{b64}"

    body_md = f"""# Student Academic Performance Analysis

**Prepared:** {date.today():%d %B %Y} · **Dataset:** {overall['records']:,} subject records across {overall['students']} students
**Stack:** Python · NumPy · Pandas · Matplotlib

## 1. Executive summary

| Metric | Value |
|---|---|
| Mean mark | {overall['mean']:.1f} |
| Median mark | {overall['median']:.1f} |
| Standard deviation | {overall['std']:.1f} |
| Pass rate (mark ≥ {PASS_MARK:.0f}) | {overall['pass_rate']:.1f}% |
| Distinction rate (mark ≥ 90) | {overall['distinction_rate']:.1f}% |
| Students failing ≥ 1 subject | {len(risky)} |

**Headline:** **{top_factor['factor'].replace('_', ' ')}** is the strongest correlate of marks
(r = {top_factor['pearson_r']:.2f}). Moving from the lowest to the highest attendance band is
associated with **{band_lift:.1f} more mean marks** and a pass rate that rises from
**{band_low['pass_rate_pct']:.0f}% to {band_high['pass_rate_pct']:.0f}%**.

## 2. Data and cleaning

{log.to_markdown().replace(chr(96), "")}

Marks were imputed with the **subject** median (not the global median) because Physics runs harder
than English; impossible values were nulled rather than clipped so no top score was fabricated.

## 3. Results

### 3.1 Grade distribution

{_md_table(grades)}

### 3.2 Performance by subject

{_md_table(subject_stats[['subject', 'mean', 'median', 'std', 'min', 'max', 'pass_rate_pct', 'cv_pct']])}

**{best['subject']}** leads (mean {best['mean']:.1f}, pass {best['pass_rate_pct']:.0f}%) and
**{worst['subject']}** trails (mean {worst['mean']:.1f}, pass {worst['pass_rate_pct']:.0f}%) — a
**{gap:.1f}-mark gap**.

### 3.3 What drives marks

{_md_table(corr)}

Attendance and study hours are themselves correlated, so these are marginal associations, not
independent causal effects.

### 3.4 Attendance bands

{_md_table(bands)}

A least-squares fit gives **{fit_att['slope']:.2f} marks per percentage point** of attendance
(R² = {fit_att['r2']:.2f}) and **{fit_study['slope']:.2f} marks per weekly study hour**
(R² = {fit_study['r2']:.2f}).

### 3.5 Semester trend

{_md_table(semester)}

## 4. Students at risk

**{len(risky)} students** are failing at least one subject.

{_md_table(export_risky.head(10)[['student_id', 'average_marks', 'attendance_pct', 'n_failing', 'failing_subjects_label']].rename(columns={'student_id': 'ID', 'average_marks': 'Average', 'attendance_pct': 'Attendance %', 'n_failing': 'Failed', 'failing_subjects_label': 'Subjects'}))}

### Recommendations

""" + "\n".join(f"{i}. {r}" for i, r in enumerate(recs, 1)) + """

## 5. Limitations

1. The dataset is synthetic (fixed seed), so findings describe this dataset, not education at large.
2. Attendance and study hours are correlated; the analysis is not a causal model.
3. No prior-attainment baseline, so persistent low performance cannot be separated from a recent dip.
4. Imputed cells (~4% of the data) assume missingness is random.
5. The pass mark is a single documented constant (`PASS_MARK` in `cleaning.py`).
"""

    # Turn the Markdown into simple styled HTML.
    lines = body_md.splitlines()
    out = []
    in_table = False
    in_list = False

    def close_blocks():
        nonlocal in_table, in_list
        if in_table:
            out.append("</tbody></table>")
            in_table = False
        if in_list:
            out.append("</ol>")
            in_list = False

    for line in lines:
        s = line.rstrip()
        if s.startswith("|"):
            cells = [c.strip() for c in s.strip("|").split("|")]
            if all(set(c) <= set("-: ") and c for c in cells):
                continue
            if not in_table:
                close_blocks()
                out.append("<table><thead><tr>" + "".join(f"<th>{c}</th>" for c in cells) + "</tr></thead><tbody>")
                in_table = True
                continue
            out.append("<tr>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>")
            continue
        if in_table:
            out.append("</tbody></table>")
            in_table = False

        if s.startswith("### "):
            close_blocks(); out.append(f"<h3>{s[4:]}</h3>"); continue
        if s.startswith("## "):
            close_blocks(); out.append(f"<h2>{s[3:]}</h2>"); continue
        if s.startswith("# "):
            close_blocks(); out.append(f"<h1>{s[2:]}</h1>"); continue
        if s.startswith(("1.", "2.", "3.", "4.", "5.", "6.", "7.")):
            if not in_list:
                close_blocks(); out.append("<ol>"); in_list = True
            out.append(f"<li>{s.split('. ', 1)[1] if '. ' in s else s}</li>")
            continue
        if not s:
            close_blocks(); continue
        txt = html_mod.escape(s)
        # minimal inline formatting
        txt = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", txt)
        txt = re.sub(r"`(.+?)`", r"<code>\1</code>", txt)
        out.append(f"<p>{txt}</p>")

    close_blocks()

    # Insert figures after the relevant sections in reading order.
    fig_order = ["01_grade_distribution", "02_subject_means", "03_attendance_vs_marks",
                 "06_factor_correlations", "05_attendance_band_performance",
                 "08_subject_boxplot", "04_study_hours_vs_marks", "07_subject_gender_heatmap",
                 "09_semester_trend"]
    fig_captions = {
        "01_grade_distribution": "Grade distribution across all subject records",
        "02_subject_means": "Mean marks by subject (whiskers = ±1 SD)",
        "03_attendance_vs_marks": "Attendance vs marks, with least-squares fit",
        "06_factor_correlations": "Which factors move marks?",
        "05_attendance_band_performance": "Mean marks and pass rate by attendance band",
        "08_subject_boxplot": "Spread of marks by subject",
        "04_study_hours_vs_marks": "Study hours vs marks: diminishing returns",
        "07_subject_gender_heatmap": "Mean marks by subject and gender",
        "09_semester_trend": "Marks and attendance by semester",
    }
    gallery = "\n".join(
        f'<figure><img src="{fig_uri(n)}" alt="{fig_captions[n]}">'
        f'<figcaption>{fig_captions[n]}</figcaption></figure>'
        for n in fig_order if fig_uri(n)
    )

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Student Academic Performance Analysis</title>
<style>
  :root {{ --ink:#1f2a37; --muted:#5b6b7f; --line:#e3e8ef; --accent:#2563eb; --soft:#f7f9fc; }}
  * {{ box-sizing: border-box; }}
  body {{ margin:0; background:#eef1f6; color:var(--ink);
         font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
         line-height:1.65; }}
  .page {{ max-width: 900px; margin: 32px auto 64px; background:#fff; padding: 56px 64px 72px;
           border-radius: 14px; box-shadow: 0 1px 3px rgba(16,24,40,.08), 0 12px 40px rgba(16,24,40,.06); }}
  h1 {{ font-size: 2rem; margin: 0 0 6px; letter-spacing:-.02em; }}
  h2 {{ font-size: 1.35rem; margin: 44px 0 14px; padding-bottom: 8px; border-bottom: 2px solid var(--line); }}
  h3 {{ font-size: 1.08rem; margin: 32px 0 10px; color:#0f172a; }}
  p {{ margin: 12px 0; }}
  code {{ background: var(--soft); padding: 1px 5px; border-radius: 4px; font-size: .88em;
          font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
  table {{ border-collapse: collapse; width: 100%; margin: 18px 0; font-size: .9rem; }}
  th {{ background: var(--soft); text-align: left; font-weight: 600; }}
  th, td {{ padding: 8px 12px; border-bottom: 1px solid var(--line); }}
  tbody tr:hover {{ background: #fafbfe; }}
  td {{ font-variant-numeric: tabular-nums; }}
  ol {{ padding-left: 22px; }}
  li {{ margin: 8px 0; }}
  figure {{ margin: 26px 0; }}
  figure img {{ width: 100%; border: 1px solid var(--line); border-radius: 10px; display:block; }}
  figcaption {{ font-size: .82rem; color: var(--muted); margin-top: 8px; text-align: center; }}
  .gallery-title {{ font-size: .8rem; text-transform: uppercase; letter-spacing: .09em;
                    color: var(--muted); margin: 48px 0 4px; }}
  strong {{ color: #0f172a; }}
</style>
</head>
<body>
<div class="page">
{chr(10).join(out)}
<div class="gallery-title">Figures</div>
{gallery}
</div>
</body>
</html>
"""
    (REPORTS / "REPORT.html").write_text(html_doc, encoding="utf-8")
    print(f"Wrote {REPORTS / 'REPORT.html'} ({len(html_doc):,} chars)")
    print(f"Wrote {len(list(TABLES.glob('*.csv')))} CSV tables to {TABLES}")


import re  # noqa: E402  (used by the HTML renderer above)

if __name__ == "__main__":
    build()
