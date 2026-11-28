# Student Academic Performance Analysis

A Python data-analysis project that takes a messy student-marks dataset, cleans it, and answers
one question honestly: **what actually moves a student's marks?**

Built with **NumPy, Pandas and Matplotlib** — no ML, no black boxes. Every number in the report
is reproducible from the raw CSV with a fixed seed.

---

## The headline finding

| Attendance band | Mean mark | Pass rate |
|---|---|---|
| < 60% | 60.5 | 56% |
| 60–75% | 69.7 | 82% |
| 75–85% | 76.2 | 95% |
| 85%+ | 82.1 | 100% |

Moving from the lowest to the highest attendance band is associated with **~22 more marks** and a
pass rate that goes from **56% to 100%** — a bigger swing than any subject-level difference in the
dataset. Study hours show the same signal but with clear **diminishing returns**.

Along the way the analysis flags **72 students failing at least one subject** and turns that into
a ranked, annotated at-risk list (`reports/at_risk_students.csv`) with concrete interventions.

---

## Quick start

```bash
git clone <your-repo-url>
cd student-performance-analyzer
pip install -r requirements.txt

python run_all.py        # regenerate data -> clean -> charts -> report -> tests
```

Then open **`reports/REPORT.html`** for the full illustrated report.

Individual steps:

```bash
python src/make_dataset.py   # rebuild the raw CSV (seeded, reproducible)
python src/charts.py         # rebuild all 9 figures
python src/report.py         # rebuild REPORT.md / REPORT.html + CSV tables
python -m pytest -q          # 22 tests
jupyter notebook notebooks/student_performance_analysis.ipynb
```

---

## Project layout

```
student-performance-analyzer/
├── data/
│   ├── raw/student_performance.csv     committed, deliberately messy
│   └── clean/                          build artefact (gitignored)
├── src/
│   ├── make_dataset.py   seeded generator for the raw data
│   ├── cleaning.py       load + clean + CleaningLog
│   ├── analysis.py       NumPy/Pandas statistics, risk screening
│   ├── charts.py         9 Matplotlib figures
│   └── report.py         Markdown + self-contained HTML report
├── notebooks/
│   └── student_performance_analysis.ipynb    executed, with outputs
├── reports/
│   ├── REPORT.md / REPORT.html
│   ├── at_risk_students.csv
│   ├── figures/          9 PNGs at 150 dpi
│   └── tables/           CSV exports of every table in the report
├── tests/test_pipeline.py
├── run_all.py
└── requirements.txt
```

---

## What the data-cleaning actually catches

The raw file is seeded with the problems a real institutional export contains, and the pipeline
logs every decision instead of silently repairing things:

| Problem | Example | Handling |
|---|---|---|
| Duplicate records | same student + subject twice | dropped |
| Impossible values | attendance of **142%**, mark of **108** | nulled, then imputed — *not* clipped |
| Missing values | ~4% of cells | median imputation, **within subject** for marks |
| Inconsistent labels | `Female`, `female`, `FEMALE`, `F`, `male ` | canonicalised to two categories |
| Type drift | numeric columns read as text | explicit coercion |

Two decisions worth calling out:

- **Impossible values are nulled, not clipped.** Clipping a mark of 108 down to 100 would invent a
  perfect score that was never earned — and quietly bias the top of the distribution.
- **Marks are imputed with the *subject* median, not the global median.** Physics runs ~9 marks
  harder than English here, so a global median would systematically inflate missing Physics marks.

---

## Analysis highlights

1. **Descriptive stats per subject** — mean, median, SD, quartiles, pass rate and coefficient of
   variation, computed with NumPy rather than `.describe()` so the extra measures are explicit.
2. **Driver correlations** — attendance (r ≈ 0.57) and study hours (r ≈ 0.64) dominate; sleep
   (r ≈ 0.07) and part-time work (r ≈ −0.06) are flat in this cohort.
3. **Least-squares fit** via `np.polyfit` — attendance is worth ≈ 0.55 marks per percentage point,
   R² ≈ 0.32.
4. **Attendance-band segmentation** — the actionable framing of the same finding.
5. **IQR outlier detection** — flags unusual records for manual review rather than auto-deleting.
6. **Per-student summary** — best/weakest subject, z-score against the cohort, position band.
7. **Rule-based at-risk screening** with plain-language recommendations driven by whichever factor
   the data actually ranks highest.

---

## Nine figures

Grade distribution · Subject means with SD whiskers · Attendance vs marks with fit and 75%
threshold · Study hours with diminishing returns · Attendance-band bars with pass-rate overlay ·
Driver correlations · Subject × gender heatmap · Subject box plots · Semester trend.

---

## Honest limitations

1. **The dataset is synthetic** (`src/make_dataset.py`, fixed seed). The structure is realistic and
   the findings are true *of this dataset* — they are not claims about education in general.
2. **Correlation is not causation.** Attendance and study hours are correlated with each other, so
   the reported coefficients are marginal associations, not independent causal effects.
3. **No prior-attainment baseline**, so a persistently weak student can't be distinguished from one
   having a bad term.
4. **Imputation assumes missingness is random.** If weak students are the ones with missing
   attendance records, the cohort looks slightly better than it is.
5. **The pass mark is a convention.** It lives in one constant (`cleaning.PASS_MARK`), so changing
   it updates every downstream figure at once — which is the point.

---

## Engineering notes

- **Single source of truth for thresholds.** Grade bands and the pass mark are defined once in
  `cleaning.py`; charts, analysis and report all import them, so the prose can never disagree with
  the figures.
- **The clean CSV is a cache with staleness detection.** `load_clean()` rebuilds whenever the raw
  CSV is newer — an early version of this project silently produced charts from stale data, which
  is exactly the bug that makes a "reproducible" pipeline lie.
- **Category ordering is restored on load.** Reading the clean CSV back turned attendance bands into
  plain strings that sorted alphabetically, which quietly *reversed* the lowest-vs-highest
  comparison in the report. `load_clean()` re-applies the ordered categories.
- **22 pytest tests** target the bugs that corrupt results without crashing: wrong grade boundaries,
  inverted category order, duplicates surviving, out-of-range values being clipped instead of
  nulled, and an all-missing subject surviving imputation.

---

## License

MIT — free to adapt for coursework or teaching.
