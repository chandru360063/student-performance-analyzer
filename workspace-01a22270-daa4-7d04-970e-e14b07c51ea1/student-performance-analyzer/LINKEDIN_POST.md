# LinkedIn post + submission notes

Two versions of the post. Pick one, swap in your repo link, and attach 2–4 figures
(`reports/figures/`). The carousel order that reads best is 01 → 03 → 05 → 06.

---

## Option A — story-led (recommended, ~1,250 characters)

I analysed 960 student subject records with Python to answer one question: what actually moves a
student's marks?

The answer surprised me. It wasn't the subject, the semester, or how much sleep they got.

It was attendance.

| Attendance | Mean mark | Pass rate |
|---|---|---|
| Below 60% | 60.5 | 56% |
| 60–75% | 69.7 | 82% |
| 75–85% | 76.2 | 95% |
| 85%+ | 82.1 | 100% |

Moving from the lowest band to the highest is worth ~22 marks and takes the pass rate from 56% to
100% — a wider gap than any subject difference in the dataset.

Study hours showed the same signal, but with clear diminishing returns. Sleep and part-time work
were essentially flat.

The part I spent the most time on wasn't the charts — it was the cleaning. The raw export had
duplicate rows, an attendance value of 142%, a mark of 108, and gender split across five spellings
of two categories. Each one silently corrupts a percentage if you don't catch it.

Stack: NumPy · Pandas · Matplotlib. 9 figures, 22 tests, and a pipeline that rebuilds every number
from the raw CSV.

Repo: <link>

One caveat I've kept front and centre: the dataset is synthetic, and correlation isn't causation —
attendance and study hours are entangled. The finding is about this dataset, not about education
at large. I'd rather state that than overclaim.

#Python #DataAnalytics #Pandas #NumPy #Matplotlib #DataScience #StudentSuccess

---

## Option B — short and sharp (~600 characters)

960 student records. One question: what drives marks?

Attendance: r = 0.57. Study hours: r = 0.64. Sleep: r = 0.07. Part-time job: r = −0.06.

Students attending under 60% pass 56% of the time. Students above 85% pass 100% of the time.
That's a ~22-mark swing — bigger than any subject gap in the data.

Most of the work was cleaning: duplicate rows, impossible values (142% attendance), and one cohort
split across five spellings of two genders.

NumPy · Pandas · Matplotlib · 22 tests · fully reproducible pipeline.

Repo: <link>

#Python #DataScience #Pandas #Matplotlib

---

## Submission checklist

- [ ] Push the repo to GitHub (public), confirm `reports/REPORT.html` renders on GitHub Pages or is
      viewable after cloning.
- [ ] Verify the raw CSV is committed and `data/clean/` is gitignored (it's a build artefact).
- [ ] Run `python run_all.py` once on a clean clone before submitting — proves reproducibility.
- [ ] Attach 3–4 figures to the LinkedIn post (01, 03, 05, 06 read best as a carousel).
- [ ] Replace `<link>` with the actual repo URL.
- [ ] Paste both links (GitHub repo + LinkedIn post) into the dashboard.

---

## Things you can say if asked in a viva / review

**"Why median imputation?"**
Because the columns have extreme values (96 study hours/week, 142% attendance). A mean would be
dragged by them; the median is robust to that.

**"Why impute marks by subject instead of overall?"**
Physics averages ~9 marks lower than English here. A global median would push missing Physics marks
up and flatten a real difference.

**"Why not just delete rows with bad values?"**
Only 4 records had impossible values; deleting them loses the rest of those students' valid data.
Nulling and imputing keeps the row usable while discarding only the corrupt cell.

**"Why is your R² only 0.32?"**
Because marks aren't only a function of attendance. Teaching quality, prior attainment and
assessment difficulty aren't in the dataset. A moderate R² is the honest result, and the residual
scatter is visible in the scatter plot rather than hidden.

**"What would you do with the real data?"**
Get a prior-semester baseline so I could measure *change* rather than level, and run a regression
with attendance, study hours and prior attainment together to separate their effects.
