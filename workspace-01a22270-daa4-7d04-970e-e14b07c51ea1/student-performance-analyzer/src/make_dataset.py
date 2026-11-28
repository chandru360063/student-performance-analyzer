"""Generate a realistic (and deliberately messy) student performance dataset.

The dataset is synthetic but built with structure on purpose, so the analysis
has something genuine to discover:

  * attendance and study hours really do drive marks (with diminishing returns)
  * a weak "sleep" effect and a small "part-time job" penalty
  * a handful of missing values, duplicate rows, out-of-range marks and
    inconsistent text labels -- i.e. the usual data-cleaning work

Run:  python src/make_dataset.py
Out:  data/raw/student_performance.csv
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
N_STUDENTS = 240
SUBJECTS = ["Mathematics", "Physics", "Computer_Science", "English"]
GRADES = ["A", "B", "C", "D", "F"]

ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "data" / "raw" / "student_performance.csv"


def _grade_for(mark: float) -> str:
    if mark >= 90:
        return "A"
    if mark >= 80:
        return "B"
    if mark >= 70:
        return "C"
    if mark >= 60:
        return "D"
    return "F"


def _score(rng: np.random.Generator, base: float, attendance: np.ndarray,
           study: np.ndarray, sleep: np.ndarray, job: np.ndarray,
           ability: np.ndarray) -> np.ndarray:
    """Marks = ability + attendance effect + log study effect + noise."""
    raw = (
        base
        + 24.0 * ability
        + 22.0 * (attendance - 0.80)          # attendance is the strongest lever
        + 5.5 * np.log1p(study)               # diminishing returns on study hours
        + 1.0 * (sleep - 7.0)                 # mild sleep effect
        - 3.5 * job                           # part-time job penalty
        + rng.normal(0, 6.5, size=len(ability))
    )
    return np.clip(raw, 8, 97)


def build(n: int = N_STUDENTS, seed: int = SEED, messy: bool = True) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    student_ids = [f"S{1000 + i}" for i in range(1, n + 1)]
    names = [f"Student {i:03d}" for i in range(1, n + 1)]

    gender = rng.choice(["Female", "Male"], size=n, p=[0.48, 0.52])
    semester = rng.choice([1, 2, 3, 4, 5, 6], size=n)

    # Ability is the latent trait that drives both study habits and marks.
    # The distribution is a mixture: most students cluster mid-to-high, but a
    # ~12% tail struggles with attendance and workload -- which is what makes
    # the at-risk screening in this project meaningful rather than decorative.
    ability = np.clip(rng.normal(0.55, 0.16, size=n), 0.05, 0.99)
    struggling = rng.random(n) < 0.12
    ability[struggling] = np.clip(rng.normal(0.22, 0.10, size=struggling.sum()), 0.02, 0.45)

    attendance = np.clip(0.55 + 0.40 * ability + rng.normal(0, 0.10, size=n), 0.25, 1.0)
    study = np.clip(1.0 + 14.0 * ability + rng.normal(0, 2.2, size=n), 0.5, 30.0)
    sleep = np.clip(rng.normal(7.0, 1.1, size=n), 4.0, 10.0)
    job = (rng.random(n) < 0.22).astype(int)

    rows = []
    for k, (subj, base) in enumerate(zip(SUBJECTS, [50.0, 48.0, 55.0, 57.0])):
        # A student who struggles tends to struggle across the board, but the
        # subject-to-subject wobble keeps the per-subject analysis interesting.
        subject_offset = rng.normal(0, 3.2, size=n)
        if k > 0:  # one subject is genuinely harder relative to the rest
            subject_offset = subject_offset - 1.5
        marks = _score(rng, base, attendance, study, sleep, job, ability) + subject_offset
        marks = np.clip(marks, 8, 97)
        for i in range(n):
            rows.append({
                "student_id": student_ids[i],
                "name": names[i],
                "gender": gender[i],
                "semester": int(semester[i]),
                "subject": subj,
                "attendance_pct": round(float(attendance[i]) * 100, 1),
                "study_hours_per_week": round(float(study[i]), 1),
                "sleep_hours": round(float(sleep[i]), 1),
                "part_time_job": int(job[i]),
                "marks": round(float(marks[i]), 1),
                "grade": _grade_for(marks[i]),
            })

    df = pd.DataFrame(rows)

    if messy:
        df = _inject_messiness(df, rng)
    return df


def _inject_messiness(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Add the data-quality problems a real submission would have to handle."""
    df = df.copy()
    n = len(df)

    # 1. Missing values in three different columns (different missingness rates)
    for col, frac in [("attendance_pct", 0.045), ("study_hours_per_week", 0.035),
                      ("marks", 0.02), ("sleep_hours", 0.015)]:
        idx = rng.choice(n, size=int(n * frac), replace=False)
        df.loc[idx, col] = np.nan

    # 2. Duplicate records -- exact copies plus near-duplicates
    dup_idx = rng.choice(n, size=10, replace=False)
    exact = df.loc[dup_idx[:5]]
    near = df.loc[dup_idx[5:]].copy()
    near["marks"] = (near["marks"] + rng.normal(0, 0.4, size=len(near))).round(1)
    df = pd.concat([df, exact, near], ignore_index=True)

    # 3. Impossible values -- data-entry errors
    bad = rng.choice(len(df), size=4, replace=False)
    df.loc[bad[:2], "attendance_pct"] = [142.0, -8.0]
    df.loc[bad[2], "marks"] = 108.0
    df.loc[bad[3], "study_hours_per_week"] = 96.0

    # 4. Inconsistent text labels
    text_fix = rng.choice(len(df), size=18, replace=False)
    labels = ["female", "FEMALE", "M", "male ", "Female "]
    df.loc[text_fix, "gender"] = rng.choice(labels, size=len(text_fix))

    return df.sample(frac=1.0, random_state=SEED).reset_index(drop=True)


if __name__ == "__main__":
    RAW_CSV.parent.mkdir(parents=True, exist_ok=True)
    frame = build()
    frame.to_csv(RAW_CSV, index=False)
    print(f"Wrote {len(frame):,} rows x {frame.shape[1]} columns -> {RAW_CSV}")
    print(frame.isna().sum().to_string())
