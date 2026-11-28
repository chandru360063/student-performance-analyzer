"""Analysis layer: NumPy for the maths, Pandas for the shape of it.

Every function takes a cleaned DataFrame and returns plain data structures that
the charting module and the report builder can both consume.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from cleaning import PASS_MARK

SUBJECT_COL = "subject"
MARK_COL = "marks"


# --------------------------------------------------------------------------
# Descriptive statistics
# --------------------------------------------------------------------------
def describe_marks(df: pd.DataFrame) -> pd.DataFrame:
    """Per-subject summary using NumPy aggregates, not just .describe()."""
    rows = []
    for subject, group in df.groupby(SUBJECT_COL, observed=True):
        marks = group[MARK_COL].to_numpy(dtype=float)
        marks = marks[~np.isnan(marks)]
        if marks.size == 0:
            continue
        rows.append({
            "subject": subject,
            "n": marks.size,
            "mean": marks.mean(),
            "median": float(np.median(marks)),
            "std": marks.std(ddof=1) if marks.size > 1 else 0.0,
            "min": marks.min(),
            "q1": float(np.percentile(marks, 25)),
            "q3": float(np.percentile(marks, 75)),
            "p90": float(np.percentile(marks, 90)),
            "max": marks.max(),
            "pass_rate_pct": 100.0 * np.mean(marks >= PASS_MARK),
        })
    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values("mean", ascending=False).reset_index(drop=True)
        # Coefficient of variation: which subject spreads students out most?
        out["cv_pct"] = 100.0 * out["std"] / out["mean"]
    return out.round(2)


def overall_stats(df: pd.DataFrame) -> dict:
    marks = df[MARK_COL].to_numpy(dtype=float)
    return {
        "students": int(df["student_id"].nunique()),
        "records": int(len(df)),
        "mean": float(marks.mean()),
        "median": float(np.median(marks)),
        "std": float(marks.std(ddof=1)),
        "pass_rate": float(100.0 * np.mean(marks >= PASS_MARK)),
        "distinction_rate": float(100.0 * np.mean(marks >= 90)),
        "at_risk": int(np.sum(marks < PASS_MARK)),
    }


def student_summary(df: pd.DataFrame) -> pd.DataFrame:
    """One row per student: average marks, best/worst subject, grade, flags."""
    df = df[df[MARK_COL].notna()]
    if df.empty:
        return pd.DataFrame(columns=["student_id", "name", "gender", "semester",
                                     "average_marks", "grade", "pass_all"])

    agg = (
        df.groupby(["student_id", "name", "gender", "semester"], observed=True)
          .agg(
              average_marks=(MARK_COL, "mean"),
              subjects_taken=(MARK_COL, "size"),
              attendance_pct=("attendance_pct", "mean"),
              study_hours_per_week=("study_hours_per_week", "mean"),
              sleep_hours=("sleep_hours", "mean"),
              lowest_subject_mark=(MARK_COL, "min"),
          )
          .reset_index()
    )

    best = df.loc[df.groupby("student_id", observed=True)[MARK_COL].idxmax(),
                  ["student_id", SUBJECT_COL]].rename(columns={SUBJECT_COL: "best_subject"})
    worst = df.loc[df.groupby("student_id", observed=True)[MARK_COL].idxmin(),
                   ["student_id", SUBJECT_COL]].rename(columns={SUBJECT_COL: "weakest_subject"})

    agg = agg.merge(best, on="student_id", how="left").merge(worst, on="student_id", how="left")
    agg["average_marks"] = agg["average_marks"].round(2)
    agg["grade"] = agg["average_marks"].apply(grade_letter)
    agg["pass_all"] = agg["lowest_subject_mark"] >= PASS_MARK

    # z-score of each student against the cohort (NumPy, then z-scores -> bands)
    z = (agg["average_marks"] - agg["average_marks"].mean()) / agg["average_marks"].std(ddof=1)
    agg["z_score"] = z.round(2)
    agg["cohort_position"] = pd.cut(
        z, bins=[-np.inf, -1.0, 1.0, np.inf],
        labels=["Below cohort", "At cohort level", "Above cohort"],
    )
    return agg.sort_values("average_marks", ascending=False).reset_index(drop=True)


def grade_letter(mark: float) -> str:
    for cutoff, letter in [(90, "A"), (80, "B"), (70, "C"), (60, "D"), (0, "F")]:
        if mark >= cutoff:
            return letter
    return "F"


def grade_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """Counts per letter grade, in A->F order, with empty grades dropped."""
    order = ["A", "B", "C", "D", "F"]
    counts = df["grade"].astype(str).value_counts()
    counts = counts[counts > 0].reindex([g for g in order if g in counts.index])
    dist = counts.rename_axis("grade").reset_index(name="count")
    dist["pct"] = (100 * dist["count"] / dist["count"].sum()).round(1)
    return dist.reset_index(drop=True)


# --------------------------------------------------------------------------
# Relationships -- the "insight" part of the project
# --------------------------------------------------------------------------
def factor_correlations(df: pd.DataFrame) -> pd.DataFrame:
    """Pearson correlations between numeric drivers and marks."""
    drivers = ["attendance_pct", "study_hours_per_week", "sleep_hours", "part_time_job"]
    marks = df[MARK_COL].to_numpy(dtype=float)
    rows = []
    for col in drivers:
        x = df[col].to_numpy(dtype=float)
        ok = ~(np.isnan(x) | np.isnan(marks))
        # Guard constant columns: corrcoef divides by the standard deviation, so a
        # feature with no variance (everyone sleeps 7h) would emit a numpy warning.
        usable = ok.sum() > 2 and np.std(x[ok]) > 0 and np.std(marks[ok]) > 0
        r = float(np.corrcoef(x[ok], marks[ok])[0, 1]) if usable else np.nan
        rows.append({
            "factor": col,
            "pearson_r": r,
            "abs_r": abs(r) if not np.isnan(r) else np.nan,
            "r_squared_pct": (100 * r ** 2) if not np.isnan(r) else np.nan,
            "strength": _strength(abs(r)) if not np.isnan(r) else "n/a",
        })
    return (pd.DataFrame(rows)
            .sort_values("abs_r", ascending=False)
            .reset_index(drop=True)
            .round(3))


def _strength(abs_r: float) -> str:
    if abs_r >= 0.7:
        return "strong"
    if abs_r >= 0.4:
        return "moderate"
    if abs_r >= 0.2:
        return "weak"
    return "negligible"


def linear_fit(df: pd.DataFrame, x_col: str, y_col: str = MARK_COL) -> dict:
    """Least-squares line via np.polyfit -> slope, intercept, r^2, prediction."""
    x = df[x_col].to_numpy(dtype=float)
    y = df[y_col].to_numpy(dtype=float)
    ok = ~(np.isnan(x) | np.isnan(y))
    x, y = x[ok], y[ok]
    slope, intercept = np.polyfit(x, y, 1)
    pred = slope * x + intercept
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return {
        "x_col": x_col,
        "slope": float(slope),
        "intercept": float(intercept),
        "r2": 1 - ss_res / ss_tot if ss_tot else np.nan,
        "n": int(x.size),
        # What does one more unit actually buy a student?
        "marks_per_unit": float(slope) if x_col != "attendance_pct" else float(slope) * 10,
        "unit_label": "10 percentage points of attendance" if x_col == "attendance_pct"
                      else "extra study hour per week",
    }


def attendance_band_table(df: pd.DataFrame) -> pd.DataFrame:
    """Performance per attendance band, always ordered low -> high."""
    work = df.copy()
    bands = ["<60%", "60-75%", "75-85%", "85%+"]
    work["attendance_band"] = pd.Categorical(
        work["attendance_band"].astype(str), categories=bands, ordered=True)
    table = (
        work.groupby("attendance_band", observed=True)
          .agg(students=("student_id", "nunique"),
               records=(MARK_COL, "size"),
               mean_marks=(MARK_COL, "mean"),
               pass_rate_pct=(MARK_COL, lambda s: 100.0 * np.mean(s >= PASS_MARK)))
          .reset_index()
    )
    table["mean_marks"] = table["mean_marks"].round(2)
    table["pass_rate_pct"] = table["pass_rate_pct"].round(1)
    return table.sort_values("attendance_band").reset_index(drop=True)


def subject_gender_table(df: pd.DataFrame) -> pd.DataFrame:
    pivot = df.pivot_table(index=SUBJECT_COL, columns="gender",
                           values=MARK_COL, aggfunc="mean", observed=True)
    return pivot.round(2)


def semester_trend(df: pd.DataFrame) -> pd.DataFrame:
    trend = (df.groupby("semester", observed=True)
               .agg(records=(MARK_COL, "size"),
                    mean_marks=(MARK_COL, "mean"),
                    mean_attendance=("attendance_pct", "mean"))
               .reset_index())
    trend[["mean_marks", "mean_attendance"]] = trend[["mean_marks", "mean_attendance"]].round(2)
    return trend


def outliers_iqr(df: pd.DataFrame, col: str = MARK_COL) -> pd.DataFrame:
    """NumPy IQR rule -- who is unusually far from the pack?"""
    values = df[col].to_numpy(dtype=float)
    q1, q3 = np.percentile(values, [25, 75])
    iqr = q3 - q1
    low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    mask = (df[col] < low) | (df[col] > high)
    out = df.loc[mask, ["student_id", "name", SUBJECT_COL, col, "attendance_pct"]].copy()
    out["direction"] = np.where(out[col] < low, "unusually low", "unusually high")
    out["bounds"] = f"[{low:.1f}, {high:.1f}]"
    return out.sort_values(col).reset_index(drop=True)


# --------------------------------------------------------------------------
# Risk screening -- the actionable output
# --------------------------------------------------------------------------
def at_risk_students(df: pd.DataFrame, mark_cutoff: float = PASS_MARK,
                     attendance_cutoff: float = 75.0,
                     study_cutoff: float = 5.0) -> pd.DataFrame:
    """Rule-based screen: failing a subject, or thin attendance, or low study.

    Returns only students with at least one failing subject; the other two rules
    are reported as supporting flags so a mentor sees the whole picture.
    """
    summary = student_summary(df)
    failing_rows = df[df[MARK_COL] < mark_cutoff]
    failing = (failing_rows
               .groupby("student_id", observed=True)
               .agg(failing_subjects=("subject", lambda s: sorted(set(s))),
                    n_failing=(MARK_COL, "size"),
                    lowest_mark=(MARK_COL, "min"))
               .reset_index())
    failing["failing_subjects_label"] = failing["failing_subjects"].apply(
        lambda subs: ", ".join(subs))

    risky = summary.merge(failing, on="student_id", how="inner")
    risky["low_attendance"] = risky["attendance_pct"] < attendance_cutoff
    risky["low_study_hours"] = risky["study_hours_per_week"] < study_cutoff
    risky["risk_flags"] = risky[["low_attendance", "low_study_hours"]].sum(axis=1)

    def reason(row) -> str:
        bits = []
        if row["low_attendance"]:
            bits.append("attendance below 75%")
        if row["low_study_hours"]:
            bits.append("under 5 study hrs/week")
        if not bits:
            bits.append("isolated subject difficulty")
        return "; ".join(bits)

    risky["primary_driver"] = risky.apply(reason, axis=1)
    return (risky
            .sort_values(["risk_flags", "average_marks"], ascending=[False, True])
            .reset_index(drop=True))


def recommendations(risky: pd.DataFrame, df: pd.DataFrame | None = None,
                    mark_cutoff: float = PASS_MARK) -> list[str]:
    """Turn the risk table into a few plain-language, data-backed actions.

    Driver wording is decided from the correlations rather than hard-coded, so
    the advice stays correct if the underlying data changes.
    """
    if risky.empty:
        return ["No student is currently failing a subject."]

    recs = []
    n = len(risky)
    att = int(risky["low_attendance"].sum())
    study = int(risky["low_study_hours"].sum())

    recs.append(
        f"{n} students are failing at least one subject (mark below {mark_cutoff:.0f}). "
        f"These are the priority list for mentor reviews."
    )

    if df is not None and not df.empty:
        ranked = factor_correlations(df)
        top = ranked.iloc[0]
    else:
        top = None

    if att:
        lead = ("Attendance is the strongest predictor of marks in this dataset, so an "
                "attendance-recovery plan should lead the intervention."
                if top is not None and top["factor"] == "attendance_pct"
                else "Attendance is one of the two strongest levers available, so an "
                     "attendance-recovery plan belongs at the centre of the intervention.")
        recs.append(f"{att} of the {n} attend below 75%. {lead}")

    if study:
        lead = ("Study hours correlate most strongly with marks, so weekly study-hour "
                "coaching is the single highest-leverage action."
                if top is not None and top["factor"] == "study_hours_per_week"
                else "Study hours are also a meaningful lever, so pair coaching with the "
                     "attendance work.")
        recs.append(f"{study} of the {n} study under 5 hours a week. {lead}")

    weak_subject = risky["failing_subjects"].explode().value_counts()
    if not weak_subject.empty:
        recs.append(
            f"Failures cluster in {weak_subject.index[0]} "
            f"({int(weak_subject.iloc[0])} students) — a targeted revision block there "
            f"covers the largest single group."
        )
    return recs
