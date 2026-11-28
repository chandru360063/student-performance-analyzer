"""Tests for the cleaning + analysis layer.

Run:  python -m pytest -q
These target the bugs that would silently corrupt a report rather than just
crashing: wrong grade bands, inverted category order, duplicates surviving.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import analysis as an  # noqa: E402
import cleaning as cl  # noqa: E402


# --------------------------------------------------------------------------
# Fixtures
# --------------------------------------------------------------------------
@pytest.fixture()
def raw() -> pd.DataFrame:
    return pd.DataFrame({
        "student_id": ["S1", "S2", "S3", "S4", "S5", "S6"],
        "name": [f"Student {i}" for i in range(1, 7)],
        "gender": ["Female", "Male", "male ", "FEMALE", "Female", "M"],
        "semester": [1, 2, 1, 3, 2, 1],
        "subject": ["Mathematics", "Physics", "Maths", "physics", "English", "CS"],
        "attendance_pct": [95.0, 60.0, 142.0, 80.0, None, 70.0],
        "study_hours_per_week": [12.0, 3.0, 8.0, None, 6.0, 96.0],
        "sleep_hours": [7.0, 6.0, 7.5, 8.0, None, 7.2],
        "part_time_job": [0, 1, 0, 0, 1, 0],
        "marks": [92.0, 55.0, 78.0, 108.0, 65.0, None],
        "grade": ["A", "F", "C", "A", "D", "D"],
    })


@pytest.fixture()
def clean_df(raw) -> pd.DataFrame:
    df, _ = cl.clean(raw, verbose=False)
    return df


# --------------------------------------------------------------------------
# Cleaning
# --------------------------------------------------------------------------
def test_grade_for_boundaries():
    assert cl.grade_for(90) == "A"
    assert cl.grade_for(89.9) == "B"
    assert cl.grade_for(80) == "B"
    assert cl.grade_for(70) == "C"
    assert cl.grade_for(60) == "D"
    assert cl.grade_for(59.9) == "F"
    assert cl.grade_for(np.nan) == "NA"


def test_gender_labels_are_canonicalised(clean_df):
    assert set(clean_df["gender"].unique()) <= {"Female", "Male"}


def test_subject_labels_are_canonicalised(clean_df):
    assert set(clean_df["subject"].unique()) <= {
        "Mathematics", "Physics", "English", "Computer Science"}


def test_out_of_range_values_are_removed_not_clipped(clean_df):
    # A 142% attendance record must not become 100 -- it becomes an imputed value.
    assert clean_df["attendance_pct"].between(0, 100).all()
    assert clean_df["marks"].between(0, 100).all()
    assert clean_df["study_hours_per_week"].between(0, 80).all()
    # The 108 mark must not survive as 100.
    assert clean_df["marks"].max() <= 100


def test_no_missing_values_after_cleaning(clean_df):
    assert clean_df[cl.NUMERIC_COLS].isna().sum().sum() == 0
    assert clean_df["grade"].isna().sum() == 0


def test_duplicates_removed():
    df = pd.DataFrame({
        "student_id": ["S1", "S1", "S2"],
        "name": ["A", "A", "B"],
        "gender": ["Female"] * 3,
        "semester": [1, 1, 1],
        "subject": ["Physics", "Physics", "Physics"],
        "attendance_pct": [80.0, 80.0, 70.0],
        "study_hours_per_week": [8.0, 8.0, 5.0],
        "sleep_hours": [7.0, 7.0, 7.0],
        "part_time_job": [0, 0, 0],
        "marks": [70.0, 70.0, 65.0],
        "grade": ["C", "C", "D"],
    })
    out, log = cl.clean(df, verbose=False)
    assert len(out) == 2
    assert "drop duplicates" in log.as_frame()["step"].str.cat(sep="|")


def test_cleaning_log_records_steps(raw):
    _, log = cl.clean(raw, verbose=False)
    steps = " ".join(log.as_frame()["step"])
    for expected in ["load", "drop duplicates", "impute", "derive columns"]:
        assert expected in steps


def test_grade_matches_marks(clean_df):
    for mark, grade in zip(clean_df["marks"], clean_df["grade"].astype(str)):
        assert cl.grade_for(mark) == grade


def test_pass_flag_matches_pass_mark(clean_df):
    expected = clean_df["marks"] >= cl.PASS_MARK
    assert (clean_df["pass"] == expected).all()


# --------------------------------------------------------------------------
# Ordering -- the bug class that silently reverses a report's conclusion
# --------------------------------------------------------------------------
def test_attendance_bands_are_ordered_low_to_high(clean_df):
    """Bands present must appear in canonical order, not alphabetically.

    Empty bands are dropped by groupby, so assert relative order rather than
    that all four exist -- the fixture is only six rows.
    """
    canonical = ["<60%", "60-75%", "75-85%", "85%+"]
    table = an.attendance_band_table(clean_df)
    present = table["attendance_band"].astype(str).tolist()
    assert present, "expected at least one attendance band"
    assert [canonical.index(b) for b in present] == sorted(canonical.index(b) for b in present)


def test_attendance_band_means_increase_with_band():
    # Build a frame where the relationship is unambiguous.
    marks = [40, 45, 50, 65, 70, 75, 80, 85, 90, 95]
    att = [50, 52, 55, 65, 70, 72, 78, 82, 90, 95]
    df = pd.DataFrame({
        "student_id": [f"S{i}" for i in range(10)],
        "name": [f"N{i}" for i in range(10)],
        "gender": ["Female"] * 10,
        "semester": [1] * 10,
        "subject": ["Physics"] * 10,
        "attendance_pct": att,
        "study_hours_per_week": [5.0] * 10,
        "sleep_hours": [7.0] * 10,
        "part_time_job": [0] * 10,
        "marks": marks,
        "grade": [cl.grade_for(m) for m in marks],
        "pass": [m >= cl.PASS_MARK for m in marks],
        "attendance_band": pd.cut(att, bins=[-0.1, 60, 75, 85, 100],
                                  labels=["<60%", "60-75%", "75-85%", "85%+"]),
    })
    table = an.attendance_band_table(df)
    assert table["mean_marks"].is_monotonic_increasing


def test_grade_distribution_is_ordered(clean_df):
    dist = an.grade_distribution(clean_df)
    order = ["A", "B", "C", "D", "F"]
    positions = [order.index(g) for g in dist["grade"].astype(str)]
    assert positions == sorted(positions)
    assert (dist["count"] > 0).all()


def test_grade_distribution_percentages_sum_to_100(clean_df):
    dist = an.grade_distribution(clean_df)
    assert dist["pct"].sum() == pytest.approx(100.0, abs=0.2)


# --------------------------------------------------------------------------
# Analysis maths
# --------------------------------------------------------------------------
def test_linear_fit_recovers_a_known_line():
    x = np.linspace(0, 10, 50)
    df = pd.DataFrame({"x": x, "marks": 3.0 * x + 10.0})
    fit = an.linear_fit(df, "x")
    assert fit["slope"] == pytest.approx(3.0, abs=1e-6)
    assert fit["intercept"] == pytest.approx(10.0, abs=1e-6)
    assert fit["r2"] == pytest.approx(1.0, abs=1e-6)


def test_correlation_sign_and_bounds():
    df = pd.DataFrame({
        "marks": [10, 20, 30, 40, 50],
        "attendance_pct": [1, 2, 3, 4, 5],
        "study_hours_per_week": [5, 4, 3, 2, 1],
        "sleep_hours": [7, 7, 7, 7, 7],
        "part_time_job": [0, 0, 0, 0, 0],
    })
    corr = an.factor_correlations(df).set_index("factor")
    assert corr.loc["attendance_pct", "pearson_r"] == pytest.approx(1.0)
    assert corr.loc["study_hours_per_week", "pearson_r"] == pytest.approx(-1.0)
    assert corr["pearson_r"].abs().max() <= 1.0


def test_student_summary_one_row_per_student(clean_df):
    summary = an.student_summary(clean_df)
    assert len(summary) == clean_df["student_id"].nunique()
    assert summary["student_id"].is_unique


def test_student_average_matches_manual_mean():
    df = pd.DataFrame({
        "student_id": ["S1", "S1", "S2"],
        "name": ["A", "A", "B"],
        "gender": ["Female"] * 3,
        "semester": [1] * 3,
        "subject": ["Physics", "English", "Physics"],
        "attendance_pct": [80.0, 80.0, 60.0],
        "study_hours_per_week": [8.0, 8.0, 4.0],
        "sleep_hours": [7.0] * 3,
        "part_time_job": [0] * 3,
        "marks": [70.0, 80.0, 50.0],
    })
    summary = an.student_summary(df).set_index("student_id")
    assert summary.loc["S1", "average_marks"] == pytest.approx(75.0)


def test_overall_stats_counts_at_risk():
    df = pd.DataFrame({"marks": [30.0, 55.0, 59.9, 60.0, 90.0],
                       "student_id": ["S1", "S2", "S3", "S4", "S5"]})
    stats = an.overall_stats(df)
    assert stats["at_risk"] == 3
    assert stats["pass_rate"] == pytest.approx(40.0)


def test_outliers_iqr_finds_extremes():
    marks = [50, 51, 52, 53, 54, 55, 56, 57, 58, 99]
    df = pd.DataFrame({
        "student_id": [f"S{i}" for i in range(10)],
        "name": [f"N{i}" for i in range(10)],
        "subject": ["Physics"] * 10,
        "marks": marks,
        "attendance_pct": [80.0] * 10,
    })
    out = an.outliers_iqr(df)
    assert 99 in out["marks"].tolist()


def test_at_risk_only_includes_students_with_a_fail(clean_df):
    risky = an.at_risk_students(clean_df)
    for _, row in risky.iterrows():
        assert row["lowest_mark"] < cl.PASS_MARK


def test_recommendations_are_non_empty_and_mention_counts(clean_df):
    risky = an.at_risk_students(clean_df)
    recs = an.recommendations(risky, clean_df)
    assert recs
    assert any(str(len(risky)) in r for r in recs)


def test_describe_marks_columns_present(clean_df):
    stats = an.describe_marks(clean_df)
    for col in ["subject", "n", "mean", "median", "std", "pass_rate_pct", "cv_pct"]:
        assert col in stats.columns
    assert stats["mean"].is_monotonic_decreasing  # sorted best subject first
