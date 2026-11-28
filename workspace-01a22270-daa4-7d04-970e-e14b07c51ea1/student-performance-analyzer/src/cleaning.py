"""Data loading + cleaning for the student performance project.

Everything here returns plain DataFrames/Series and records what it did, so the
report can explain the cleaning steps rather than just silently fixing things.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "data" / "raw" / "student_performance.csv"
CLEAN_CSV = ROOT / "data" / "clean" / "student_performance_clean.csv"

NUMERIC_COLS = ["attendance_pct", "study_hours_per_week", "sleep_hours", "marks"]
META_COLS = ["student_id", "name", "gender", "semester", "subject", "part_time_job"]

# Grade bands are defined once and reused by every other module.
GRADE_BANDS = [(90, "A"), (80, "B"), (70, "C"), (60, "D"), (0, "F")]  # F = below 60 = fail
GRADE_ORDER = ["A", "B", "C", "D", "F"]
PASS_MARK = 60.0  # a mark below this is a fail ("F")

ATTENDANCE_BANDS = ["<60%", "60-75%", "75-85%", "85%+"]

GENDER_MAP = {
    "female": "Female", "f": "Female", "woman": "Female",
    "male": "Male", "m": "Male", "man": "Male",
}
SUBJECT_MAP = {
    "maths": "Mathematics", "math": "Mathematics", "mathematics": "Mathematics",
    "physics": "Physics", "phy": "Physics",
    "computer_science": "Computer Science", "computer science": "Computer Science",
    "cs": "Computer Science", "compsci": "Computer Science",
    "english": "English", "eng": "English",
}


@dataclass
class CleaningLog:
    """Human-readable record of every cleaning decision, for the report."""
    steps: list[tuple[str, str]] = field(default_factory=list)

    def add(self, step: str, detail: str) -> None:
        self.steps.append((step, detail))

    def as_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.steps, columns=["step", "detail"])

    def to_markdown(self) -> str:
        lines = ["| Step | Detail |", "|---|---|"]
        lines += [f"| {s} | {d} |" for s, d in self.steps]
        return "\n".join(lines)


def load_raw(path: Path | str = RAW_CSV) -> pd.DataFrame:
    """Load the CSV, accepting both snake_case and space-separated headers."""
    df = pd.read_csv(path)
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    return df


def grade_for(mark: float) -> str:
    """Map a numeric mark to a letter grade (NaN -> 'NA')."""
    if pd.isna(mark):
        return "NA"
    for cutoff, letter in GRADE_BANDS:
        if mark >= cutoff:
            return letter
    return "F"


def _standardise_labels(df: pd.DataFrame, log: CleaningLog) -> pd.DataFrame:
    df = df.copy()
    for col, mapping in [("gender", GENDER_MAP), ("subject", SUBJECT_MAP)]:
        if col not in df.columns:
            continue
        original = df[col].astype("string").str.strip()
        fixed = original.str.lower().map(mapping)
        # Keep whatever we could not map, but title-cased and trimmed.
        df[col] = fixed.fillna(original.str.title())

        # Report distinct raw spellings rather than raw row counts: a value that
        # only differs by case or a stray space is not really an inconsistency,
        # and counting it would overstate the cleaning work.
        raw_variants = sorted(original.dropna().unique().tolist())
        canonical = sorted(df[col].dropna().unique().tolist())
        if len(canonical) < len(raw_variants):
            relabelled = int((df[col] != original).sum())
            shown = ", ".join(f"'{v}'" for v in raw_variants[:6])
            more = "" if len(raw_variants) <= 6 else f" (+{len(raw_variants) - 6} more)"
            log.add(f"standardise `{col}`",
                    f"{len(raw_variants)} raw spellings ({shown}{more}) collapsed to "
                    f"{len(canonical)} categories; {relabelled} rows relabelled")
    return df


def _fix_types(df: pd.DataFrame, log: CleaningLog) -> pd.DataFrame:
    df = df.copy()
    for col in NUMERIC_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in ["semester", "part_time_job"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")
    log.add("fix dtypes", f"numeric cast applied to {', '.join(NUMERIC_COLS)}")
    return df


def _out_of_range_mask(df: pd.DataFrame) -> pd.Series:
    mask = pd.Series(False, index=df.index)
    if "attendance_pct" in df:
        mask |= df["attendance_pct"].notna() & ~df["attendance_pct"].between(0, 100)
    if "marks" in df:
        mask |= df["marks"].notna() & ~df["marks"].between(0, 100)
    if "study_hours_per_week" in df:
        mask |= df["study_hours_per_week"].notna() & ~df["study_hours_per_week"].between(0, 80)
    if "sleep_hours" in df:
        mask |= df["sleep_hours"].notna() & ~df["sleep_hours"].between(0, 16)
    return mask


def _impute(df: pd.DataFrame, log: CleaningLog) -> pd.DataFrame:
    """Median-impute, but within subject for marks so cohorts stay comparable."""
    df = df.copy()
    if "marks" in df and "subject" in df:
        by_subject = df.groupby("subject", observed=True)["marks"].transform("median")
        filled = df["marks"].isna() & by_subject.notna()
        df.loc[filled, "marks"] = by_subject[filled]
        if filled.any():
            log.add("impute `marks`",
                    f"{int(filled.sum())} gaps filled with the subject median")

        # Edge case: a subject whose marks are *all* missing has no median of its
        # own, so those rows would survive as NaN and crash every downstream
        # aggregation. Fall back to the global median.
        leftover = df["marks"].isna()
        if leftover.any():
            global_median = df["marks"].median()
            df.loc[leftover, "marks"] = global_median
            log.add("impute `marks` (fallback)",
                    f"{int(leftover.sum())} rows used the global median "
                    f"({global_median:.1f}); their subject had no marks at all")

    for col in ["attendance_pct", "study_hours_per_week", "sleep_hours"]:
        if col in df:
            gaps = df[col].isna()
            if gaps.any():
                df[col] = df[col].fillna(df[col].median())
                log.add(f"impute `{col}`", f"{int(gaps.sum())} gaps filled with the column median")

    for col in ["gender", "subject"]:
        if col in df:
            gaps = df[col].isna()
            if gaps.any():
                df[col] = df[col].fillna(df[col].mode().iloc[0])
                log.add(f"impute `{col}`", f"{int(gaps.sum())} gaps filled with the mode")
    return df


def clean(df: pd.DataFrame, verbose: bool = True) -> tuple[pd.DataFrame, CleaningLog]:
    """Full cleaning pipeline. Returns (clean_df, log)."""
    log = CleaningLog()
    start_rows = len(df)
    log.add("load", f"{start_rows:,} rows x {df.shape[1]} columns read from CSV")

    missing_before = int(df.isna().sum().sum())
    log.add("profile missing values",
            f"{missing_before} missing cells across {int((df.isna().sum() > 0).sum())} columns")

    # 1. Duplicates
    before = len(df)
    df = df.drop_duplicates(subset=["student_id", "subject"], keep="first")
    log.add("drop duplicates", f"{before - len(df)} duplicate records removed")

    # 2. Text labels
    df = _standardise_labels(df, log)

    # 3. Types
    df = _fix_types(df, log)

    # 4. Impossible values -> NaN, then imputed below
    bad = _out_of_range_mask(df)
    if bad.any():
        cols_hit = [c for c in NUMERIC_COLS if df.loc[bad, c].notna().any()]
        df.loc[bad, cols_hit] = np.nan
        log.add("null out-of-range values",
                f"{int(bad.sum())} rows had impossible values in {', '.join(cols_hit)}")

    # 5. Impute
    df = _impute(df, log)

    # 6. Derived columns
    if "marks" in df:
        df["grade"] = df["marks"].apply(grade_for)
        df["pass"] = df["marks"] >= PASS_MARK
        df["grade"] = pd.Categorical(df["grade"], categories=GRADE_ORDER + ["NA"], ordered=True)

    # Attendance band is genuinely useful for grouping in the report.
    if "attendance_pct" in df:
        df["attendance_band"] = pd.cut(
            df["attendance_pct"],
            bins=[-0.1, 60, 75, 85, 100],
            labels=ATTENDANCE_BANDS,
        )
    log.add("derive columns", "`grade`, `pass`, `attendance_band` added")

    df = df.reset_index(drop=True)
    log.add("result", f"{len(df):,} clean records x {df.shape[1]} columns")

    if verbose:
        print(log.to_markdown())
    return df, log


def _is_stale(target: Path, source: Path) -> bool:
    """True when target is missing or older than source."""
    return (not target.exists()) or target.stat().st_mtime < source.stat().st_mtime


def load_clean(rebuild_if_missing: bool = True, force: bool = False) -> pd.DataFrame:
    """Convenience loader used by the notebook and the report builder.

    The clean CSV is a cache, so it is rebuilt whenever the raw CSV is newer.
    Without this, editing the source data silently produces stale charts and
    a stale report -- the exact bug that makes a "reproducible" pipeline lie.
    """
    if not RAW_CSV.exists():
        if not rebuild_if_missing:
            raise FileNotFoundError(RAW_CSV)
        from make_dataset import build
        RAW_CSV.parent.mkdir(parents=True, exist_ok=True)
        build().to_csv(RAW_CSV, index=False)

    if force or _is_stale(CLEAN_CSV, RAW_CSV):
        df, _ = clean(load_raw(), verbose=False)
        CLEAN_CSV.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(CLEAN_CSV, index=False)
        return df

    df = pd.read_csv(CLEAN_CSV)
    # Re-apply the categorical ordering lost in the CSV round-trip. Without this,
    # attendance bands sort alphabetically and "<60%" ends up last, which silently
    # reverses the lowest-to-highest comparison in the report.
    if "grade" in df:
        df["grade"] = pd.Categorical(df["grade"], categories=GRADE_ORDER + ["NA"], ordered=True)
    if "attendance_band" in df:
        df["attendance_band"] = pd.Categorical(
            df["attendance_band"], categories=ATTENDANCE_BANDS, ordered=True)
    return df
