"""Matplotlib charts for the student performance report.

Design notes:
  * one consistent palette and style, set once
  * every figure is saved at 150 dpi to reports/figures/
  * charts are built from the analysis outputs, never from ad-hoc slicing, so
    the numbers on screen always match the numbers in the report
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # headless: no display needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import analysis as an

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "reports" / "figures"

INK = "#1f2a37"
MUTED = "#6b7a8f"
ACCENT = "#2563eb"
ACCENT_2 = "#f59e0b"
GRID = "#e3e8ef"
SUBJECT_COLORS = ["#2563eb", "#0ea5e9", "#14b8a6", "#f59e0b", "#ef4444"]


def _style() -> None:
    plt.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 150,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": GRID,
        "axes.labelcolor": INK,
        "axes.titleweight": "bold",
        "axes.titlesize": 13,
        "axes.titlecolor": INK,
        "axes.labelsize": 10,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.frameon": False,
        "legend.fontsize": 9,
        "font.family": "DejaVu Sans",
    })


def _save(fig, name: str) -> Path:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = FIG_DIR / f"{name}.png"
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def _caption(ax, text: str) -> None:
    ax.set_title(text, loc="left", pad=12)


# --------------------------------------------------------------------------
def plot_grade_distribution(df: pd.DataFrame) -> Path:
    dist = an.grade_distribution(df)
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    colors = [SUBJECT_COLORS[i] for i in range(len(dist))]
    bars = ax.bar(dist["grade"].astype(str), dist["count"], color=colors, width=0.62)
    for bar, count, pct in zip(bars, dist["count"], dist["pct"]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 4,
                f"{count}\n{pct}%", ha="center", va="bottom", fontsize=9, color=INK)
    ax.set_xlabel("Grade")
    ax.set_ylabel("Number of subject records")
    ax.set_ylim(0, dist["count"].max() * 1.22)
    _caption(ax, "Grade distribution across all subject records")
    return _save(fig, "01_grade_distribution")


def plot_subject_means(df: pd.DataFrame) -> Path:
    stats = an.describe_marks(df)
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    x = np.arange(len(stats))
    bars = ax.bar(x, stats["mean"], color=SUBJECT_COLORS[:len(stats)], width=0.6)
    ax.errorbar(x, stats["mean"], yerr=stats["std"], fmt="none",
                ecolor=INK, elinewidth=1.2, capsize=5, alpha=0.65)
    for bar, mean in zip(bars, stats["mean"]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.4,
                f"{mean:.1f}", ha="center", fontsize=9, color=INK, fontweight="bold")
    ax.axhline(df["marks"].mean(), color=MUTED, ls="--", lw=1.2)
    ax.text(len(stats) - 0.45, df["marks"].mean() + 1.2, "cohort mean",
            color=MUTED, fontsize=8, ha="right")
    ax.set_xticks(x, stats["subject"], rotation=12)
    ax.set_ylabel("Mean marks")
    ax.set_ylim(0, 100)
    _caption(ax, "Mean marks by subject (whiskers = ±1 standard deviation)")
    return _save(fig, "02_subject_means")


def plot_attendance_vs_marks(df: pd.DataFrame) -> Path:
    fit = an.linear_fit(df, "attendance_pct")
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    for i, (subject, group) in enumerate(df.groupby("subject", observed=True)):
        ax.scatter(group["attendance_pct"], group["marks"], s=14, alpha=0.45,
                   color=SUBJECT_COLORS[i % len(SUBJECT_COLORS)], label=subject,
                   edgecolors="none")
    xs = np.linspace(df["attendance_pct"].min(), df["attendance_pct"].max(), 50)
    ax.plot(xs, fit["slope"] * xs + fit["intercept"], color=INK, lw=2.2)
    ax.axvline(75, color=ACCENT_2, ls=":", lw=1.6)
    ax.text(75.7, df["marks"].min() + 4, "75% attendance\nthreshold",
            color=ACCENT_2, fontsize=8)
    ax.set_xlabel("Attendance (%)")
    ax.set_ylabel("Marks")
    ax.set_ylim(0, 100)
    ax.legend(loc="lower right", ncol=2)
    ax.text(0.02, 0.96, f"r = {an.factor_correlations(df).set_index('factor').loc['attendance_pct','pearson_r']:.2f}"
                        f"   R² = {fit['r2']:.2f}",
            transform=ax.transAxes, fontsize=9, color=INK, va="top",
            bbox=dict(boxstyle="round,pad=0.35", fc="#eef4ff", ec="none"))
    _caption(ax, "Attendance is the strongest driver of marks")
    return _save(fig, "03_attendance_vs_marks")


def plot_study_hours_vs_marks(df: pd.DataFrame) -> Path:
    fit = an.linear_fit(df, "study_hours_per_week")
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    ax.scatter(df["study_hours_per_week"], df["marks"], s=14, alpha=0.4,
               color=ACCENT, edgecolors="none")
    # Show the log-shaped relationship too: marks by study-hour bucket.
    buckets = pd.cut(df["study_hours_per_week"], bins=[0, 5, 10, 15, 20, 30])
    med = df.groupby(buckets, observed=True)["marks"].mean()
    centres = [iv.mid for iv in med.index]
    ax.plot(centres, med.values, color=ACCENT_2, lw=2.4, marker="o", ms=5,
            label="mean marks by study-hour band")
    ax.set_xlabel("Study hours per week")
    ax.set_ylabel("Marks")
    ax.set_ylim(0, 100)
    ax.legend(loc="lower right")
    ax.text(0.02, 0.96, f"r = {an.factor_correlations(df).set_index('factor').loc['study_hours_per_week','pearson_r']:.2f}",
            transform=ax.transAxes, fontsize=9, color=INK, va="top",
            bbox=dict(boxstyle="round,pad=0.35", fc="#fff7e6", ec="none"))
    _caption(ax, "More study hours help, with diminishing returns")
    return _save(fig, "04_study_hours_vs_marks")


def plot_attendance_band_performance(df: pd.DataFrame) -> Path:
    table = an.attendance_band_table(df)
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    x = np.arange(len(table))
    bars = ax.bar(x, table["mean_marks"], color=SUBJECT_COLORS[:len(table)], width=0.58)
    ax2 = ax.twinx()
    ax2.plot(x, table["pass_rate_pct"], color=INK, marker="o", lw=2, ms=6,
             label="pass rate")
    ax2.set_ylim(0, 105)
    ax2.set_ylabel("Pass rate (%)", color=INK)
    ax2.grid(False)
    for bar, mean in zip(bars, table["mean_marks"]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.2,
                f"{mean:.1f}", ha="center", fontsize=9, color=INK, fontweight="bold")
    ax.set_xticks(x, table["attendance_band"].astype(str))
    ax.set_xlabel("Attendance band")
    ax.set_ylabel("Mean marks")
    ax.set_ylim(0, 100)
    _caption(ax, "Mean marks and pass rate climb with attendance")
    return _save(fig, "05_attendance_band_performance")


def plot_factor_correlations(df: pd.DataFrame) -> Path:
    corr = an.factor_correlations(df)
    corr = corr.sort_values("pearson_r")
    labels = [c.replace("_pct", "").replace("_", " ").replace("per week", "/week")
              for c in corr["factor"]]
    fig, ax = plt.subplots(figsize=(7.2, 3.9))
    colors = [ACCENT if v >= 0 else "#ef4444" for v in corr["pearson_r"]]
    bars = ax.barh(labels, corr["pearson_r"], color=colors, height=0.55)
    ax.axvline(0, color=INK, lw=1)
    for bar, v in zip(bars, corr["pearson_r"]):
        offset = 0.012 if v >= 0 else -0.012
        ax.text(v + offset, bar.get_y() + bar.get_height() / 2, f"{v:+.2f}",
                va="center", ha="left" if v >= 0 else "right", fontsize=9, color=INK)
    ax.set_xlim(-0.75, 0.9)
    ax.set_xlabel("Pearson correlation with marks")
    _caption(ax, "Which factors actually move marks?")
    return _save(fig, "06_factor_correlations")


def plot_subject_heatmap(df: pd.DataFrame) -> Path:
    pivot = an.subject_gender_table(df)
    fig, ax = plt.subplots(figsize=(6.4, 3.9))
    im = ax.imshow(pivot.values, cmap="Blues", aspect="auto", vmin=50, vmax=75)
    ax.set_xticks(range(pivot.shape[1]), pivot.columns)
    ax.set_yticks(range(pivot.shape[0]), pivot.index)
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            val = pivot.values[i, j]
            ax.text(j, i, f"{val:.1f}", ha="center", va="center", fontsize=10,
                    color="white" if val > 65 else INK, fontweight="bold")
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.8, label="Mean marks")
    _caption(ax, "Mean marks by subject and gender")
    return _save(fig, "07_subject_gender_heatmap")


def plot_boxplot_by_subject(df: pd.DataFrame) -> Path:
    subjects = an.describe_marks(df)["subject"].tolist()
    data = [df.loc[df["subject"] == s, "marks"].dropna().to_numpy() for s in subjects]
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    bp = ax.boxplot(data, tick_labels=subjects, patch_artist=True, widths=0.55,
                    medianprops=dict(color=INK, lw=2),
                    flierprops=dict(marker="o", ms=3, mfc=MUTED, mec="none", alpha=0.5))
    for patch, color in zip(bp["boxes"], SUBJECT_COLORS):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)
        patch.set_edgecolor("white")
    ax.set_ylabel("Marks")
    ax.set_ylim(0, 100)
    ax.tick_params(axis="x", rotation=12)
    _caption(ax, "Spread of marks by subject")
    return _save(fig, "08_subject_boxplot")


def plot_semester_trend(df: pd.DataFrame) -> Path:
    trend = an.semester_trend(df)
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.plot(trend["semester"], trend["mean_marks"], marker="o", lw=2.4,
            color=ACCENT, label="mean marks")
    ax.plot(trend["semester"], trend["mean_attendance"], marker="s", lw=2.0,
            color=ACCENT_2, label="mean attendance (%)")
    for x, y in zip(trend["semester"], trend["mean_marks"]):
        ax.annotate(f"{y:.1f}", (x, y), textcoords="offset points", xytext=(0, 8),
                    ha="center", fontsize=9, color=ACCENT)
    ax.set_xlabel("Semester")
    ax.set_ylabel("Value")
    ax.set_ylim(50, 100)
    ax.set_xticks(trend["semester"])
    ax.legend(loc="lower left")
    _caption(ax, "Marks and attendance by semester")
    return _save(fig, "09_semester_trend")


def build_all(df: pd.DataFrame) -> list[Path]:
    _style()
    paths = [
        plot_grade_distribution(df),
        plot_subject_means(df),
        plot_attendance_vs_marks(df),
        plot_study_hours_vs_marks(df),
        plot_attendance_band_performance(df),
        plot_factor_correlations(df),
        plot_subject_heatmap(df),
        plot_boxplot_by_subject(df),
        plot_semester_trend(df),
    ]
    for p in paths:
        print(f"  saved {p.relative_to(ROOT)}")
    return paths


if __name__ == "__main__":
    from cleaning import load_clean
    build_all(load_clean())
