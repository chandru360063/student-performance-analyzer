"""One-command reproduction of the whole project.

    python run_all.py

Steps: regenerate raw data -> clean -> charts -> report -> tests.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"


def run(label: str, args: list[str], cwd: Path = ROOT) -> None:
    print(f"\n=== {label} ===")
    result = subprocess.run([sys.executable, *args], cwd=cwd)
    if result.returncode != 0:
        sys.exit(f"FAILED: {label}")


def main() -> None:
    run("1/5 Generate raw dataset", ["src/make_dataset.py"])
    run("2/5 Clean data", ["-c", "import sys; sys.path.insert(0,'src');"
                                 "from cleaning import load_clean; "
                                 "df = load_clean(force=True); "
                                 "print(f'clean dataset: {df.shape[0]} rows x {df.shape[1]} cols')"])
    run("3/5 Build charts", ["src/charts.py"])
    run("4/5 Build report", ["src/report.py"])
    run("5/5 Run tests", ["-m", "pytest", "-q"])
    print("\nAll done. Open reports/REPORT.html")


if __name__ == "__main__":
    main()
