#!/usr/bin/env python3
"""Run the full sim_right improvement pipeline: benchmark -> validate -> build PDF."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ML_DIR = Path(__file__).resolve().parent
SCRIPTS = [
    ML_DIR / "evaluate_sim_right_improvements.py",
    ML_DIR / "validate_sim_right_winners.py",
    ML_DIR / "build_sim_right_improvement_pdf.py",
]


def main() -> None:
    for script in SCRIPTS:
        print(f"=== Running {script.name} ===")
        subprocess.run([sys.executable, str(script)], check=True)
    print("\nAll sim_right improvement steps completed.")


if __name__ == "__main__":
    main()
