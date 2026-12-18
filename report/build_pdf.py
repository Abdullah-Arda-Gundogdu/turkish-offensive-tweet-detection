"""Builds the final report PDF in one step.

Run from the project folder:  python3 report/build_pdf.py

1. report/make_report_assets.py  rebuilds the tables and figures from results/*.json
2. report/check_numbers.py       lists numbers in main.tex that are not in the saved results
3. pdflatex, three times         (the first runs write the table, figure and reference
                                  numbers to build/main.aux; the last run uses them)
4. copies the PDF to report/231401029_Final_Report.pdf

LaTeX comes from MacTeX (installed with: brew install --cask mactex-no-gui).
"""
import shutil
import subprocess
import sys
from pathlib import Path

REPORT = Path("report")
BUILD = REPORT / "build"
PDFLATEX = shutil.which("pdflatex") or "/Library/TeX/texbin/pdflatex"
FINAL_PDF = REPORT / "231401029_Final_Report.pdf"

subprocess.run([sys.executable, "report/make_report_assets.py"], check=True)
subprocess.run([sys.executable, "report/check_numbers.py"], check=True)

BUILD.mkdir(exist_ok=True)
for run in range(1, 4):
    result = subprocess.run(
        [PDFLATEX, "-interaction=nonstopmode", "-halt-on-error", "-output-directory=build", "main.tex"],
        cwd=REPORT, capture_output=True, text=True,
    )
    if result.returncode != 0:
        print(result.stdout[-3000:])
        sys.exit(f"pdflatex failed on run {run}; the full log is in report/build/main.log")

log = (BUILD / "main.log").read_text(errors="replace")
print()
for line in log.splitlines():
    if line.startswith("Output written on"):
        print(line)
print("text running past the column (Overfull):", log.count("Overfull"))
print("undefined references or citations:", log.count("undefined"))

shutil.copy(BUILD / "main.pdf", FINAL_PDF)
print("saved", FINAL_PDF)
