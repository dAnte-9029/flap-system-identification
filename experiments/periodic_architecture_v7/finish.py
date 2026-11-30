"""Post-training entry point, kept separate from the historical confirmatory results."""
import os
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
env={**os.environ,"OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1"}
if __name__=="__main__":
    from frozen_scores import freeze
    freeze()
    for pop in ("development","historical_holdout"):
        subprocess.run([sys.executable,"frozen_scores.py",pop,"supplement"],env=env,cwd=HERE,check=True)
        subprocess.run([sys.executable,"interactions.py",pop],env=env,cwd=HERE,check=True)
    subprocess.run([sys.executable,"paper_results.py"],env=env,cwd=HERE,check=True)
    subprocess.run(["pdflatex","-interaction=nonstopmode","-halt-on-error","results.tex"],cwd=HERE/"paper",check=True)
    subprocess.run([sys.executable,"boundary_paper.py"],env=env,cwd=HERE,check=True)
    subprocess.run(["pdflatex","-interaction=nonstopmode","-halt-on-error","history_boundaries.tex"],cwd=HERE/"paper",check=True)
    subprocess.run([sys.executable,"selection_check.py"],env=env,cwd=HERE,check=True)
    subprocess.run([sys.executable,"research_report.py"],env=env,cwd=HERE,check=True)
    subprocess.run([sys.executable,"verify_results.py"],env=env,cwd=HERE,check=True)
