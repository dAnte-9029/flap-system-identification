"""Fit the missing one-second members using Phase VII's paired GPU schedule."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "periodic_architecture_v7"))
from train_matrix import run

if __name__ == "__main__":
    run(HERE / "results", steps=50)
