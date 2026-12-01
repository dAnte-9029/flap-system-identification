from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
V8 = ROOT.parent / "periodic_architecture_v8"
sys.path.insert(0, str(V8))
POPS = ("development", "historical_holdout")
AXES = ("vN", "vE", "vD", "p", "q", "r")
