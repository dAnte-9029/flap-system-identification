from pathlib import Path
import os
import sys
import hashlib
import json
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
V9=HERE.parent/'mission_cross_date'
V8=HERE.parent/'mission_objective'
V9_RESULTS=V9/'results'
CACHE=Path(os.environ.get('MISSION_V9_CACHE','/home/zn/flap-system-identification/.worktrees/mission-cross-date-v9/experiments/mission_cross_date/.cache'))
RAW=Path('/home/zn/QgcLogs')
PX4=Path('/home/zn/PX4-Autopilot')
OUT=HERE/'results'
DATA=HERE/'.data'
BASE='14f0f5a53668e615d83b27e4a256f19ca3e828dd'
SEEDS=(17,23,42)
sys.path.insert(0,str(V9))
from catalog import digest
from support import physical, angles, score, AXES
