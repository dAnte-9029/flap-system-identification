from pathlib import Path
import os
import sys
import hashlib
import json

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
MAIN=Path(os.environ.get("FLAP_DATA_ROOT","/home/zn/flap-system-identification"))
V1,V2,V3,V4=[HERE.parent/f"periodic_architecture_v{i}" for i in range(1,5)]
OUT=HERE/"results"
LOCAL=HERE/"cache"
BASE="45404893ca00472c2905fc939486148225a211ce"
sys.path[:0]=[str(V3),str(V2),str(V1)]
from common import registry, dump, AXES, SEEDS, HORIZONS, MODELS


def sha(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def partition_gate(split, allow_test):
    if split=="validation":return
    if split!="test" or not allow_test:
        raise PermissionError("test requires explicit V-B authorization")
    audit=json.loads((OUT/"audit_status.json").read_text())
    if audit["clearance"]!="passed":
        raise PermissionError("V-A independence audit has no test clearance")
