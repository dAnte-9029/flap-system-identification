"""One-shot evaluation of the frozen design. Test requires both clearance and explicit authorization."""
import argparse
import os
import subprocess
from frozen import *


def check_lock():
    lock=json.loads((OUT/"protocol_lock.json").read_text())
    if lock["base"]!=BASE:raise ValueError("base mismatch")
    for name,expected in lock["files"].items():
        if sha(ROOT/name)!=expected:raise ValueError(f"frozen file changed: {name}")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("part",choices=["validation","test"])
    p.add_argument("--authorized-test",action="store_true",help="only after an explicit V-B authorization and a passed audit")
    args=p.parse_args()
    partition_gate(args.part,args.authorized_test)
    check_lock()
    flags=[args.part]+(["--authorized-test"] if args.authorized_test else [])
    env=dict(os.environ,OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
    for name in ("construct","score_frozen","summarize_frozen","registered_claims"):
        subprocess.run([sys.executable,str(HERE/(name+".py")),*flags],env=env,check=True)
    if args.part=="validation":
        subprocess.run([sys.executable,str(HERE/"verify_validation.py")],env=env,check=True)

if __name__=="__main__":main()
