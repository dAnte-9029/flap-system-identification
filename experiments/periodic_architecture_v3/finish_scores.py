"""Score common and plateau budgets after all corresponding checkpoints are present."""
import json
import os
import subprocess
import sys
import time
from study import *
def call(entry,*args):
    env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MPLCONFIGDIR="/tmp/flap-v3-mpl")
    subprocess.run([sys.executable,str(HERE/entry),*map(str,args)],env=env,check=True)
def main():
    for stage in ("C","D"):
        end=144
        while True:
            while not all((member(*job)/f"stage_{end}.json").exists() for job in jobs(stage)):time.sleep(8)
            if end>144 and stage=="C":
                while not all((member(*job)/f"stage_{end}.json").exists() for job in reused()):time.sleep(8)
            for entry in ("forecast.py","evaluate.py","inference_stats.py"):call(entry,stage,end)
            print("scored",stage,end,flush=True)
            while not (OUT/(stage+"_done.json")).exists():time.sleep(8)
            final=json.loads((OUT/(stage+"_done.json")).read_text())["epoch"]
            if final==end:break
            end=final
    call("archive_runs.py")
if __name__=="__main__":main()
