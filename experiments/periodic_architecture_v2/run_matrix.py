"""Train stage A, then run B after recording A's frozen evaluation."""
import json
import sys
import subprocess
from concurrent.futures import ThreadPoolExecutor
from protocol import *

def worker(stage,arms,gpu,end):
    logs=OUT/"logs";logs.mkdir(exist_ok=True)
    for seed in SEEDS:
        for model in MODELS:
            if physical_gpu(model,seed)!=gpu:continue
            for arm in arms:
                name=f"{model}_{arm}_{seed}"
                with (logs/f"{name}.log").open("a") as stream:
                    subprocess.run([sys.executable,"-u",str(HERE/"fit.py"),model,arm,str(seed),str(gpu),str(end)],check=True,stdout=stream,stderr=subprocess.STDOUT)

def main(stage):
    if (OUT/(stage+"_complete.json")).exists():return
    a=stage=="A"
    if not a:assert (OUT/"A_findings.json").exists()
    end=FIRST if a else json.loads((OUT/"A_complete.json").read_text())["epoch"]
    all_arms=["RAW","AVG"] if a else ["B1","AVG"]
    while True:
        with ThreadPoolExecutor(2) as pool:
            futures=[pool.submit(worker,stage,all_arms,gpu,end) for gpu in (0,1)]
            for f in futures:f.result()
        paths=[OUT/"members"/f"{m}_{arm}_{s}"/f"stage_{end}.json" for m in MODELS for arm in all_arms for s in SEEDS]
        pending=[p.parent.name for p in paths if not json.loads(p.read_text())["plateau"]]
        print(stage,end,"plateau",len(paths)-len(pending),"of",len(paths),pending,flush=True)
        if not pending:break
        end+=EXTENSION
    dump(OUT/(stage+"_complete.json"),dict(epoch=end,updates_per_member=41*end,arms=all_arms,matched_members=len(paths),selection_horizon_s=.5))
if __name__=="__main__":main(sys.argv[1])
