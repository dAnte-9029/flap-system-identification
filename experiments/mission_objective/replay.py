"""Re-run the archived S0 control arm in an isolated directory and compare exact states."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import torch
import pandas as pd
from engine import HERE,METRICS,RESULTS,V7,v7
from check_resume import equal


def main():
    with tempfile.TemporaryDirectory() as d:
        root=Path(d)
        subprocess.run([sys.executable,str(HERE/'engine.py'),'--paired','M6:L0:S0:17'],
                       env=dict(os.environ,MISSION_V8_OUT=d),check=True)
        for step in (2000,2400,2800,3200):
            old=torch.load(v7.path('M6',17,step),weights_only=True,map_location='cpu')
            new=torch.load(root/'weights'/f'M6_L0_S0_17_{step}.pt',weights_only=True,map_location='cpu')
            for key in ('network','optimizer','sampler_rng','cpu_rng','cuda_rng'):
                equal(old[key],new[key])
        keys=['model','seed','step','flight','horizon']
        base=pd.read_csv(V7/'results/per_flight.csv').set_index(keys)[METRICS]
        actual=pd.read_csv(root/'results/flight_M6_L0_S0_17.csv').set_index(keys)[METRICS]
        delta=(base.loc[actual.index]-actual).abs().max().max()
        assert delta==0
        values=dict(model='M6',seed=17,steps=[2000,2400,2800,3200],metric_rows=len(actual),
                    max_metric_difference=delta,exact_network_optimizer_rng=True)
        (RESULTS/'s0_replay.json').write_text(json.dumps(values,indent=2)+'\n')


if __name__=='__main__': main()
