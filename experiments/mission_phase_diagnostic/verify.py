"""Reproduce original float32 scoring; compare with the float64 residual diagnostic."""
import json
import numpy as np
import pandas as pd
import torch
from run import PREVIOUS, OUT, load_net, load_data, physical, rollout, observations
from common import full_scores, groups


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    (_,val),stats=load_data('local','cpu')
    old=pd.read_csv(PREVIOUS/'results/supplement_per_flight.csv').query("model=='koopman' and horizon=='wave'")
    observed=pd.read_csv(OUT/'q_metrics.csv').query("case=='A'")
    original_error=[]; fp64_error=[]
    for (seed,step),ref in old.groupby(['seed','step']):
        net=load_net('koopman',seed,step,stats)
        y=physical(rollout(net,val,val['future']),stats)
        actual=pd.DataFrame(full_scores(y,val,'koopman','logged')).query("horizon=='wave'").set_index('flight').q
        baseline=observed.query('seed==@seed and step==@step').set_index('flight').rmse
        original_error.extend((actual-ref.set_index('flight').q).abs())
        fp64_error.extend((actual-baseline).abs())
    assert max(original_error)<2e-7 and max(fp64_error)<2e-6
    pv,fv=observations(val)
    future=(np.unwrap(pv,axis=1)[:,-1]-pv[:,0])/(2*np.pi)
    measured_change=[np.mean((fv[ix]-future[ix])**2)**.5 for _,ix in groups(val)]
    summary=dict(original_float32_max=max(original_error),diagnostic_float64_max=max(fp64_error),
                 past_measured_mean_to_future_mean_frequency_rmse_hz=np.mean(measured_change))
    (OUT/'verification.json').write_text(json.dumps(summary,indent=2))
    print(summary)


if __name__=='__main__': main()
