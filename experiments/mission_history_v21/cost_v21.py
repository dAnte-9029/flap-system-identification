"""Single-window end-to-end latency, including clock and physical scaling."""
import time
import numpy as np
import pandas as pd
import torch
from analyze_v21 import OUT,load,support,arrays,args

@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    _,r=support(None)
    batch=args(arrays('dev'),r.index.to_numpy()[:1])
    rec=[]
    for enc in ('GRU','TCN','MLP'):
        for cell in ('C','AC','BC','ABC'):
            arm=enc+'-'+cell
            for s in (17,23,42):
                m=load(arm,s,None)
                net=m.net
                hist=(net.enc if hasattr(net,'enc') else net.base.enc if hasattr(net.base,'enc') else net.base.base.enc)
                for device in ('cpu','cuda'):
                    m.to(device)
                    inp=[None if x is None else x.to(device) for x in batch]
                    for _ in range(20): m(*inp)
                    if device=='cuda': torch.cuda.synchronize()
                    times=[]
                    for _ in range(100):
                        start=time.perf_counter_ns()
                        m(*inp)
                        if device=='cuda': torch.cuda.synchronize()
                        times.append((time.perf_counter_ns()-start)/1e6)
                    rec.append((arm,s,device,sum(p.numel() for p in hist.parameters()),sum(p.numel() for p in net.parameters()),sum(p.numel() for p in net.parameters() if p.requires_grad),*np.percentile(times,[50,95])))
    pd.DataFrame(rec,columns='arm seed device encoder_params parameters trainable median_ms p95_ms'.split()).to_csv(OUT/'tables/cost.csv',index=False)

if __name__=='__main__': main()
