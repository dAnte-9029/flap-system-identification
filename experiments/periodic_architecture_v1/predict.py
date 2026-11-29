"""Freeze inference from validation-selected weights, with no future motion inputs."""
import argparse
import json
import torch
import numpy as np
from common import CACHE,OUT
from model import Predictor

def predict(model,task,seed,device):
    root=OUT/"members"/f"{model}_{task}_{seed}"
    done=json.loads((root/"complete.json").read_text())
    ck=torch.load(root/"best.pt",map_location="cpu",weights_only=True)
    assert ck["epoch"]==done["best_epoch"] and ck["score"]==done["best"]
    state=ck["state"];net=Predictor(model,state["mean"],state["scale"])
    net.load_state_dict(state,strict=True);net.to(device).eval()
    val=CACHE/"validation";h=np.load(val/("h"+task+".npy"),mmap_mode="r");u=np.load(val/"u.npy",mmap_mode="r")
    directory=OUT/"predictions";directory.mkdir(exist_ok=True)
    result=[]
    with torch.inference_mode():
        for i in range(0,len(h),256):
            hist=torch.tensor(h[i:i+256],device=device)
            cmds=torch.tensor(u[i:i+256],device=device)
            result.append(net(hist,cmds).cpu().numpy())
    path=np.concatenate(result)
    np.testing.assert_allclose(path[:,0],h[:,-1,:6],atol=2e-6)
    if not np.isfinite(path).all():raise ValueError("nonfinite autonomous path")
    dest=directory/(root.name+".npy");np.save(dest.with_suffix(".tmp.npy"),path)
    dest.with_suffix(".tmp.npy").replace(dest)

if __name__=="__main__":
    import sys
    torch.set_num_threads(2)
    predict(sys.argv[1],sys.argv[2],int(sys.argv[3]),sys.argv[4])
