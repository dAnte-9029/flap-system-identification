"""Freeze inference by A/B stage checkpoint. Long-horizon truth is absent from this entry."""
import json
import numpy as np
import torch
from learner import ExplicitPredictor
from protocol import *
def predict(stage,model,arm,seed,epoch):
    gpu=physical_gpu(model,seed);torch.cuda.set_device(gpu)
    device=torch.device("cuda",gpu)
    checkpoint="epoch_24.pt" if stage=="A24" else f"best_through_{epoch}.pt"
    ck=torch.load(OUT/"members"/f"{model}_{arm}_{seed}"/checkpoint,weights_only=True,map_location="cpu")
    state=ck["state"];net=ExplicitPredictor(model,state["mean"],state["scale"])
    net.load_state_dict(state);net.to(device).eval()
    htask,ytask=ARMS[arm];folder=CACHE/"validation"
    h=np.load(folder/("h"+htask+".npy"),mmap_mode="r")
    initial=np.load(folder/("h"+ytask+".npy"),mmap_mode="r")[:,-1,:6]
    cmd=np.load(folder/"u.npy",mmap_mode="r")
    chunks=[]
    with torch.inference_mode():
        for i in range(0,len(h),256):
            sl=slice(i,i+256)
            chunks.append(net(torch.tensor(h[sl],device=device),torch.tensor(cmd[sl],device=device),torch.tensor(initial[sl],device=device)).cpu().numpy())
    path=np.concatenate(chunks);assert np.isfinite(path).all()
    np.testing.assert_allclose(path[:,0],initial,atol=2e-6)
    dest=OUT/"predictions"/stage;dest.mkdir(exist_ok=True,parents=True)
    np.save(dest/f"{model}_{arm}_{seed}.npy",path)
def main(stage):
    epoch=24 if stage=="A24" else json.loads((OUT/(stage+"_complete.json")).read_text())["epoch"]
    aepoch=json.loads((OUT/"A_complete.json").read_text())["epoch"] if stage=="B" else epoch
    for m in MODELS:
        for s in SEEDS:
            for arm in (["RAW","AVG"] if stage in ("A","A24") else ["B1","AVG"]):
                if stage=="B" and arm=="AVG" and epoch==aepoch:
                    import os
                    dest=OUT/"predictions/B";dest.mkdir(parents=True,exist_ok=True)
                    link=dest/f"{m}_{arm}_{s}.npy"
                    if not link.exists():link.symlink_to(Path("../A")/link.name)
                else:predict(stage,m,arm,s,epoch)
if __name__=="__main__":
    import sys
    main(sys.argv[1])
