import sys
import torch
from study import *
from model_data import ExplicitPredictor,features
from build_data import sha
import pandas as pd
def pathfile(stage,epoch,m,arm,s,n):
    if arm in MAPPING and n==25 and epoch==144:
        return OLD/"results/predictions"/("B" if arm=="C2" else "A")/f"{m}_{MAPPING[arm]}_{s}.npy"
    return OUT/"predictions"/stage/str(epoch)/f"{m}_{arm}_{s}_n{n}.npy"
def predict(stage,epoch):
    import time
    dest=OUT/"predictions"/stage/str(epoch);dest.mkdir(parents=True,exist_ok=True);records=[]
    hashes=pd.read_csv(V2/"results/evaluation_inputs_sha256.csv")
    members=reused() if stage=="II" else jobs(stage)+(reused() if stage=="C" else [])
    for m,arm,s,n in members:
        t=time.monotonic();file=snapshot(m,arm,s,n,epoch)
        ck=torch.load(file,weights_only=True,map_location="cpu");state=ck["state"]
        gpu=physical_gpu(m,s);torch.cuda.set_device(gpu);device=torch.device("cuda",gpu)
        net=ExplicitPredictor(m,state["mean"],state["scale"]);net.load_state_dict(state);net.to(device).eval()
        h,init=features("validation",arm);u=np.load(CACHE/"validation/u.npy",mmap_mode="r")
        out=pathfile(stage,epoch,m,arm,s,n)
        legacy=n==25 and arm in MAPPING and epoch==144
        sel=np.arange(min(len(h),256)) if legacy else np.arange(len(h));xs=[]
        with torch.inference_mode():
            for k in range(0,len(sel),256):
                idx=sel[k:k+256]
                hist,command,start=[torch.tensor(a[idx],device=device) for a in (h,u,init)]
                xs.append(net(hist,command,start).cpu().numpy())
        predicted=np.concatenate(xs);assert np.isfinite(predicted).all()
        np.testing.assert_allclose(predicted[:,0],init[sel],atol=2e-6)
        if legacy:
            archived=np.load(out,mmap_mode="r");np.testing.assert_allclose(predicted,archived[sel],atol=2e-6,rtol=2e-6)
        else:np.save(out,predicted)
        actual=sha(out)
        if legacy:
            row=hashes[hashes.path==str(out.relative_to(OLD))]
            assert len(row)==1 and actual==row.sha256.item()
        records.append(dict(model=m,arm=arm,seed=s,train_steps=n,epoch_budget=epoch,selected_epoch=ck["epoch"],selection_loss=ck["score"],weight=str(file),weight_sha256=sha(file),prediction_sha256=actual,seconds=time.monotonic()-t))
    pd.DataFrame(records).to_csv(OUT/f"{stage}_{epoch}_artifacts.csv",index=False)
if __name__=="__main__":predict(sys.argv[1],int(sys.argv[2]))
