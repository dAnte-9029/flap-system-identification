"""Frozen conditional forecasts; all member identities and scales come from the V-A lock."""
import argparse
import numpy as np
import pandas as pd
import torch
from frozen import *
from learner import ExplicitPredictor
sys.path.insert(0,str(V3))
from evaluate import evaluate


def main(part, allow_test=False):
    partition_gate(part,allow_test)
    folder=OUT/part
    receipt=json.loads((folder/"construction.json").read_text())
    assert receipt["part"]==part
    lock=json.loads((OUT/"model_lock.json").read_text())
    assert sha(OUT/"frozen_models.csv")==lock["manifest_sha256"] and lock["count"]==105
    models=pd.read_csv(OUT/"frozen_models.csv")
    if not receipt["windows"]:
        dump(folder/"score_status.json",dict(evaluable=False,reason="no admitted native six-axis windows"));return
    cache=LOCAL/part/"native"/part
    predictions=LOCAL/part/"predictions"
    predictions.mkdir(exist_ok=False)
    raw,avg,u=[np.load(cache/(key+".npy"),mmap_mode="r") for key in ("hRAW","hAVG","u")]
    histories={"RAW":raw,"AVG":avg,"AVG+Zero":np.concatenate([avg,np.zeros_like(avg[:,:,:6])],-1),
               "AVG+Residual":np.concatenate([avg,raw[:,:,:6]-avg[:,:,:6]],-1)}
    records=[]
    for r in models.itertuples():
        file=ROOT/r.weight
        assert sha(file)==r.sha256
        state=torch.load(file,weights_only=True,map_location="cpu")["state"]
        np.testing.assert_array_equal(state["mean"].numpy(),json.loads(r.mean))
        np.testing.assert_array_equal(state["scale"].numpy(),json.loads(r.scale))
        gpu=r.device;torch.cuda.set_device(gpu);device=torch.device("cuda",gpu)
        assert str(torch.cuda.get_device_properties(gpu).uuid)==r.uuid
        net=ExplicitPredictor(r.model,state["mean"],state["scale"]);net.load_state_dict(state);net.to(device).eval()
        h=histories[r.history];initial=histories[r.initial][:,-1,:6]
        pieces=[]
        with torch.inference_mode():
            for i in range(0,len(h),256):
                sl=slice(i,i+256)
                pieces.append(net(torch.tensor(h[sl],device=device),torch.tensor(u[sl],device=device),
                                  torch.tensor(initial[sl],device=device)).cpu().numpy())
        path=np.concatenate(pieces)
        assert np.isfinite(path).all() and path.shape==(len(h),101,6)
        np.testing.assert_allclose(path[:,0],initial,atol=2e-6)
        dest=predictions/(r.id+".npy");np.save(dest,path)
        actual=sha(dest)
        if part=="validation":assert actual==r.validation_prediction_sha256,(r.id,actual,r.validation_prediction_sha256)
        records.append(dict(id=r.id,weight_sha256=r.sha256,prediction_sha256=actual))
    pd.DataFrame(records).to_csv(folder/"predictions.csv",index=False)
    for family in ("C","D"):
        sub=models[models.arm.str.startswith(family)]
        pairs=list(sub[["model","seed","train_steps"]].drop_duplicates().itertuples(index=False,name=None))
        def pathfile(stage,epoch,m,a,s,n):
            return predictions/f"{m}_{a}_{s}_n{n}.npy"
        evaluate(family,144,member_pairs=pairs,native_dir=cache,period_file=folder/"periods.parquet",prediction_file=pathfile,
                 destination=folder/family,compare_phase_ii_best=False)
    dump(folder/"score_status.json",dict(evaluable=True,models=len(records),windows=len(h),weight_selection=lock["selection"]))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("part",choices=["validation","test"]);p.add_argument("--authorized-test",action="store_true")
    args=p.parse_args();main(args.part,args.authorized_test)
