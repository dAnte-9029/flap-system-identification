"""Resolve every unique training run against its own historical best-validation checkpoint."""
import subprocess
import numpy as np
import pandas as pd
import torch
from frozen import *

def main():
    entries=[]
    old_preds=pd.read_csv(V2/"results/evaluation_inputs_sha256.csv").set_index("path")
    def add(phase,m,arm,seed,n,weight,expected,code,epoch,loss,nparams,pred_hash,gpu):
        assert sha(weight)==expected and len(pred_hash)==64
        ck=torch.load(weight,weights_only=True,map_location="cpu")
        assert ck["epoch"]==epoch and np.isclose(ck["score"],loss,rtol=1e-12)
        cfg=json.loads((weight.parent/"config.json").read_text())
        assert cfg["seed"]==seed and cfg["model"]==m and cfg["base"]==code and cfg["parameters"]==nparams
        subprocess.run(["git","cat-file","-e",code+"^{commit}"],cwd=ROOT,check=True)
        mean,scale=[ck["state"][k].numpy().astype("<f4") for k in ("mean","scale")]
        assert len(mean)==len(scale)==(22 if arm.startswith("D") else 16) and (scale>0).all()
        role={"C1":"RAW","C2":"RAW","C3":"AVG","D1":"AVG+Zero","D2":"AVG+Residual"}[arm]
        y="RAW" if arm=="C1" else "AVG"
        entries.append(dict(id=f"{m}_{arm}_{seed}_n{n}",phase=phase,model=m,arm=arm,history=role,initial=y,target=y,
              train_steps=n,train_s=.02*n,seed=seed,epoch=epoch,budget_epoch=144,validation_loss=loss,parameters=nparams,
              weight=str(weight.relative_to(ROOT)),sha256=expected,training_commit=code,device=gpu,uuid=cfg["uuid"],
              norm_sha256=hashlib.sha256(mean.tobytes()+scale.tobytes()).hexdigest(),mean=json.dumps(mean.tolist()),
              scale=json.dumps(scale.tolist()),validation_prediction_sha256=pred_hash))
    for r in pd.read_csv(V2/"results/runs.csv").query("arm!='B2'").itertuples():
        path=f"results/predictions/{r.stage}/{r.model}_{r.arm}_{r.seed}.npy"
        add("II",r.model,{"RAW":"C1","AVG":"C3","B1":"C2"}[r.arm],r.seed,25,V2/r.weight,r.sha256,r.code,r.best_epoch,r.best,r.params,old_preds.loc[path,"sha256"],r.gpu)
    for stage in ("C","D"):
        preds=pd.read_csv(V3/f"results/{stage}_144_artifacts.csv").set_index("weight_sha256")
        for r in pd.read_csv(V3/"results/runs.csv").query("stage==@stage and (train_steps!=25 or stage=='D')").itertuples():
            add("III",r.model,r.arm,r.seed,r.train_steps,ROOT/r.weight,r.sha256,r.code,r.selected_epoch,r.loss,r.params,
                preds.loc[r.sha256,"prediction_sha256"],r.device_index)
    preds=pd.read_csv(V4/"results/E_best_144/weights.csv").set_index("weight_sha256")
    for r in pd.read_csv(V4/"results/runs.csv").query("source=='new'").itertuples():
        add("IV",r.model,r.arm,r.seed,r.train_steps,ROOT/r.best_weight,r.best_sha256,r.code,r.best_epoch,r.best_loss,r.parameters,
            preds.loc[r.best_sha256,"prediction_sha256"],r.gpu)
    frame=pd.DataFrame(entries)
    assert len(frame)==frame.id.nunique()==frame.sha256.nunique()==105
    assert frame.groupby("phase").size().to_dict()=={"II":45,"III":48,"IV":12}
    assert frame.norm_sha256.nunique()==2
    manifest=OUT/"frozen_models.csv"
    payload=frame.to_csv(index=False).encode()
    if manifest.exists() and manifest.read_bytes()!=payload:
        raise ValueError("existing frozen model manifest differs")
    if not manifest.exists():manifest.write_bytes(payload)
    dump(OUT/"model_lock.json",dict(base=BASE,count=105,manifest_sha256=sha(OUT/"frozen_models.csv"),selection="own-horizon minimum validation loss through epoch 144"))
if __name__=="__main__":main()
