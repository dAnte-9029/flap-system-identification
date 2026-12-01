"""Recheck historical evidence using only the two existing scoped projections."""
import json
import numpy as np
import pandas as pd
from shared import ROOT,V8,POPS
import archives

def run():
    archives.HERE=ROOT
    archives.verify()
    actual=pd.read_csv(ROOT/"identity.csv")
    prior=pd.read_csv(V8/"identity.csv")
    pd.testing.assert_frame_equal(actual,prior)
    print("132 checkpoint hashes, normalization vectors and 264 forecast hashes match Phase VIII")
    records=[]
    for pop in POPS:
        native,official,_=archives.population(pop)
        for row in pd.read_csv(official/"source_identity.csv").itertuples():
            value=archives.digest(native.parents[1]/"source"/row.file)
            assert value==row.projection_sha256
            records.append((pop,row.file,row.rows,row.flights,value))
    pd.DataFrame(records,columns=["population","source","rows","flights","sha256"]).to_csv(ROOT/"data_identity.csv",index=False)
    print("matched",len(records),"scoped source projections")
    cohort=archives.members().query("model in ['gru','tcn'] and arm in ['C1','C2','C3']").copy()
    assert len(cohort)==54
    assert cohort.groupby(["model","arm","seed"]).norm_sha256.nunique().eq(1).all()
    for r in cohort.itertuples():
        stage=json.loads((r.path.parent/"stage_144.json").read_text())
        assert (stage["epoch"],stage["updates"],stage["best_epoch"])==(144,5904,r.epoch)
        np.testing.assert_allclose(stage["best"],r.validation_loss,rtol=1e-12)
    cohort.assign(updates=5904,selection="lowest own-horizon flight-equal native validation loss through epoch 144")[["id","train_steps","seed","epoch","budget_epoch","updates","selection","validation_loss","norm_sha256","sha256"]].to_csv(ROOT/"e8_budget.csv",index=False)
    print("54 selection records matched through 144 epochs and 5904 updates, identical normalization in all 18 triplets")

if __name__=="__main__":run()
