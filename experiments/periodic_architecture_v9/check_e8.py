"""Independent contracts for coverage, endpoint extraction and paired estimands."""
import numpy as np
import pandas as pd
from shared import ROOT,POPS
from e8_stats import STRATA,REG,bootstrap

def check_pairing():
    records=[]
    for f in range(4):
        for seed in (17,29,43):
            for steps,offset in ((25,0),(50,2),(100,-1)):
                records.append(("tcn","C2-C3","common_avg_autonomous",100,"q",f,seed,steps,10*f+seed+offset))
    frame=pd.DataFrame(records,columns=STRATA+["flight","seed","train_steps","value"])
    out=bootstrap(frame).query("estimand=='signed'").iloc[0]
    np.testing.assert_allclose(out[["change_05_to_1","lo01","hi01","change_1_to_2","lo12","hi12"]].astype(float),[2,2,2,-3,-3,-3])
    print("PASS: paired differences cancel flight and seed offsets exactly")

def main():
    check_pairing()
    for pop,expected in zip(POPS,[2851,3382]):
        base=ROOT/"e8"
        table=pd.read_parquet(base/f"{pop}_flight_seed_axis.parquet")
        assert not table.duplicated([c for c in table if c!="value"]).any()
        assert np.isfinite(table.value).all()
        for folder in ("diagnostics","native","history"):
            files=list((base/folder/pop).glob("*.parquet"))
            assert set(p.stem for p in files)==set(REG.query("train_steps==50").id)
        for p in (base/"history"/pop).glob("*.parquet"):
            h=pd.read_parquet(p)
            assert h.groupby("flight").windows.first().sum()==expected
            if p.stem.startswith("tcn"):
                expired=h.query("mode=='direct' and step>=50")
                np.testing.assert_array_equal(np.concatenate(expired["values"].to_numpy()),0)
        subset=table.query("end==100 and arm in ['C1','C2','C3'] and measure in ['native_autonomous','native_local','native_auto_minus_local']")
        pivot=subset.pivot(index=["model","arm","seed","flight","axis","train_steps"],columns="measure",values="value")
        np.testing.assert_allclose(pivot.native_autonomous-pivot.native_local,pivot.native_auto_minus_local)
        assert len(pivot)==54*6*(27 if pop=="development" else 28)
        print(pop,"complete 54-member matched matrix, checked native gap, full history support and finite statistics")
if __name__=="__main__":main()
