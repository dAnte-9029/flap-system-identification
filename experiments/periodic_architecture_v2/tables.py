"""Export aligned model, comparator, persistence and three seed contrasts in one table."""
import pandas as pd
import numpy as np
from protocol import *
def main():
    frames=[]
    for stage in ("I","A24","A","B"):
        d=OUT/stage
        pair=pd.read_parquet(d/"paired.parquet")
        kind="RAW_history_gain" if stage=="B" else "direct_AVG_gain"
        keys=["variant","scope","start","horizon","metric"]
        pair=pair[pair.kind==kind].rename(columns={"first":"model","value":"difference"})
        fields=["model",*keys]
        frame=pair[fields+["difference","lo","hi"]].copy()
        seed=pd.read_parquet(d/"paired_seeds.parquet")
        seed=seed[seed.kind==kind].rename(columns={"first":"model"}).pivot(index=fields,columns="seed",values="value")
        seed.columns=["delta_seed_"+str(s) for s in seed.columns]
        frame=frame.join(seed,on=fields,validate="one_to_one")
        metric=pd.read_parquet(d/"metrics.parquet")
        for path,col in ((("B2" if stage=="B" else "RAW_to_AVG"),"first_rmse"),(("B1" if stage=="B" else "AVG"),"second_rmse")):
            one=metric[metric.path==path].set_index(fields).value.rename(col)
            frame=frame.join(one,on=fields,validate="one_to_one")
        hold=metric[metric.path=="slow_hold"].set_index(keys).value.rename("slow_persistence")
        frame=frame.join(hold,on=keys,validate="many_to_one")
        np.testing.assert_allclose(frame.first_rmse-frame.second_rmse,frame.difference,atol=2e-14)
        frame["stage"]=stage
        frame["contrast"]="B2 minus B1" if stage=="B" else "RAW_to_AVG minus AVG"
        frames.append(frame)
    pd.concat(frames,ignore_index=True).to_csv(OUT/"observed_effects.csv",index=False)
if __name__=="__main__":main()
