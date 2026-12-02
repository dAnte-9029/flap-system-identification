"""Continue the archived context GRU and plain Transformer from 4800 to 8000."""
from fit_final import OUT,v16,trainer
from final_model import build_arm
import pandas as pd
import numpy as np
import torch
fit=v16.fit
def path(name,seed,step):
    if step<=4800:
        original={'GRUcontext':'GRU','Transformer':'Transformer'}[name]
        return OUT.parent/'mission_expanded/weights'/f'D2_{original}_S0_{seed}_{step}.pt'
    return OUT/'weights'/f'{name}_{seed}_{step}.pt'

def main():
    fit.gpu()
    b,r=v16.data('train')
    db,dr=v16.data('dev')
    ids=np.flatnonzero(dr.scope=='new_mission')
    db,dr=trainer.take(db,ids),dr.iloc[ids]
    args=fit.input_args(db)
    predictor=fit.Predictor
    fit.Predictor=lambda net,name:predictor(net,'P0')
    fit.HOME_DIR=OUT
    fit.RESULT=OUT
    fit.checkpoint=path
    records=[]
    def evaluate(model,name,seed,k,b,r,args):
        model.eval()
        pred=trainer.predict(model,b)
        err=(pred-b['y'][:,26:])**2
        for (date,flight),ii in r.groupby(['date','flight']).indices.items():
            e=err[ii].mean((0,1))
            records.append((name,seed,k,date,flight,np.sqrt(e[2:5].sum()),np.sqrt(e[5:].sum())))
        if k==8000:np.save(OUT/'predictions'/f'{name}_{seed}.npy',pred)
    fit.evaluate=evaluate
    for name in ('GRUcontext','Transformer'):
        for seed in v16.SEEDS:
            fit.network=lambda arm:build_arm(arm,seed)
            fit.fit(name,seed,8000,b,r,db,dr,args)
    pd.DataFrame(records,columns='arm seed step date flight speed rate'.split()).to_parquet(OUT/'continued_development.parquet',index=False)
if __name__=='__main__':main()
