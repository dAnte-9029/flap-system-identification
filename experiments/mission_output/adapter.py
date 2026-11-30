"""Frozen-P0 velocity-only linear adapters with a matched-size output basis."""
from residual import Inputs
from metrics import *

def expand(x,n):
    # Same scalar coefficient count as history/controls, using R2 variables only.
    raw=x[:,:19]
    blocks=[raw,np.tanh(raw),np.sin(raw),np.cos(raw),np.tanh(2*raw)]
    return np.concatenate(blocks,axis=1)[:,:n]

def main():
    weights=np.load(ROOT/'weights/Rlinear_all.npz')
    train=roster('train');inp=Inputs('train',array('oof_P0'))
    ix=train.index.to_numpy()
    k=((np.arange(8)[None,:]*50//8+ix[:,None]*7)%50).ravel();i=np.repeat(ix,8)
    raw=inp.features(i,k)
    x=expand((raw-weights['xm'])/weights['xs'],len(weights['R4']))
    t=(inp.y[i,26+k,2:5]-inp.p[i,k,2:5]-weights['ym'][2:5])/weights['ys'][2:5]
    wt=np.repeat(1/(train.groupby(['date','flight']).idx.transform('size')*train.groupby('date').flight.transform('nunique')).to_numpy(),8)
    wt=wt/wt.sum();mu=(wt@x).astype('f4')
    sd=np.sqrt(wt@((x-mu)**2)).astype('f4').clip(.0001)
    x=(x-mu)/sd
    w=np.linalg.solve((x.T*wt)@x+.001*np.eye(x.shape[1]),(x.T*wt)@t).astype('f4')
    np.savez(ROOT/'weights/velocity_capacity.npz',mu=mu,sd=sd,slope=w)
    frame=roster('dev').query("scope=='new_mission'");rows=[]
    for seed in SEEDS:
        p=array(f'dev_P0_{seed}');obj=Inputs('dev',p)
        for n in ('R2','R3','R4','capacity'):
            pred=p[frame.index].copy()
            for start in range(0,len(frame),256):
                ids=frame.index.to_numpy()[start:start+256]
                z=(obj.features(np.repeat(ids,50),np.tile(np.arange(50),len(ids)))-weights['xm'])/weights['xs']
                if n=='capacity': normalized=((expand(z,len(w))-mu)/sd)@w
                else:
                    slope=weights[n][:,2:5]
                    normalized=z[:,:len(slope)]@slope
                delta=weights['ym'][2:5]+weights['ys'][2:5]*normalized
                pred[start:start+len(ids),:,2:5]+=delta.reshape(-1,50,3)
            rows+=score(pred,'dev',frame,'velocity_'+n,seed)
    df=pd.DataFrame(rows);df.to_csv(RESULT/'adapter_flight.csv.gz',index=False)
    for k,v in zip(('days','summary'),summaries(df)):v.to_csv(RESULT/f'adapter_{k}.csv',index=False)
if __name__=='__main__':main()
