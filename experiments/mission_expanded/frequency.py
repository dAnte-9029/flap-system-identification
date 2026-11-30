"""Train-date balanced 50-step frequency fit using sufficient statistics."""
from scipy.optimize import minimize_scalar
from scipy.signal import lfilter
from data import *

def old_clock():
    p=pd.read_csv(HERE.parent/'mission_frequency_timing/results/train_delay_profile.csv')
    return p.loc[p.train_mse.idxmin()].to_dict()

def fit(b,r):
    n=len(r)
    wt=1/(r.date.map(r.date.value_counts()).to_numpy()*r.date.nunique())
    u=b['u'][:,:,2];f=b['phase'][:,:,1]
    x=np.column_stack([np.ones(n),f[:,25],u]).astype('f8');y=f[:,26:].astype('f8')
    xw=x.T*wt
    xx=xw@x;xy=xw@y; yy=(wt[:,None]*y**2).sum()
    ar=np.arange(50);lag=ar[:,None]-ar
    rec=[]
    for delay in range(26):
        def solve(p):
            free=p**(ar+1);intercept=1-free
            kernel=(1-p)*p**np.maximum(lag,0)*(lag>=0)
            j=slice(28-delay,78-delay)
            # Predicted tape = f0 * free + bias * intercept + gain * filtered thrust.
            w11=xx[0,0]*np.dot(intercept,intercept)
            w12=(xx[0,j]@kernel.T)@intercept
            w22=((xx[j,j]@kernel.T)*kernel.T).sum()
            rhs1=(xy[0]-xx[0,1]*free)@intercept
            rhs2=((xy[j]-xx[j,1:2]*free)*kernel.T).sum()
            gain=max(0.,(rhs2-rhs1*w12/w11)/(w22-w12*w12/w11))
            bias=(rhs1-w12*gain)/w11
            mse=(yy-2*np.dot(xy[1],free)+xx[1,1]*np.dot(free,free)-bias*rhs1-gain*rhs2)/50
            return dict(delay=delay,p=p,bias=bias,gain=gain,train_mse=mse)
        sol=minimize_scalar(lambda p:solve(p)['train_mse'],bounds=(0,.999),method='bounded')
        rec.append(min([solve(0.),solve(sol.x),solve(.999)],key=lambda x:x['train_mse']))
    return min(rec,key=lambda x:x['train_mse']),rec

def predict(thrust,origin,model):
    if model is None: hz=np.broadcast_to(origin[:,1:2],(len(origin),50))
    else:
        d=int(model['delay']);p=model['p'];u=thrust[:,26-d:76-d].astype('f8')
        hz=origin[:,1:2]*p**np.arange(1,51)+lfilter([1-p],[1,-p],model['bias']+model['gain']*u,axis=1)
    phi=origin[:,:1]+.02*np.pi*np.cumsum(hz+np.column_stack([origin[:,1],hz[:,:-1]]),axis=1)
    return hz,phi

def main():
    r=rows();sc={'old':initial_stats()};clocks={'old':old_clock()}
    profiles=[]
    for name,sel in [('mission',r[r['mode']==3]),('mixed',r)]:
        b,tr=load(sel[sel.split=='train']);sc[name]=fit_stats(b)
        model,pro=fit(b,tr);clocks[name]=model
        hz,_=predict(b['u'][:,:,2],b['phase'][:,25],model)
        mse=pd.Series(((hz-b['phase'][:,26:,1])**2).mean(1)).groupby(tr.date).mean().mean()
        assert abs(mse-model['train_mse'])<1e-7
        profiles.extend([dict(contract=name,**v) for v in pro])
    (OUT/'stats.json').write_text(json.dumps(sc,indent=2)+'\n')
    (OUT/'clocks.json').write_text(json.dumps(clocks,indent=2)+'\n')
    pd.DataFrame(profiles).to_csv(OUT/'clock_fit.csv',index=False)
    results=[]
    for split,g in r.groupby('split'):
        for key,group in g.groupby('key'):
            b,rr=load(group);phase=b['phase'];origin=phase[:,25]
            obs=np.unwrap(phase[:,25:,0].astype('f8'),axis=1)
            for name,m in dict(hold=None,**clocks).items():
                hz,phi=predict(b['u'][:,:,2],origin,m)
                delta=phi-obs[:,1:]
                for (date,flight,mode),ix in rr.groupby(['date','flight','mode']).groups.items():
                    e=delta[ix];err=hz[ix]-phase[ix,26:,1]
                    def ang(n):return np.abs(np.angle(np.exp(1j*n*e)))*180/np.pi
                    results.append(dict(split=split,date=date,flight=flight,mode=mode,clock=name,n=len(ix),
                           hz_rmse=np.sqrt((err**2).mean()),mean_hz_rmse=np.sqrt((err.mean(1)**2).mean()),
                           span_hz_rmse=np.sqrt(((e[:,-1]/(2*np.pi))**2).mean()),phase1_deg=ang(1).mean(),
                           phase2_deg=ang(2).mean(),end1_deg=ang(1)[:,-1].mean(),end2_deg=ang(2)[:,-1].mean()))
    pd.DataFrame(results).to_csv(OUT/'clock_scores.csv.gz',index=False)
if __name__=='__main__':main()
