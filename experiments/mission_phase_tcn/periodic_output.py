"""Offline projection of true and predicted motions onto measured-phase harmonics."""
from diagnose import prediction
from phase_tcn import *

def main():
    gpu()
    b,r=dataset('dev')
    phi=b['phase'][:,26:,0].astype('float64')
    trend=np.broadcast_to(np.linspace(-1,1,50),phi.shape)
    design=np.stack([np.ones_like(phi),trend,np.cos(phi),np.sin(phi),np.cos(2*phi),np.sin(2*phi)],-1)
    inverse=np.linalg.pinv(design)
    axes=['vD','p','q']
    y=b['y'][:,26:,4:7]
    reference=inverse@y
    rec=[]
    for model in ('P0','P1','P2','P3','P4'):
        if not checkpoint(model,17,4800).exists():continue
        for seed in SEEDS:
            pred=prediction(model,seed,4800,b)[:,:,4:7]
            coeff=inverse@pred
            for harmonic,s in [(1,slice(2,4)),(2,slice(4,6))]:
                actual=design[:,:,s]@reference[:,s]
                estimate=design[:,:,s]@coeff[:,s]
                target=(actual**2).mean(1)
                error=((actual-estimate)**2).mean(1)
                for (scope0,date,flight),ix in r.groupby(['scope','date','flight']).indices.items():
                    for j,axis in enumerate(axes):
                        denom=target[ix,j].mean()
                        rec.append(dict(model=model,seed=seed,scope=scope0,date=date,flight=flight,axis=axis,
                            harmonic=harmonic,n=len(ix),target_energy=denom,residual_energy=error[ix,j].mean(),
                            fraction_recovered=1-error[ix,j].mean()/denom))
    pd.DataFrame(rec).to_csv(RESULT/'periodic_output.csv.gz',index=False)

if __name__=='__main__':main()
