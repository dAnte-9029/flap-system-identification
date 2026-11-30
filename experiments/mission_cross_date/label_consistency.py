"""Compare recorded observables on the same windows, without changing model labels."""
from support import *

def main():
    rows=[]
    for group,g in roster().groupby(['domain','date','flight']):
        with np.load(CACHE/(g.key.iloc[0]+'.npz')) as data:
            i=g.idx.to_numpy()[:,None]+np.arange(51)
            pf=data['phase'][i].astype('float64')
        phi,hz=pf[:,:,0],pf[:,:,1]
        measured=(np.unwrap(phi,axis=1)[:,-1]-phi[:,0])/(2*np.pi)
        integrated=(.01*(hz[:,1:]+hz[:,:-1])).sum(1)
        gap=integrated-measured
        signed_step=np.angle(np.exp(1j*np.diff(phi,axis=1)))
        rows.append(dict(zip(['domain','date','flight'],group),n=len(i),recorded_hz=integrated.mean(),phase_span_hz=measured.mean(),
                         phase_min=phi.min(),phase_max=phi.max(),backward_grid_fraction=(signed_step<0).mean(),
                         bias_hz=gap.mean(),disagreement_hz=np.sqrt(np.mean(gap**2))))
    pd.DataFrame(rows).to_csv(RESULT/'frequency_label_consistency.csv',index=False)


if __name__=='__main__': main()
