"""Frequency-following DCT bands for the matched Transformer pair (scoring only)."""
import runpy
from pathlib import Path
v9=runpy.run_path(str(Path(__file__).resolve().with_name('evaluate.py')))
import torch
from catalog import *
from support import *


@torch.inference_mode()
def main():
    nets,stats,_=v9['locked_models']()
    rows=[]; rate_rows=[]
    ro=roster()
    for (domain,date,flight),g in ro[ro.domain!='TRAIN'].groupby(['domain','date','flight']):
        with np.load(CACHE/(g.key.iloc[0]+'.npz')) as z:c=dict(z)
        sums={}; rate_sse=np.zeros(2)
        for start in range(0,len(g),256):
            sel=g.idx.to_numpy()[start:start+256]
            h,u,o,psi,_=inputs(c,sel,stats)
            truth,_,observed=labels(c,sel,psi)
            h,u,o=map(v9['to_gpu'],[h,u,o])
            _,angle=v9['clock'](nets['Transformerphase',17].clock,h,u,o)
            origin=o.cpu().numpy()
            measured=np.unwrap(np.column_stack([origin[:,0],observed[:,:,0]]).astype('float64'),axis=1)
            target=(measured[:,-1]-measured[:,0])/(2*np.pi)
            modeled=(angle[:,-1]-origin[:,0])/(2*np.pi)
            rate_sse+=[np.square(modeled-target).sum(),np.square(origin[:,1]-target).sum()]
            for name in ['Transformer','Transformerphase']:
                for seed in SEEDS:
                    pred=nets[name,seed](h,u,o).cpu().numpy()
                    err=pred[:,:,[4,6]]-truth[:,:,[4,6]]
                    power=np.square(dct(err,axis=1,norm='ortho')).astype('float64')/50
                    f=observed[:,:,1].mean(1)
                    for j,harm in enumerate([1,2]):
                        bins=np.abs(np.arange(50)[None,:]*.5-harm*f[:,None])<=1.
                        key=(name,seed,j)
                        sums[key]=sums.get(key,0.)+(bins*power[:,:,j]).sum()
        for index,kind in enumerate(['thrust_clock','frequency_hold']):
            rate_rows.append(dict(domain=domain,date=date,flight=flight,clock=kind,n=len(g),phase_span_mean_hz_rmse=np.sqrt(rate_sse[index]/len(g))))
        for (m,s,j),v in sums.items():
            rows.append(dict(domain=domain,date=date,flight=flight,model=m,seed=s,axis=['vD','q'][j],
                       harmonic=j+1,width_hz=1.,n=len(g),mse=v/len(g)))
    pd.DataFrame(rate_rows).to_csv(RESULT/'clock_phase_span_flight.csv.gz',index=False)
    df=pd.DataFrame(rows)
    df.to_csv(RESULT/'phase_locked_bands_flight.csv.gz',index=False)
    ix=['domain','date','axis','seed']
    d=df.groupby(ix+['model']).mse.mean().unstack()
    d['gain']=d.Transformer-d.Transformerphase
    d.to_csv(RESULT/'phase_locked_bands_date.csv')


if __name__=='__main__':main()
