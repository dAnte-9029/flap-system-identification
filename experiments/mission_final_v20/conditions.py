from evaluation import *
from scipy.signal import detrend
from scipy.fft import rfft,rfftfreq

def features(split,frame):
    ix=frame.index
    y=v16.array(split+'_y')[ix,26:]
    u=v16.array(split+'_u')[ix,26:]
    phase=v16.array(split+'_phase')[ix]
    q=detrend(y[:,:,6],axis=1)
    power=abs(rfft(q,axis=1))**2
    freq=rfftfreq(50,.02)
    band=np.abs(freq-phase[:,1,None])<=1.
    return pd.DataFrame(dict(speed=np.linalg.norm(y[:,:,2:5],axis=-1).mean(1),frequency=phase[:,1],
        amplitude=np.ptp(y[:,:,0],axis=1),abrupt=np.abs(np.diff(y[:,:,5],axis=1)).max(1),
        control=np.ptp(u[:,:,0],axis=1),periodic=(power*band).sum(1)/(power.sum(1)+1e-12),
        difficult=np.linalg.norm(y[:,-1,2:5]-y[:,0,2:5],axis=1)),index=ix)

if __name__=='__main__':
    torch.set_num_threads(1)
    tr=features('train',v16.roster('train'))
    frame=v16.roster('dev').query("scope=='new_mission'")
    f=features('dev',frame)
    limits=tr.quantile([1/3,2/3])
    limits.to_csv(OUT/'condition_limits.csv')
    groups={k:np.searchsorted(limits[k],f[k]) for k in f}
    cases={'ordinary':('amplitude',1),'large':('amplitude',2),'abrupt':('abrupt',2),
        'periodic':('periodic',2),'difficult':('difficult',2)}
    chosen={}
    for case,(key,level) in cases.items():
        subset=f[key][groups[key]==level]
        chosen[case]=int((subset-subset.median()).abs().idxmin())
    frame.loc[list(chosen.values())].assign(condition=list(chosen)).to_csv(OUT/'wave_origins.csv',index_label='row')
    waves=[]
    rows=[]
    obs=v16.array('dev_y')[frame.index,26:]
    for seed in SEEDS:
        for arm in ('Base','V2','Full','dense','AB','BC','AC','wide'):
            p=predictions('dev',arm,seed,None,frame)
            if seed==17:
                for case,idx in chosen.items():
                    i=frame.index.get_loc(idx)
                    for name,arr in [(arm,p[i])]+([('measured',obs[i])] if arm=='Full' else []):
                        waves.extend((case,name,(j+1)*20,*v) for j,v in enumerate(arr))
            for feature,levels in groups.items():
                for level in range(3):
                    for (day,flight),indices in frame.groupby(['date','flight']).indices.items():
                        ii=indices[levels[indices]==level]
                        if len(ii)==0:continue
                        for band,sl in [('near',slice(0,10)),('all',slice(None))]:
                            e=(p[ii,sl]-obs[ii,sl])**2
                            rows.append((seed,arm,feature,level,day,flight,band,len(ii),
                                np.sqrt(e[:,:,2:5].sum(-1).mean()),np.sqrt(e[:,:,5:].sum(-1).mean())))
    pd.DataFrame(rows,columns='seed arm feature level date flight band windows speed rate'.split()).to_parquet(OUT/'conditions.parquet',index=False)
    pd.DataFrame(waves,columns=['case','arm','ms',*v16.AXES]).to_csv(OUT/'waveforms.csv',index=False)
