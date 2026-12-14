"""Keep all admitted B coefficients, including near-zero amplitudes."""
from setup12 import *

BKEY=['flight','trace','window','channel','cycle']
NAMES=['amplitude_mae','phase_mae_deg','adjacent_coefficient_change_mae']

def polar(a,b):
    angle=np.abs(np.angle(np.exp(1j*(np.angle(b)-np.angle(a)))))*180/np.pi
    radial=(abs(a)-abs(b))**2
    tangential=2*(abs(a)*abs(b)-(a*b.conj()).real)
    return angle,radial,tangential,strict(abs(a-b)**2,radial+tangential)


def load_coeff(pop,label):
    base=LOCAL/pop
    keys=pd.read_parquet(base/(label+'_keys.parquet'))
    coeff=np.load(base/(label+'_coeff.npy'))
    assert len(coeff)==len(keys)
    if label=='old':
        d=anchored(pop)
        blocks=[]
        for row in pd.read_csv(d/'coefficient_index.csv').itertuples():
            b=pd.read_parquet(d/row.file,columns=BKEY[1:]+['B_coeff'])
            assert len(b)==row.records and b.window.iat[0]==row.first_window
            blocks.append(b.assign(flight=row.first_window.rsplit(':',3)[0]))
        archive=aligned(pd.concat(blocks),BKEY,keys.itertuples(index=False,name=None))
        ref=np.stack(archive.B_coeff).reshape(coeff.shape)
        # The released arrays are single precision. Use the original bits for E12.
        np.testing.assert_allclose(ref,coeff,atol=TOL['identity'],rtol=0)
        coeff=ref
    else:
        pd.testing.assert_frame_equal(keys,pd.read_parquet(base/'old_keys.parquet'))
        strict(coeff[:,:,:,0],np.load(base/'old_coeff.npy',mmap_mode='r')[:,:,:,0])
    return keys,coeff[:,:,0].astype(float)+1j*coeff[:,:,1].astype(float)


def reduce_windows(ids,x):
    return pd.DataFrame(x).groupby(ids).mean().mean().values


def summarize(pop,label,members):
    keys,coef=load_coeff(pop,label)
    cutfile=RES/'amplitude_cuts.json'
    create=pop==DEV and label=='old'
    cuts={} if create else json.loads(cutfile.read_text())
    nearfile=RES/'near_zero.json'
    near={} if create else json.loads(nearfile.read_text())
    errors=[];obs=[];strata=[]
    worst=0.
    for ch in 'vw':
        select=(keys.channel==ch).to_numpy()
        g=keys[select].reset_index(drop=True)
        z=coef[select]
        for j,h in itertools.product(range(3),range(3)):
            axis=AXES[j+3*'vw'.index(ch)]
            name=axis+str(h+1)
            if create:
                cuts[name]=np.quantile(abs(z[:,h,0,j]),CFG['amplitude_dev_quantiles']).tolist()
                near[name]=.05*float(np.median(abs(z[:,h,0,j])))
            lower,q1,q2=cuts[name]
            eps=near[name]
            for f,ix in g.groupby('flight').indices.items():
                win=g.window.values[ix]
                adj=(np.diff(g.cycle.values[ix])==1)&(win[1:]==win[:-1])
                assert adj.any()
                c=z[ix,h,:,j]
                a,b=c[:,:1],c[:,1:]
                angle,rad,phase,err=polar(a,b)
                worst=max(worst,err)
                def avg(v):return reduce_windows(win,v)
                def change(v):return reduce_windows(win[1:][adj],abs(np.diff(v,axis=0)[adj]))
                # Vectorized window means, with each window receiving equal weight.
                stats=np.stack([abs(abs(b)-abs(a)),angle,abs(b-a)**2,rad,phase],2)
                table=avg(stats.reshape(len(win),-1)).reshape(len(members),-1)
                delta=change(b-a)
                amp=abs(c)
                means=avg(np.column_stack((amp,amp<eps))).reshape(2,-1)
                resultant=abs(pd.DataFrame(np.exp(1j*np.angle(a))).groupby(win).mean()).mean().iloc[0]
                obs.append((f,axis,h+1,means[0,0],resultant,change(a)[0],means[1,0]))
                for i,m in enumerate(members):
                    errors.append((f,axis,h+1,m,*table[i],delta[i]))
                bands=np.searchsorted([q1,q2],abs(a[:,0]))
                for k,mask in [('all',np.ones(len(win),bool)),('low',bands==0),('middle',bands==1),('high',bands==2)]:
                    if not mask.any():continue
                    amp_sel=amp[mask]
                    frame=np.column_stack((amp_sel,amp_sel<eps,amp_sel<lower,angle[mask]))
                    val=reduce_windows(win[mask],frame)
                    m=len(members)+1
                    # Percentiles are calculated within each window, then averaged.
                    qs=pd.DataFrame(amp_sel).groupby(win[mask]).quantile([.05,.5,.95]).groupby(level=1).mean().values
                    for i,member in enumerate(['truth',*members]):
                        strata.append((f,axis,h+1,k,member,mask.sum(),len(set(win[mask])),
                            val[i],*qs[:,i],val[i+m],val[i+2*m],val[i+3*m-1] if i else np.nan))
    if create:
        dump(cutfile,cuts)
        dump(nearfile,near)
    out=RES/pop
    stage=12 if label=='old' else 14
    df=pd.DataFrame(errors,columns=['flight','axis','order','member',*NAMES[:2],'complex_mse','amplitude_sq','phase_weighted',NAMES[2]])
    truth=pd.DataFrame(obs,columns=['flight','axis','order','amplitude','phase_resultant','adjacent','near_zero'])
    if stage==12:
        truth.to_csv(out/'truth_harmonics_flight.csv',index=False)
        df0=pd.read_parquet(anchored(pop)/'coefficient_flight.parquet').query("fit=='B'")
        keys=['flight','axis','order','member']
        check=df0.pivot(index=keys,columns='metric',values='mean')[NAMES].sort_index()
        compare=df.set_index(keys)[NAMES].sort_index()
        assert check.index.equals(compare.index)
        worst=max(worst,strict(compare,check))
    df.to_parquet(out/f'e{stage}_harmonics_flight.parquet',index=False)
    idx=['axis','order','band','member']
    dist=pd.DataFrame(strata,columns=['flight',*idx,'beats','windows','amplitude','q05','median','q95','near_zero','below_dev_p05','phase_deg'])
    dist.to_parquet(out/f'e{stage}_strata_flight.parquet',index=False)
    dist.groupby(idx).mean(numeric_only=True).join(dist.groupby(idx).size().rename('flights')).to_csv(out/f'e{stage}_strata.csv')
    return df,worst
