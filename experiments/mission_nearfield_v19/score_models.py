"""Evaluate archived full-development predictions and compare within flight and seed."""
import argparse
from pathlib import Path
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'e0'))
from run import AXES, EXP, METRICS, RANGES, SEEDS, V2, array, evaluate, prediction, roster

OUT=HERE/'results'
BANDS={**RANGES, **{str(20*(k+1)):(k,k+1) for k in range(50)}}


def alignment(base,pred,truth):
    """Same physical units within each axis. Positive cosine favors the true residual."""
    delta=pred-base
    target=truth-base
    data=[]
    for band,(lo,hi) in RANGES.items():
        a=delta[:,lo:hi].astype(float)
        b=target[:,lo:hi].astype(float)
        dot=(a*b).sum((0,1))
        sq=(a*a).sum((0,1))
        target_sq=(b*b).sum((0,1))
        den=np.sqrt(sq*target_sq)
        cos=np.divide(dot,den,out=np.full(8,np.nan),where=den>0)
        count=((a!=0)&(b!=0)).sum((0,1))
        sign=np.divide((a*b>0).sum((0,1)),count,out=np.full(8,np.nan),where=count>0)
        for j,ax in enumerate(AXES):
            data.append((band,ax,dot[j],sq[j],target_sq[j],cos[j],sign[j],count[j]))
    return data


def visible(predictions):
    if len(predictions)<=5:
        return predictions
    choices=('V2','joint_direct','joint_prop','frozen_insample_direct','joint_prop_pos')
    return {a:predictions[a] for a in choices if a in predictions}


def lead_figure(averages,label):
    metrics=('speed','rate','position','closure_roll')
    units=('m/s','rad/s','m','rad')
    fig,axes=plt.subplots(2,2,figsize=(10,6),sharex=True,layout='constrained')
    by_arm={a:g for a,g in averages.reset_index().groupby('arm')}
    for name,rows in visible(by_arm).items():
        rows=rows[rows.band.str.isdigit()].copy()
        rows['ms']=rows.band.astype(int)
        rows=rows.sort_values('ms')
        for ax,metric,unit in zip(axes.flat,metrics,units):
            ax.plot(rows.ms,rows[metric],label=name)
            ax.set_ylabel(f'{metric} ({unit})')
    for ax in axes.flat:
        ax.axvline(200,ls=':',color='grey',lw=.8)
        ax.grid(alpha=.25)
    for ax in axes[-1]:ax.set_xlabel('Lead (ms)')
    axes[0,0].legend(fontsize=7)
    fig.savefig(HERE/'figures'/f'{label}_leads.png',dpi=150)
    plt.close(fig)


def plot_example(preds,y,f,seed,label):
    groups=list(f.groupby(['date','flight'],sort=True).indices.values())
    group=groups[len(groups)//2]
    i=group[len(group)//2]
    t=np.arange(1,51)*.02
    fig,axes=plt.subplots(4,2,figsize=(12,11),sharex=True,layout='constrained')
    for j,ax in enumerate(axes.flat):
        ax.plot(np.r_[0,t],y[i,:,j],color='black',lw=1.8,label='observed')
        for name,p in visible(preds).items():
            ax.plot(t,p[i,:,j],label=name,alpha=.8)
        ax.axvline(.20,color='grey',ls=':',lw=.7)
        ax.set_title(AXES[j]);ax.set_ylabel(('rad','rad','m/s','m/s','m/s','rad/s','rad/s','rad/s')[j])
    axes[0,0].legend(fontsize=7)
    for ax in axes[-1]:ax.set_xlabel('Lead (s)')
    fig.suptitle(f"{f.iloc[i].date} · {Path(f.iloc[i].flight).name} · origin {f.iloc[i].t_us} µs · seed {seed}",fontsize=10)
    fig.savefig(HERE/'figures'/f'{label}_wave.png',dpi=150)
    plt.close(fig)


def load(arm,seed,frame,split):
    indices=frame.index.to_numpy()
    if split=='oof':
        assert seed==17
        arr=np.full((len(frame),50,8),np.nan,'f4')
        for fold in range(3):
            with np.load(EXP/'mission_angular_v16/predictions'/f'{V2}_fold{fold}.npz') as archive:
                rows=archive['rows']
                np.testing.assert_array_equal(rows,np.flatnonzero(frame.fold==fold))
                pred=archive['pred'] if arm=='V2' else np.load(HERE/'predictions'/f'{arm}_{seed}_fold{fold}.npy',mmap_mode='r')
                assert pred.shape==(len(rows),50,8)
                arr[rows]=pred
        return arr
    if arm in ('V2','V1','P0'):return prediction(arm,seed)[indices]
    arr=np.load(HERE/'predictions'/f'{arm}_{seed}.npy',mmap_mode='r')
    if arr.shape!=(len(indices),50,8):
        raise ValueError(f'{arm}/{seed}: expected {len(indices)} new_mission rows, got {arr.shape}')
    return arr


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('arms',nargs='+')
    parser.add_argument('--label',default='formal')
    parser.add_argument('--split',choices=['dev','oof'],default='dev')
    parser.add_argument('--seeds',type=int,nargs='+',default=SEEDS)
    parser.add_argument('--pair',action='append',nargs=2,default=[],metavar=('CANDIDATE','REFERENCE'))
    args=parser.parse_args()
    arms=list(dict.fromkeys(['V2',*args.arms]))
    split='dev' if args.split=='dev' else 'train'
    frame=roster(split)
    if split=='dev':
        frame=frame.query("scope=='new_mission'")
    ids=frame.index.to_numpy()
    assert (len(ids),frame.date.nunique(),frame.flight.nunique())==((15727,5,34) if split=='dev' else (32086,12,73))
    yy=array(split+'_y')[ids,25:]
    psi=array(split+'_psi')[ids];pos=array(split+'_pos')[ids]
    rows=[];align=[]
    for seed in args.seeds:
        preds={a:load(a,seed,frame,args.split) for a in arms}
        for name,p in preds.items():
            assert np.isfinite(p).all()
            for (date,flight),ix in frame.groupby(['date','flight']).indices.items():
                key=(name,seed,date,flight,len(ix))
                vals=evaluate(p[ix],yy[ix],pos[ix],psi[ix],BANDS)
                rows.extend((*key,k,*v) for k,v in vals.items())
                if name!='V2':
                    align.extend((*key,*v) for v in alignment(preds['V2'][ix],p[ix],yy[ix,1:]))
        if seed==args.seeds[0]:plot_example(preds,yy,frame,seed,args.label)
    keys=['arm','seed','date','flight','n']
    d=pd.DataFrame(rows,columns=[*keys,'band',*METRICS])
    d.to_parquet(OUT/f'{args.label}_flights.parquet',index=False)
    dates=d.groupby(['arm','seed','band','date'])[METRICS].mean()
    dates.to_parquet(OUT/f'{args.label}_dates.parquet')
    averages=dates.groupby(['arm','band']).mean()
    lead_figure(averages,args.label)
    averages.to_csv(OUT/f'{args.label}_summary.csv')
    a=pd.DataFrame(align,columns=[*keys,'band','axis','dot','correction_sse','target_sse','cosine','sign_accuracy','nonzero'])
    a.to_parquet(OUT/f'{args.label}_residual_alignment.parquet',index=False)
    a.groupby(['arm','seed','date','band','axis'])[['cosine','sign_accuracy']].mean().groupby(['arm','band','axis']).mean().to_csv(OUT/f'{args.label}_alignment_summary.csv')
    pairs=list(dict.fromkeys([(a,'V2') for a in arms if a!='V2']+[tuple(v) for v in args.pair]))
    table=d.set_index(['arm','band','seed','date','flight'])[METRICS]
    all_pairs=[];summaries=[]
    for name,ref in pairs:
        diff=table.loc[name]-table.loc[ref]
        all_pairs.append(diff.reset_index().assign(candidate=name,reference=ref))
        date=diff.groupby(['band','seed','date']).mean()
        mean=date.groupby('band').mean()
        base=table.loc[ref].groupby(['band','seed','date']).mean().groupby('band').mean()
        gains=-100*mean/base
        wins=[(v<0).groupby('band').sum().stack().rename(label) for label,v in [
            ('dates_won',date.groupby(['band','date']).mean()),('seeds_won',date.groupby(['band','seed']).mean()),
            ('flights_won',diff.groupby(['band','flight']).mean())]]
        summary=pd.concat([mean.stack().rename('difference'),gains.stack().rename('gain_pct'),*wins],axis=1)
        summary.index.names=['band','metric']
        summaries.append(summary.reset_index().assign(candidate=name,reference=ref))
    pd.concat(all_pairs).to_parquet(OUT/f'{args.label}_pairs.parquet',index=False)
    pd.concat(summaries).to_csv(OUT/f'{args.label}_pair_summary.csv',index=False)
    check=dates.loc['V2'].xs('all',level='band').mean()
    if tuple(args.seeds)==SEEDS and split=='dev':
        np.testing.assert_allclose(check[['speed','rate','position']],[.352379,.476857,.199004],atol=1e-6)

if __name__=='__main__':main()
