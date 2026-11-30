"""Produce report tables and plots from the retained predictions on common support."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from phase_tcn import *
import json

def write(frame,name):
    frame.to_csv(RESULT/f'{name}.csv',index=False)

def summarize_groups():
    g=pd.read_csv(RESULT/'diagnostics_by_group.csv.gz')
    key=['model','seed','step','scenario','scope','field','group']
    cols=AXES+['v_vec','w_vec']+[a+f'_F{i}' for i in (1,2) for a in ('vD','p','q')]
    # One configuration per flight. Within activity tiers the flight is still the unit.
    d=g.groupby(key+['date'])[cols].mean().reset_index()
    t=d.groupby([c for c in key if c!='seed'])[cols].mean().reset_index()
    write(t,'diagnostic_strata')
    kcols=['model','step','scenario','scope']
    b=d[d.field=='config'].copy()
    # Compute overall means directly over flights, avoiding equal weighting of configurations.
    overall=g[g.field=='config'].groupby(kcols+['seed','date'])[cols].mean().groupby(kcols).mean()
    write(overall.reset_index(),'diagnostic_overall')
    norm=d.query("scenario=='normal' and step==4800 and scope=='new_mission' and model in ['P0','P1']")
    idx=['date','seed','field','group']
    paired=norm[norm.model=='P0'].set_index(idx)[cols]-norm[norm.model=='P1'].set_index(idx)[cols]
    write(paired.reset_index(),'strata_paired')
    e=pd.read_csv(RESULT/'G0_events.csv.gz')
    write(e.groupby(['model','step','subset'])[['p','r']].mean().reset_index(),'G0_event_summary')
    t=pd.read_csv(RESULT/'training_rotation_distribution.csv')
    original=set(data.rows().query("cohort=='TRAIN' and split=='train'").flight)
    t['cohort']=np.select([t.flight.isin(original),t.date=='2026-09-06'],['original_five','other_sep6'],default='new_dates')
    cols=[c for c in t if c.endswith(('_rms','_abs95','_rate','_ge11'))]
    write(t.groupby(['cohort','date'])[cols].mean().groupby('cohort').mean().reset_index(),'training_rotation_summary')
    old=pd.read_csv(V10/'results/bands_flight.csv.gz').query("arm=='D0' and scope=='G0' and model in ['Transformerphase','TCN']").copy()
    old['model']='D0_'+old.model
    new=pd.read_csv(RESULT/'bands_flight.csv.gz').query("scope=='G0'")
    write(pd.concat([old,new]).groupby(['model','step','band'])[['p','q','vD']].mean().reset_index(),'G0_band_summary')
    leads=pd.read_csv(RESULT/'lead_rmse.csv.gz')
    key=kcols+['lead']
    line=leads.groupby(key+['seed','date'])[AXES+['v_vec','w_vec']].mean().groupby(key).mean().reset_index()
    write(line,'lead_summary')
    return line

def figures(line):
    d=HOME_DIR/'figures'; names=['P0','P1','P2','P3','P4']
    w=pd.read_csv(RESULT/'waveforms.csv.gz')
    fig,axs=plt.subplots(5,2,figsize=(9,9),sharex=True,layout='constrained')
    for axes,(day,g) in zip(axs,w.groupby('date')):
        for ax,ch,unit in zip(axes,['vD','q'],['m/s','rad/s']):
            for name,clr in [('P0','#c44e52'),('P1','#4c72b0'),('P2','#228060')]:
                t=g[(g.model==name)&(g.step==4800)]
                if t.empty:continue
                if name=='P0':ax.plot(t.lead*.02,t['true_'+ch],color='black',label='Measured',lw=1.3)
                ax.plot(t.lead*.02,t[ch],label=name,color=clr,lw=1.)
            ax.set_ylabel(day[5:]+' '+ch+' ('+unit+')')
    axs[0,0].legend(ncol=4,fontsize=7)
    for ax in axs[-1]:ax.set_xlabel('Lead time (s)')
    fig.savefig(d/'waveforms.png',dpi=150);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(9,3.5),layout='constrained')
    for ax,ch in zip(axs,['vD','q']):
        for name in names:
            x=line.query("scope=='new_mission' and scenario=='normal' and step==4800 and model==@name")
            if not x.empty:ax.plot(x.lead*.02,x[ch],label=name)
        ax.set(xlabel='Lead time (s)',ylabel=ch+' RMSE ('+('m/s' if ch=='vD' else 'rad/s')+')')
    axs[-1].legend(fontsize=8);fig.savefig(d/'lead.png',dpi=150);plt.close(fig)
    t=pd.read_csv(RESULT/'metrics_summary.csv.gz').query("scope=='new_mission' and horizon=='wave' and weighting=='date_equal'")
    fig,ax=plt.subplots(figsize=(6,4),layout='constrained')
    selected=json.loads((RESULT/'selection.json').read_text())['selected']
    for n in [selected,'TransformerD1','TransformerD2']:
        x=t[t.model.eq(n)&t.step.ge(4800)].sort_values('step')
        ax.plot(x.v_vec,x.w_vec,'o-',label=n)
        for row in x.iloc[[0,-1]].itertuples():ax.annotate(str(row.step),(row.v_vec,row.w_vec),fontsize=7)
    ax.set(xlabel='3D velocity RMSE (m/s)',ylabel='3D angular rate RMSE (rad/s)');ax.legend()
    fig.savefig(d/'budget.png',dpi=150);plt.close(fig)

if __name__=='__main__':figures(summarize_groups())
