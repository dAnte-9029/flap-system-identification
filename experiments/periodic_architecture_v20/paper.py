from stats import *
os.environ['MPLCONFIGDIR']=str(LOCAL/'mpl')
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
mpl.rcParams.update({'pdf.fonttype':42,'font.size':9,'axes.spines.top':False,
                     'axes.spines.right':False,'axes.edgecolor':'#b6c0c9',
                     'axes.labelcolor':'#283849','text.color':'#283849',
                     'xtick.color':'#283849','ytick.color':'#283849'})
d=pd.read_csv(R/'development_metrics.csv')
locked=pd.read_csv(R/'selection.csv').query('selected')
colors={T:'#007965',F:'#A22D6B'}
titles={T:'TCN',F:'Transformer'}
main={T:'T27',F:'F27'}
table=[]
fig,ax=plt.subplots(1,2,figsize=(7.25,3.28))
fig.subplots_adjust(left=.095,right=.98,bottom=.27,top=.88,wspace=.49)
left,right=ax
left.axhline(0,color='#97a5af',lw=.9)
left.axvline(0,color='#97a5af',lw=.9)
left.set(xlabel='Horizontal wingbeat mean, A (%)',ylabel='Fixed harmonics, P (%)',xlim=(-10.1,1),ylim=(-5.4,4.15))
left.set_title('(a)  Locked configurations',loc='left',weight='bold')
right.set_title('(b)  Primary vs. original',loc='left',weight='bold')
right.axvline(0,color='#97a5af',lw=.9)
right.set_yticks(range(4,-1,-1),[r'$v_N$ mean',r'$v_E$ mean',r'$v_D$ harm.',r'$q$ harm.','Score G'])
right.set(ylim=(-.55,4.55),xlabel='Change in error (%)')
right.grid(axis='y',color='#edf0f3')
for m in [T,F]:
    color=colors[m]
    sub=d[(d.network==m)&(d.reference==OLD[m])&(d.seed=='avg')].set_index('variant')
    ids=locked[locked.network==m].variant.tolist()
    z=sub.loc[ids]
    table.append(sub.loc[list(dict.fromkeys([OLD[m],'Multi',*ids]))].reset_index())
    a=z.loc[main[m]]
    left.scatter(z.A.iloc[1:],z.P.iloc[1:],s=32,edgecolor=color,facecolor='white',linewidth=1.3,marker='o' if m==T else 's',label=titles[m])
    left.scatter(a.A,a.P,marker='*',s=150,color=color,zorder=4)
    left.annotate(main[m],(a.A,a.P),xytext=(8,-3) if m==T else (-11,-16),textcoords='offset points',color=color,weight='bold')
    x=a[[k+'_pct' for k in C[:4]]+['G']].to_numpy(float)
    y=np.arange(4,-1,-1)+(.15 if m==T else -.15)
    right.hlines(y,0,x,color=color,lw=1.4)
    right.scatter(x,y,s=24,marker='o' if m==T else 's',color=color,zorder=4)
    for u,v in zip(x,y):
        right.text(u-.35 if u<0 else u+.35,v,f'{u:+.1f}',ha='right' if u<0 else 'left',va='center',fontsize=8,color=color)
right.set_xlim(-11.7,3.3)
left.scatter(0,0,marker='+',color='#283849',s=70,zorder=5,label='Original')
left.scatter([],[],marker='*',s=100,color='#283849',label='Primary')
fig.legend(*left.get_legend_handles_labels(),ncol=4,frameon=False,loc='lower center',bbox_to_anchor=(.5,-.004))
fig.savefig(HERE/'candidate.pdf')
fig.savefig(HERE/'candidate.png',dpi=300)
plt.close(fig)
pd.concat(table).to_csv(R/'candidate_table.csv',index=False)
fig,axes=plt.subplots(2,2,figsize=(7.4,5.4),sharey='row',layout='constrained')
for col,m in enumerate([T,F]):
    sub=d[(d.network==m)&(d.seed=='avg')&(d.reference=='Multi')].set_index('variant')
    for row,vs,key,label in [(0,SPAN,'span_ms','Span (ms)'),(1,GAP[m],'nearest_ms','Nearest nonzero lag (ms)')]:
        a=axes[row,col]
        x=[info(m,CONFIG[m][v])[key] for v in vs]
        a.axhline(0,color='#b8c4cc',lw=.8)
        for k,style in zip('APG',['o-','s--','^:']):
            a.plot(x,sub.loc[vs,k],style,color=colors[m],label=k,ms=4)
        a.set_xticks(x)
        a.set_xlabel(label)
        if not col:
            a.set_ylabel('Change vs. Multi (%)')
        if not row:
            a.set_title(titles[m],color=colors[m],weight='bold')
        a.legend(frameon=False,ncol=3,fontsize=8)
fig.savefig(R/'fixed_scans.png',dpi=200)

# Compact confirmation table, in lock order.
rows=[]
for r in locked.itertuples():
    for ref in dict.fromkeys([OLD[r.network],'Multi']):
        sub=d[(d.variant==r.variant)&(d.reference==ref)].set_index('seed')
        rows.append(dict(variant=r.variant,reference=ref,**{
            f'{k}_{s}':sub.loc[s,k] for s in ('29','43','avg') for k in 'APG'}))
pd.DataFrame(rows).to_csv(R/'confirmation.csv',index=False)
