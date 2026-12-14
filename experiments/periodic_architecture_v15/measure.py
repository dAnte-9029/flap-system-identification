"""Reduce native scores on fixed masks to whole flights."""
from replay import *

def context(pop):
    nets,rows=load_models(pop)
    g=Geometry(inputs15(pop))
    out=O/pop
    bound=binding(g,rows)
    assert bound==json.loads((out/'inputs.json').read_text())['binding']
    return g,Cache(pop,bound),nets

def measure(pop):
    g,cache,nets=context(pop)
    out=O/pop
    ids=g.ids;all_ix=np.arange(len(ids));sel=g.selected
    assert sel.any()
    def worker(ms):
        m,s=ms
        other=models[1-models.index(m)]
        frames=[]
        def add(stage,key,metric,v,subset=None):
            if subset is None:subset=np.ones(len(ids),bool)
            if v.ndim==1:v=v[:,None]
            assert len(v)==len(ids) and np.isfinite(v[subset]).all()
            cols=AXES if v.shape[1]==6 else ['norm']
            df=pd.DataFrame(v,columns=cols)
            frame=df[subset].groupby(ids.flight).mean()
            frame['windows']=ids.flight[subset].value_counts()
            frames.append(frame.reset_index().assign(stage=stage,condition=key,metric=metric,model=m,seed=s))
        def fetch(key):
            d=cache.get(m,s,key)
            assert d is not None,(m,s,key)
            return d
        A=fetch('A');arr=A['arr']
        decomp=decompose(g,arr)
        scale=nets[ms].scale[:6].numpy()
        for name in ['B','C','D','reference']:
            add('E23',name,'power',decomp[name]**2)
            add('E23',name,'normalized_norm',np.linalg.norm(decomp[name]/scale,axis=1))
        add('E23','B','reference_diff_sq',(decomp['B']-decomp['reference'])**2)
        add('E23','B','reference_bias',decomp['B']-decomp['reference'])
        add('E23','B','same_sign',(decomp['B']*decomp['reference']>0).astype(float))
        add('E23','B','acute_angle',((decomp['B']*decomp['reference']).sum(1)>0).astype(float))
        for name in 'HNC':add('E24',name,'power',decomp[name]**2,sel)
        add('E24','HN','cross',2*decomp['H']*decomp['N'],sel)
        add('E24','H','reconstruction',decomp['C']**2-decomp['N']**2,sel)
        base=[ch.read(arr,A['dep'])[1] for ch in g.channels]
        sign_responses=[]
        for key in conditions:
            x=A if key=='A' else fetch(key)
            if key in cfg['E22']:
                actual=x['arr'];dep=x['dep']
            else:
                actual=arr.copy();ix=sel if key in cfg['E24'] else all_ix
                actual[ix,51:]=x['arr']
                dep=actual.copy();dep[ix,50]=x['base']
                if key in cfg['E23']:
                    add('E23',key,'delta_first',x['inc'][:,0].astype(float)-A['inc'][:,50])
                    add('E23',key,'delta_first_sq',(x['inc'][:,0].astype(float)-A['inc'][:,50])**2)
                    add('E23',key,'raw_shift_sq',((x['arr'].astype(float)-arr[:,51:])**2).mean(1))
            av=base if key=='A' else [ch.read(actual,dep)[1] for ch in g.channels]
            def reduce(stage,response=False):
                parts=[]
                for ch,v,a in zip(g.channels,av,base):
                    mask=np.ones(len(v),bool) if stage=='E22' else ch.mask[int(stage[-1])-3]
                    parts.append(ch.reduce((v-(a if response else ch.avg))**2,mask))
                return np.column_stack(parts)
            if key in cfg['E22']:add('E22',key,'J',reduce('E22'))
            if key=='A' or key in cfg['E23']:
                add('E23',key,'J',reduce('E23'))
                if key!='A':
                    r=reduce('E23',True)
                    add('E23',key,'avg_shift_sq',r)
                    if key in ['input_C','self_plus','other_minus','other_plus']:sign_responses.append(r)
            if key in ['A','input_C','input_H','input_N']:add('E24',key,'J',reduce('E24'),sel)
        assert len(sign_responses)==4
        add('E23','paired','R',np.mean(sign_responses,0))
        return pd.concat(frames,ignore_index=True)
    with ThreadPoolExecutor(3) as pool:
        frame=pd.concat(pool.map(worker,[(m,s) for s in SEEDS for m in models]),ignore_index=True)
    assert not frame.duplicated(['stage','metric','flight','model','seed','condition']).any()
    frame.to_parquet(out/'flight_seed.parquet',index=False)
    print(pop,len(frame),'flight rows',flush=True)
if __name__=='__main__':measure(sys.argv[1])
