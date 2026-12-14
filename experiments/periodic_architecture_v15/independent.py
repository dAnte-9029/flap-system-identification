"""Independent clock threshold proof, direct piecewise quadrature and V2 score checks."""
from replay import *
from score import filtered_prediction
from collections import defaultdict

def direct(t,y,T,end):
    left=end-T;begin=max(left,0.)
    a=np.searchsorted(t,begin,'right')-1
    b=np.searchsorted(t,end,'left')
    def val(x,j):return y[j]+(y[j+1]-y[j])*((x-t[j])/(t[j+1]-t[j]))
    v=np.vstack([val(begin,a),y[a+1:b],val(end,b-1)])
    return np.trapz(v,np.r_[begin,t[a+1:b],end],axis=0)/T

def alternate(t,left,cut):
    # All interpolation and beat weights are nonnegative. The eligible raw knots
    # form a suffix. An AVG row is valid iff its lower edge reaches that suffix.
    position=np.clip(t*50,0,100)
    first=np.floor(position).astype(int)
    ok=(first>50)&(first*.02>cut)&(t>cut)
    assert ok.any() and np.diff(ok.astype(int)).min()>=0
    return left>=t[np.flatnonzero(ok)[0]]

def mutation(inp,nets):
    subset=list(inp)
    subset[1]=subset[1].iloc[:32];subset[2]=subset[2][:32];subset[3]=subset[3][:32]
    g=Geometry(subset)
    idx=np.flatnonzero(g.selected)
    ref={}
    for m in models:
        A=continuous(nets[m,17],g,np.arange(len(g.ids)),'A')['arr']
        ref[m]=A,decompose(g,A),prefix(nets[m,17],g,idx)
    # Substitute the underlying motion and derive late truth and AVG again.
    # The final allowed neighbor stays fixed for each window.
    for ch in g.channels:
        bad=ch.tau>g.latest[ch.row,1]
        ch.raw[bad]+=123.
        ch.avg=ch.W@ch.raw+ch.prefix
    g.truth[:,51:]+=123
    for m in models:
        A,a,pre=ref[m]
        b=decompose(g,A)
        for key in 'BCDHN':
            strict(a[key],b[key])
            strict(branch(nets[m,17],pre,'input_'+key,a[key][idx])['arr'],
                   branch(nets[m,17],pre,'input_'+key,b[key][idx])['arr'])
        fake=A.copy();fake[:,:51]=9999
        for ch in g.channels:
            for mask in ch.mask:
                strict(ch.read(fake,fake)[1][mask],ch.read(A,A)[1][mask])
    return len(idx)

def audit(pop):
    out=O/pop
    inp=inputs15(pop)
    native,ids,history,u,clock,prov=inp
    nets,rows=load_models(pop)
    saved=json.loads((out/'inputs.json').read_text())['binding']
    assert saved['data']==sha(json.dumps(prov,sort_keys=True).encode()) and saved['members']==rows
    for name,h in saved['code'].items():assert digest(D/name)==h
    cache=Cache(pop,saved)
    clocks15=np.load(out/'clock.npz')
    assert np.array_equal(clocks15['window'],ids.window)
    stamps=clocks15['stamps']
    screen=pd.read_parquet(out/'cycles.parquet')
    assert np.array_equal(screen.window,ids.window)
    sel=screen.cycles.ne('').to_numpy()
    cuts=np.zeros((len(ids),2))
    masks=[[None]*len(ids) for _ in range(2)]
    flight=ids[sel].groupby('flight').size().sort_values().index[len(ids.flight.unique())//2]
    ix=np.flatnonzero(ids.flight==flight)
    sample={}
    for tr,df in ids.groupby('trace'):
        with np.load(native/(tr+'.npz')) as z:d=dict(z)
        et=clock[df.flight.iloc[0]][0]
        for r in df.itertuples():
            i=r.Index;dec=r.decision_us*1e-6
            cut=max(t[t.searchsorted(dec+1)] for t in [d['tv'],d['tw']])
            cuts[i]=cut-dec,max(cut,et[et.searchsorted(dec+1)])-dec
            for j,ch in enumerate('vw'):
                t=d['t'+ch];x=d['raw'+ch]
                lo,hi=t.searchsorted([dec,dec+2],side='right')
                tau=t[lo:hi]-dec;left=d['left'+ch][lo:hi]
                masks[j][i]=np.stack([alternate(tau,left-dec,cuts[i,k])&(sel[i] or k==0) for k in [0,1]])
                if r.flight==flight:sample[i,j]=(t,x,lo,hi,dec,tau,left,d['pub'+ch],d['phi'+ch][lo:hi])
    mask_hash=sha(b''.join(a.tobytes() for a in [sel,cuts,stamps[:,:,:,0],*[np.concatenate(x,axis=1) for x in masks]]))
    assert mask_hash==saved['mask']
    assert np.array_equal(alternate(np.arange(101)*.02,np.arange(101)*.02,1.),np.arange(101)>=51)
    # An exact arrival at 1.00 s must not read the changed departure at node 50.
    probe=SimpleNamespace(row=np.zeros(3,int),ix=np.array([49,50,50]),alpha=np.array([1.,.5,1.]),
                          W=np.eye(3),prefix=np.zeros((3,3)),sl=slice(0,3))
    yy=np.repeat(np.arange(101,dtype=float)[None,:,None],3,axis=2)
    dd=yy.copy();dd[:,50]+=100
    strict(Channel.read(probe,yy,dd)[1][:,0],[50,100.5,51])
    test=mutation(inp,nets)
    table=pd.read_parquet(out/'flight_seed.parquet')
    selected=np.flatnonzero(sel);mapping=dict(zip(selected,range(len(selected))))
    differences=defaultdict(float)
    exact=cross=0
    for m in models:
        # All routes and both clocks on one entire flight, with all nominal conditions.
        files={}
        for key in conditions:
            z=cache.get(m,17,key);assert z is not None
            subset=[mapping[i] for i in ix if sel[i]] if key in cfg['E24'] else ix
            files[key]={k:v[subset] for k,v in z.items()}
        base=files['A']
        def score_reference(y,dep,tau,sl):
            pos=np.minimum(tau*50,100)
            right=np.searchsorted(np.arange(101),pos,side='left').clip(1,100)
            b=dep[right-1,sl]
            return b+(y[right,sl]-b)*(pos-right+1)[:,None]
        accum=defaultdict(list)
        for loc,i in enumerate(ix):
            a=base['arr'][loc];nodes=np.arange(101)*.02
            for j in [0,1]:
                t,x,lo,hi,dec,tau,left,pub,phi=sample[i,j];sl=slice(j*3,j*3+3)
                truth=np.column_stack([np.interp(dec+nodes,t,col) for col in x.T]).astype('f')
                truth[0]=history[i,-1,sl]
                for key in 'BCD':
                    z=files[key];err=z['arr'][loc,:,sl].astype(float)-truth
                    for k in [1,7,25,50,63,99]:
                        avg=direct(nodes,err,stamps[i,k,j,0],nodes[k])
                        c={'B':avg,'C':err[k]-avg,'D':err[k]}[key]
                        differences['continuous']=max(differences['continuous'],strict(c,z['corr'][loc,k,sl]))
                        np.testing.assert_array_equal((z['arr'][loc,k,sl]-c).astype('f'),z['dep'][loc,k,sl])
                valid=masks[j][i]
                raw=[];keys=[]
                for key,z in files.items():
                    if key in cfg['E24'] and not sel[i]:continue
                    if key in cfg['E22']:
                        y=z['arr'][loc];dep=z['dep'][loc]
                    else:
                        k=loc if key not in cfg['E24'] else sel[ix[:loc]].sum()
                        y=np.concatenate([a[:51],z['arr'][k]])
                        dep=y.copy();dep[50]=z['base'][k]
                    raw.append(score_reference(y,dep,tau,sl));keys.append(key)
                raw=np.stack(raw,axis=1)
                avg,target=filtered_prediction(t,x,left,lo,hi,raw,dec,pub,np.ones(len(tau),bool))
                exact+=int(np.sum(tau*50==np.round(tau*50)))
                cross+=int(np.sum((left<=dec+1)&(tau>1)))
                if sel[i]:
                    indices=np.flatnonzero(np.isin(np.floor(phi/(2*np.pi)).astype(int),list(map(int,screen.cycles.iat[i].split(',')))))
                    assert tau[indices].max()<=1
                    mat=design(phi[indices],3)
                    yy=(raw[:,0]-x[lo:hi])-(avg[:,0]-target)
                    h=design(np.array([screen.phase.iat[i]]),3)@np.linalg.lstsq(mat,yy[indices],rcond=None)[0]
                    differences['harmonic']=max(differences['harmonic'],strict(h[0],files['input_H']['correction'][sel[ix[:loc]].sum(),sl]))
                for l,key in enumerate(keys):
                    sq=(avg[:,l]-target)**2
                    if key in 'ABCD':accum['E22',key,j].append(sq.mean(0))
                    if key in cfg['E23'] or key=='A':accum['E23',key,j].append(sq[valid[0]].mean(0))
                    if sel[i] and key in ['A','input_C','input_H','input_N']:accum['E24',key,j].append(sq[valid[1]].mean(0))
        truth=table.query('model==@m and seed==17 and flight==@flight and metric=="J"').set_index(['stage','condition'])
        for (stage,key),r in truth.iterrows():
            obs=np.concatenate([np.mean(accum[stage,key,j],0) for j in range(2)])
            differences[stage]=max(differences[stage],strict(obs,r[AXES].values.astype(float)))
    report=dict(maxima=dict(differences),mask_match=True,sentinel=True,changed_labels_windows=test,flight=flight,
                observed_exact=exact,crossing_points=cross,synthetic_exact=True)
    dump(out/'native_check.json',report)
    print(pop,report)
if __name__=='__main__':audit(sys.argv[1])
