"""Read frozen trajectories on the exact V15 support. Never instantiate models."""
import sys
import os
from e25 import *

pop, = sys.argv[1:]
assert pop in pops
if pop=='historical_holdout':
    assert os.getenv('V12_SCOPED')=='yes'
    for name,h in json.loads((O/'locked.json').read_text()).items():
        assert digest(D/name)==h
sys.path.insert(0,str(V))
import replay as v
os.environ.update(MPLCONFIGDIR=str(C/'mpl'),FLAP_PERIODIC_RUN_DIR=str(C))
out = O/pop
root = V/'results'/pop
log = {}
inp = v.inputs15(pop)
g = v.Geometry(inp)
ids = g.ids
saved = json.loads((root/'inputs.json').read_text())
assert v.binding(g,saved['binding']['members'])==saved['binding']
cache = v.Cache(pop,saved['binding'])
cache.root = (ARCH/'cache' if pop=='development' else C)/pop
manifest = pd.read_csv(out/'reused.csv').set_index(['model','seed','condition'],verify_integrity=True)
cycles = pd.read_parquet(root/'cycles.parquet')
pd.testing.assert_frame_equal(g.screen,cycles[g.screen.columns],check_exact=True)
coverage = pd.read_csv(root/'coverage.csv').set_index(['stage','channel'])
support = ids.copy()
for j,ch in enumerate(g.channels):
    channel = 'vw'[j]
    for k,mask in enumerate(ch.mask):
        stage = f'E{23+k}'
        ref = coverage.loc[stage,channel]
        counts = np.add.reduceat(mask,ch.off[:-1])
        ok = counts>0
        np.testing.assert_array_equal(ok,g.selected if k else True)
        assert (mask.sum(),len(mask),ok.sum(),len(ids),ids.flight[ok].nunique())==tuple(
            ref[['points','total','windows','all_windows','flights']])
        if j:
            assert mask.sum()==pops[pop][2+2*k]
        suffix = f'{23+k}_{channel}'
        np.testing.assert_array_equal(cycles['points'+suffix],counts)
        # Check first/last raw and prediction support for every scored row.
        W = ch.W[mask].copy()
        W.eliminate_zeros()
        a,b = W.indices[W.indptr[:-1]],W.indices[W.indptr[1:]-1]
        first = ch.ix[a]+(ch.alpha[a]==1)
        last = ch.ix[b]+(ch.alpha[b]>0)
        cut = g.latest[ch.row[mask],k]
        assert (first>=51).all() and (last<=100).all() and (first*.02>cut).all()
        assert (ch.left[mask]>cut).all() and (ch.tau[a]>cut).all()
        assert not ch.prefix[mask].any() and np.array_equal(ch.row[a],ch.row[b])
        assert np.array_equal(ch.row[a],ch.row[mask])
        left = np.cumsum(counts[ok])-counts[ok]
        right = np.cumsum(counts[ok])-1
        endpoints = dict(points=counts[ok],first=ch.tau[mask][left],last=ch.tau[mask][right],
                         raw_start=ch.tau[a[left]],raw_end=ch.tau[b[right]],
                         node_start=first[left],node_end=last[right])
        for name,vals in endpoints.items():
            support.loc[ok,name+suffix] = vals
        t = endpoints['first']
        compare(log,'first',t,cycles['first'+suffix][ok])
        compare(log,'coverage',[t.min(),np.median(t),t.max()],ref[['first_min','first_median','first_max']].to_numpy(float))
        for i,(lo,hi) in enumerate(zip(ch.off,ch.off[1:])):
            pos = np.floor((ch.tau[lo:hi]*50).clip(0,100))
            valid = (pos>=51)&(pos*.02>g.latest[i,k])&(ch.tau[lo:hi]>g.latest[i,k])
            alt = (ch.left[lo:hi]>=ch.tau[lo:hi][valid][0]) & (not k or g.selected[i])
            assert np.array_equal(alt,mask[lo:hi])
support.to_parquet(out/'support.parquet',index=False)
print(pop,'clock and mask passed',flush=True)

from score import filtered_prediction

flight = sorted(ids.flight.unique())[0]
samples = {}
for trace,rows in ids[ids.flight==flight].groupby('trace'):
    with np.load(inp[0]/(trace+'.npz')) as z:
        d = dict(z)
    for row in rows.itertuples():
        t = d['tw']
        dec = row.decision_us*1e-6
        lo,hi = t.searchsorted([dec,dec+2],'right')
        samples[row.Index] = (t,d['raww'],d['leftw'][lo:hi],lo,hi,dec,d['pubw'])
ch = g.channels[1]
rank = np.cumsum(g.selected)-1


def independent(files,av):
    # V2 cumulative quadrature with separate node lookup, window by window.
    for i,(t,x,left,lo,hi,dec,pub) in samples.items():
        position = ((t[lo:hi]-dec)*50).clip(0,100)
        j = np.searchsorted(np.arange(101),position).clip(1,100)
        raw = {}
        a = files['A']['arr'][i]
        for key,z in files.items():
            sub = key in ['input_H','input_N']
            if sub and not g.selected[i]:
                continue
            if key=='A':
                y,dep = a,z['dep'][i]
            else:
                u = rank[i] if sub else i
                y = np.vstack([a[:51],z['arr'][u]])
                dep = y.copy()
                dep[50] = z['base'][u]
            b = dep[j-1,3:]
            raw[key] = b+(y[j,3:]-b)*(position-(j-1))[:,None]
        pred,truth = filtered_prediction(t,x,left,lo,hi,np.stack(list(raw.values()),1),
                                         dec,pub,np.ones(len(j),bool))
        sl = slice(ch.off[i],ch.off[i+1])
        compare(log,'V2_target',truth,ch.avg[sl],cfg['native'])
        for l,key in enumerate(raw):
            compare(log,'V2_'+key,pred[:,l,:2],av[key][sl],cfg['native'])
        for k,stage in enumerate(['E23','E24']):
            if k and not g.selected[i]:
                continue
            mask = ch.mask[k,sl]
            error = pred[mask,0,:2]-truth[mask,:2]
            shift = {key:pred[mask,list(raw).index(key),:2]-pred[mask,0,:2] for key in cfg[stage]}
            for key,delta in shift.items():
                orig = av['A'][sl][mask]-ch.avg[sl,:2][mask]
                change = av[key][sl][mask]-av['A'][sl][mask]
                compare(log,'point_K',2*error*delta,2*orig*change,cfg['native'])
                compare(log,'point_Delta',(error+delta)**2-error**2,change**2+2*orig*change,cfg['native'])
            if not k:
                i0,b,u = [shift[key] for key in ('input_C','base_C','both_C')]
                r = u-i0-b
                compare(log,'point_path',(error+u)**2-(error+i0)**2-(error+b)**2+error**2,
                        2*i0*b+r*(2*(error+i0+b)+r))


def reduce(value,k):
    windows = pd.DataFrame(ch.reduce(value,ch.mask[k]),columns=axes)
    ok = g.selected if k else np.ones(len(ids),bool)
    assert np.isfinite(windows[ok]).all().all()
    return windows[ok].groupby(ids.flight).mean()


src = original(pop)
table = pd.read_parquet(out/'table.parquet').set_index(['model','seed','condition','axis','flight']).sort_index()
harmonic,paths = [],[]
for m in models:
    for s in seeds:
        files = {}
        av = {}
        for key in conditions:
            item = manifest.loc[m,s,key]
            path,meta = cache.paths(m,s,key)
            assert json.loads(meta.read_text())['sha256']==item.sha256
            z = cache.get(m,s,key)
            assert z is not None and all(np.isfinite(a).all() for a in z.values())
            assert len(z['arr'])==item.windows
            files[key] = z
            if key=='A':
                arr,dep = z['arr'],z['dep']
                corrections = v.decompose(g,arr)
            else:
                ix = g.selected if key in ['input_H','input_N'] else np.ones(len(ids),bool)
                correction = -corrections['C'] if key=='self_plus' else corrections[key[-1]]
                compare(log,'correction',z['correction'],correction[ix])
                arr = files['A']['arr'].copy()
                compare(log,'context',z['context'],arr[ix,50]-(0 if key=='base_C' else correction[ix]),cfg['native'])
                compare(log,'base',z['base'],arr[ix,50]-(correction[ix] if key in ['base_C','both_C'] else 0),cfg['native'])
                arr[ix,51:] = z['arr']
                dep = arr.copy()
                dep[ix,50] = z['base']
            av[key] = ch.read(arr,dep)[1][:,:2].copy()
        independent(files,av)
        e = av['A']-ch.avg[:,:2]
        shift = {key:av[key]-av['A'] for key in labels}
        for k,stage in enumerate(['E23','E24']):
            def old(key,metric='J'):
                return src.loc[stage,key,metric].xs((m,s),level=['model','seed'])
            a = reduce(e**2,k)
            ref = old('A')
            assert a.index.equals(ref.index)
            compare(log,'J_A',a,ref[axes])
            delta = {}
            for key in cfg[stage]:
                d = shift[key]
                moments = dict(A=a,J=reduce((av[key]-ch.avg[:,:2])**2,k),
                               P=reduce(d*d,k),K=reduce(2*e*d,k))
                delta[key] = moments['Delta'] = moments['J']-a
                compare(log,'J',moments['J'],old(key)[axes])
                compare(log,'closure',delta[key],moments['P']+moments['K'])
                if k and key=='input_H':
                    moments['reconstruction'] = reduce_recon = pd.DataFrame(
                        (corrections['C']**2-corrections['N']**2)[g.selected,3:5],
                        columns=axes,index=ids.index[g.selected]).groupby(ids.flight[g.selected]).mean()
                    compare(log,'reconstruction',reduce_recon,old('H','reconstruction')[axes])
                for axis in axes:
                    frame = pd.DataFrame({col:val[axis] for col,val in moments.items()})
                    if k:
                        harmonic.append(frame.assign(model=m,seed=s,axis=axis,condition=key,
                                                     stage=stage,windows=ref.windows))
                    else:
                        truth = table.loc[m,s,key,axis]
                        assert truth.windows.equals(ref.windows)
                        for col in frame:
                            compare(log,'table_'+col,frame[col],truth[col])
            if not k:
                i,b,u = [shift[key] for key in ('input_C','base_C','both_C')]
                r = u-i-b
                terms = dict(T=reduce(2*i*b,0),I=reduce(2*(e+i+b)*r+r*r,0),r2=reduce(r*r,0),
                             net=delta['both_C']-delta['input_C']-delta['base_C'])
                compare(log,'T_plus_I',terms['T']+terms['I'],terms['net'])
                for axis in axes:
                    paths.append(pd.DataFrame({col:z[axis] for col,z in terms.items()}).assign(
                        model=m,seed=s,axis=axis,windows=ref.windows))
        print(pop,m,s,'passed',flush=True)
for name,frames in [('harmonic',harmonic),('path',paths)]:
    df = pd.concat(frames).reset_index()
    assert not df.duplicated(keys+['axis']+(['condition'] if name=='harmonic' else [])).any()
    df.to_parquet(out/(name+'.parquet'),index=False)
dump(out/'native.json',dict(maxima=log,flight=flight,independent_windows=len(samples),
    independent_members=6,mask_match=True,roster_fence=pop=='historical_holdout',missing=[]))
