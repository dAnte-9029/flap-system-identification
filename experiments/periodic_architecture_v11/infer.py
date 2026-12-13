"""Two factual memory paths. Each frozen encoder.step returns a fresh cache or immutable MLP code."""
import sys
from core import *
sys.path.insert(0,str(V8))
import diagnostics as diag
import torch


def dual(net,h,u,x):
    ml=net.encoder.initialize(h,u.size(1))
    ma=net.encoder.initialize(h,u.size(1))
    path=[x[:,0]]
    rows=[]
    for k,cmd in enumerate(u.unbind(1)):
        def call(state,mem):
            z,next_mem=net.encoder.step(torch.cat((state,cmd),1),mem)
            return .1*net.increment(z),next_mem
        # No in-place mutations in the five V1 backbones. Discard both crossed returns.
        al,_=call(path[-1],ml)
        la,_=call(x[:,k],ma)
        ll,ml=call(x[:,k],ml)
        aa,ma=call(path[-1],ma)
        path.append(path[-1]+aa)
        rows.append((ll,al,la,aa))
    return [torch.stack(col,1) for col in (*zip(*rows),path)]


class Clock:
    """Contiguous native points, with a reduction boundary for each window."""
    def __init__(self,rows):
        lengths=[len(row[0]) for row in rows]
        self.win=np.repeat(np.arange(len(rows)),lengths)
        self.start=np.cumsum([0]+lengths[:-1])
        self.n=np.array(lengths)[:,None]
        ix,a,t,self.y=map(np.concatenate,zip(*rows))
        self.ix=ix
        self.alpha=a[:,None]
        self.ends=np.searchsorted(np.array(CFG['E10']['ends'])+1e-10,t)
        assert self.ends.max()<=3
        self.seg=np.r_[0,np.flatnonzero((np.diff(self.ends)!=0)|(np.diff(self.win)!=0))+1]
        assert len(self.seg)==4*len(rows)
        self.count=np.diff(np.r_[self.seg,len(ix)])[:,None]

    def project(self,path,reference=None):
        left=(path if reference is None else reference)[self.win,self.ix]
        return left+(path[self.win,self.ix+1]-left)*self.alpha

    def mean(self,x):
        return np.add.reduceat(x,self.start,axis=0)/self.n

    def score(self,path):
        sq=(self.project(path)-self.y)**2
        parts=np.add.reduceat(sq,self.seg,axis=0)/self.count
        return np.concatenate([self.mean(sq)[:,None],parts.reshape(-1,4,3)],1)


def treatments():
    for ax in CFG['E10']['axes']:
        for sh in [0,*CFG['E10']['shifts']]:
            yield ax,.25,sh
        if ax in ('q','vD'):
            yield ax,.10,0


def tag(ax,dose,sh):
    return f'{ax}_{round(dose*100)}_{sh}'


def check_max(checks,k,diff):
    err=float(np.max(abs(diff)))
    assert np.isfinite(err)
    checks[k]=max(checks.get(k,0.),err)
    return err


@torch.inference_mode()
def batch(net,data,sl,archive,checks,low,high):
    raw,avg,commands,truth,rows=data
    raw,avg=raw[sl],avg[sl]
    clocks=[Clock(r[sl]) for r in rows]
    h,u,x=[torch.from_numpy(v).to(net.mean.device) for v in (raw,commands[sl],truth[sl])]
    mean,scale=net.mean[:6],net.scale[:6]
    uh=(u-net.mean[6:10])/net.scale[6:10]
    *incs,auto=dual(net,(h-net.mean)/net.scale,uh,(x-mean)/scale)
    baseline=(auto*scale+mean).cpu().numpy()
    atol,rtol=TOL['forecast']
    check_max(checks,'forecast',baseline-archive)
    np.testing.assert_allclose(baseline,archive,atol=atol,rtol=rtol)
    ll,al,la,aa=[v.cpu().numpy().astype(float)*scale.cpu().numpy() for v in incs]
    x=x.cpu().numpy().astype(float)
    s,terms,err=node_terms(ll,x)
    a=integrate(aa,x)
    l=np.concatenate([x[:,:1],x[:,:-1]+ll],axis=1)
    check_max(checks,'fp32_vs_integral',a-baseline)
    np.testing.assert_allclose(a,archive,atol=atol,rtol=rtol)
    check_max(checks,'integral_vs_archive',a-archive)
    check_max(checks,'node_identity',err)
    parts=feedback(ll,al,la,aa)
    check_max(checks,'increments',parts['current']+parts['memory']-(aa-ll))
    check_max(checks,'cumulative',(parts['current']+parts['memory']).cumsum(1)-(a-s)[:,1:])
    if type(net.encoder).__name__=='MLPBackbone':
        assert not parts['memory'].any()
        checks['mlp_memory']=0.
    result={}
    for name,y in parts.items():
        result[name+'_step_sq']=(y*y).mean(1)
        result[name+'_step_mean']=y.mean(1)
    for name,y in terms.items():
        result[name+'_nodes']=y.mean(1)
        result[name+'_last']=y[:,-1]
    excess=np.maximum(0,np.maximum(s[:,1:]-high,low-s[:,1:]))
    result['outside_fraction']=(excess>0).mean(1)
    result['outside_max']=excess.max(1)
    result['outside_first']=np.where(excess.max(1)>0,(excess>0).argmax(1)+1,0)
    result['outside_peak']=np.where(excess.max(1)>0,excess.argmax(1)+1,0)
    result['outside_value']=np.take_along_axis(s[:,1:],excess.argmax(1)[:,None,:],1)[:,0]
    native={}
    for j,c in enumerate(clocks):
        ax=slice(3*j,3*j+3)
        el=c.project(l[:,:,ax],x[:,:,ax])-c.y
        es=c.project(s[:,:,ax])-c.y
        ea=c.project(a[:,:,ax])-c.y
        f=ea-es
        cur=c.project(integrate(parts['current'][:,:,ax],np.zeros_like(x[:,:1,ax])))
        mem=c.project(integrate(parts['memory'][:,:,ax],np.zeros_like(x[:,:1,ax])))
        check_max(checks,'projected_feedback',cur+mem-f)
        values=dict(L=c.mean(el**2),S=c.mean(es**2),A=c.mean(ea**2),
                    feedback_sq=c.mean(f*f),feedback_cross=c.mean(2*es*f))
        check_max(checks,'native_identity',values['A']-values['S']-values['feedback_sq']-values['feedback_cross'])
        # Symmetric split of the feedback MSE change, plus both substitution orders.
        for key,val in parts.items():
            v=c.project(integrate(val[:,:,ax],np.zeros_like(x[:,:1,ax])))
            values[key+'_sq']=c.mean(v*v)
            values[key+'_signed']=c.mean(v*(ea+es))
        for order in ['current','memory']:
            complement='memory' if order=='current' else 'current'
            for suffix,other in [('', ''),('_first','_last')]:
                check_max(checks,'signed_identity',values[order+suffix+'_signed']+
                          values[complement+other+'_signed']-(values['A']-values['S']))
        for key,v in values.items():
            native.setdefault(key,[]).append(v)
    result.update({k:np.hstack(v) for k,v in native.items()})
    # All E10 arms use the same FP32 predictor and independent, unchanged origin.
    initial=torch.from_numpy(truth[sl,0].copy())
    # As in V8, difference the FP32 endpoints before multiplying by FP64 time.
    result['raw']=np.concatenate([c.score(baseline[:,:,3*j:3*j+3]) for j,c in enumerate(clocks)],2)
    result['trajectory_raw']=baseline
    for axis,dose,shift in treatments():
        j=AXES.index(axis)
        changed,_=modify(raw,avg,j,dose,shift)
        path=net(torch.from_numpy(changed).to(h.device),u,initial.to(h.device)).cpu().numpy()
        assert np.isfinite(path).all()
        key=tag(axis,dose,shift)
        result[key]=np.concatenate([c.score(path[:,:,3*i:3*i+3]) for i,c in enumerate(clocks)],2)
        if not shift and dose==.25 and axis in ['vD','q']:
            result['trajectory_'+key]=path
    assert np.array_equal(initial.numpy(),raw[:,-1,:6])
    return result
