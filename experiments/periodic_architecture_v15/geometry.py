from common15 import *
from scipy.sparse import csr_matrix

def quadrature(t,end,duration):
    # Linear basis weights on each clipped segment, zero before t[0].
    left=end-duration
    a=t[:-1];b=t[1:]
    lo=np.maximum(a,left[...,None]);hi=np.minimum(b,end[...,None])
    span=(hi-lo).clip(0)/duration[...,None]
    right=span*((hi-b)+(lo-a)+(b-a))/(2*(b-a))
    w=np.zeros(span.shape[:-1]+(len(t),))
    w[...,:-1]+=span-right;w[...,1:]+=right
    return w

def choose(items):
    candidates=sorted(set(items[0])&set(items[1]))
    return candidates[-2:] if len(candidates)>=2 else []

def supports(tau,left,ix,alpha,lower,cut):
    earliest=ix[lower]+(alpha[lower]==1)
    return (earliest>=51)&(left>cut)&(tau[lower]>cut)&(earliest*.02>cut)

class Geometry:
    def __init__(self,inp):
        native,self.ids,self.raw,self.u,clock,self.prov=inp
        ids=self.ids;n=len(ids)
        self.truth=np.empty((n,101,6),np.float32)
        self.period=np.zeros((n,101,2))
        stamps=np.empty((n,101,2,5))
        self.phase=np.empty(n);self.latest=np.empty((n,2))
        self.selected=np.zeros(n,bool)
        node=np.arange(101)*.02
        items=[[None]*n for _ in 'vw'];screen=[]
        for trace,g in ids.groupby('trace'):
            with np.load(native/(trace+'.npz')) as z:d=dict(z)
            et,av,rev,period=clock[g.flight.iat[0]]
            assert (np.diff(av)>=0).all() and (np.diff(et)>0).all()
            for r in g.itertuples():
                i=r.Index;t0=r.decision_us*1e-6;ts=t0+node;mid=ts[50]
                phase_right=et.searchsorted(mid)
                assert 0<phase_right<len(et) and et[phase_right]-et[phase_right-1]<=.05
                self.phase[i]=2*np.pi*np.interp(mid,et,rev)
                candidates=[];cuts=[]
                for j,ch in enumerate('vw'):
                    t,pub,x,y,phi,left,good=[d[k+ch] for k in ('t','pub','raw','avg','phi','left','good')]
                    sl=slice(3*j,3*j+3)
                    lo,hi=t.searchsorted([t0,t0+2],'right')
                    prev=t.searchsorted(ts,'right')-1;right=t.searchsorted(ts)
                    assert right[-1]<len(t) and good[prev[0]:hi].all()
                    assert np.diff(t[prev[0]:right[-1]+1]).min()>0 and np.diff(t[prev[0]:right[-1]+1]).max()<=.05
                    ht=t0+np.arange(-20,1)*.02
                    hist=pub.searchsorted(ht+1e-12,'right')-1
                    assert hist[-1]==lo-1 and good[hist].all() and max(ht-t[hist])<=.05
                    np.testing.assert_array_equal(x[hist].astype('f'),self.raw[i,:,sl])
                    self.truth[i,:,sl]=np.column_stack([np.interp(ts,t,col) for col in x.T])
                    self.truth[i,0,sl]=self.raw[i,-1,sl]
                    dur=t[prev]-left[prev]
                    enc=av.searchsorted(t[prev],'right')-1
                    assert (enc>=0).all() and (av[enc]<=t[prev]).all() and max(t[prev]-et[enc])<=.05
                    assert max(ts-t[prev])<=.05 and dur.min()>=.06 and dur.max()<=.6
                    strict(dur,period[enc]);self.period[i,:,j]=dur
                    stamps[i,:,j]=np.stack([dur,ts-t[prev],t[right]-t0,et[enc]-t0,av[enc]-t0],1)
                    tau=t[lo:hi]-t0;pos=(tau*50).clip(0,100)
                    ix=np.ceil(pos).astype(int).clip(1,100)-1
                    w,p=kernel(t,x,left[lo:hi],lo,hi,pub,t0)
                    ii,jj=np.nonzero(w)
                    lower=t.searchsorted(left[lo:hi],'right')-1-lo
                    # -1 represents any nonzero pre-decision contribution.
                    eligible=lower>=0
                    assert not p[eligible].any()
                    t1=t[lo:hi];take=t1<=mid
                    ph=phi[lo:hi][take];tm=t1[take]
                    strict(ph,2*np.pi*np.interp(tm,et,rev))
                    assert np.diff(ph).min()>0
                    eligible_beats={e:(idx,np.interp((e+1)*2*np.pi,ph,tm)) for e,idx,k,_ in beats(ph,tm,t0) if k>=3}
                    candidates.append(eligible_beats)
                    cuts.append(t[right[50]]-t0)
                    q=quadrature(tau,np.array(1.),np.array(dur[50]))
                    strict(q.sum(),1.)
                    items[j][i]=dict(tau=tau,left=left[lo:hi]-t0,ix=ix,alpha=pos-ix,lower=lower,raw=x[lo:hi],avg=y[lo:hi],
                                     prefix=p,ii=ii,jj=jj,w=w[ii,jj],phi=ph,ref=q,proj=np.zeros(len(tau)))
                chosen=choose(candidates)
                self.latest[i]=max(cuts),max(*cuts,et[phase_right]-t0)
                info=dict(window=r.window,flight=r.flight,trace=trace,cycles=','.join(map(str,chosen)),
                          cutoff23=self.latest[i,0],cutoff24=self.latest[i,1],phase_right=et[phase_right]-t0,phase=self.phase[i])
                if chosen:
                    self.selected[i]=True
                    for j,ch in enumerate('vw'):
                        row=items[j][i]
                        a,b=[candidates[j][e] for e in chosen]
                        ind=np.r_[a[0],b[0]]
                        mat=design(row['phi'][ind],3)
                        rank=np.linalg.matrix_rank(mat);cond=np.linalg.cond(mat)
                        assert rank==6 and cond<=30 and row['tau'][ind].max()<=1 and b[1]<=mid
                        row['proj'][ind]=design(self.phase[i:i+1],3)[0]@np.linalg.pinv(mat)
                        info.update({ch+'_n1':len(a[0]),ch+'_n2':len(b[0]),ch+'_age':mid-b[1],ch+'_cond':cond,ch+'_rank':rank})
                screen.append(info)
        self.stamps=stamps
        self.screen=pd.DataFrame(screen).set_index('window').loc[ids.window].reset_index()
        self.channels=[Channel(rows,self,j) for j,rows in enumerate(items)]
        self.Q=quadrature(node,node[None,None,:],self.period.transpose(0,2,1))
        assert abs(np.triu(self.Q,1)).max()==0
        self.mask_id=sha(b''.join(x.tobytes() for x in [self.selected,self.latest,self.period,*[ch.mask for ch in self.channels]]))

class Channel:
    def __init__(self,rows,g,j):
        self.sl=slice(j*3,j*3+3)
        self.off=np.cumsum([0]+[len(r['tau']) for r in rows])
        self.row=np.repeat(np.arange(len(rows)),np.diff(self.off))
        for k in ('tau','left','alpha','ix','raw','avg','prefix','proj','ref'):
            setattr(self,k,np.concatenate([r[k] for r in rows]))
        def flat(k):return np.concatenate([r[k] for r in rows])
        base=np.repeat(self.off[:-1],[len(r['w']) for r in rows])
        self.W=csr_matrix((flat('w'),(flat('ii')+base,flat('jj')+base)),shape=(len(self.row),)*2)
        strict(self.W@self.raw+self.prefix,self.avg)
        lower=flat('lower')
        self.mask=np.array([(lower>=0)&supports(self.tau,self.left,self.ix,self.alpha,lower.clip(0)+self.off[self.row],g.latest[self.row,k]) for k in (0,1)])
        self.mask[1]&=g.selected[self.row]
        assert (self.mask[1]<=self.mask[0]).all()
        assert np.all(self.ix[self.proj!=0]<50)
    def read(self,arr,dep):
        a=dep[self.row,self.ix,self.sl];b=arr[self.row,self.ix+1,self.sl]
        pred=a+(b-a)*self.alpha[:,None]
        return pred,self.W@pred+self.prefix
    def reduce(self,z,mask):
        count=np.add.reduceat(mask,self.off[:-1])
        return np.add.reduceat(z*mask[:,None],self.off[:-1],axis=0)/np.where(count>0,count,np.nan)[:,None]
    def project(self,arr):
        raw,avg=self.read(arr,arr)
        err=raw-self.raw
        def dot(w,x):return np.add.reduceat(w[:,None]*x,self.off[:-1],axis=0)
        return dot(self.proj,err-(avg-self.avg)),dot(self.ref,err)
