"""Shared grid, physical units and train-only normalization, keyed to the locked rows."""
from paths import *

def rows():
    return pd.read_csv(OUT/'window_contract.csv.gz').query("reason=='admitted'").reset_index(drop=True)

def build():
    r=rows()
    for key,g in r.groupby('key'):
        with np.load(CACHE/(key+'.npz')) as c:
            t=g.idx.to_numpy()
            idx=t[:,None]+np.arange(-25,51)
            psi=angles(c['q'][t])[2][:,None]
            y,yaw=physical(c,idx,psi)
            hd=np.stack([np.sin(yaw-psi),np.cos(yaw-psi)],-1).astype('f4')
            ref=c['ref'][idx-1]
            phase=c['phase'][idx]
            manual=(g['mode'].to_numpy()==15)[:,None]
            yaw_add=np.where(manual,np.load(DATA/(key+'_yaw.npy'))[idx-1],0.)
            gate=np.broadcast_to(manual,idx.shape)
            extra=np.stack([yaw_add,gate],-1).astype('f4')
            assert np.isfinite(extra).all()
            np.savez(DATA/(key+'_bundle.npz'),row=g.index.to_numpy(),y=y,head=hd,u=ref,extra=extra,phase=phase,
                     psi=psi.astype('f4'),pos=c['pos'][idx[:,26:]]-c['pos'][t,None,:])

def load(selected):
    parts={}
    for key,g in selected.groupby('key',sort=False):
        with np.load(DATA/(key+'_bundle.npz')) as z:
            index=pd.Index(z['row']).get_indexer(g.index)
            assert (index>=0).all()
            for name in z.files:parts.setdefault(name,[]).append(z[name][index])
    arrays={k:np.concatenate(v) for k,v in parts.items()}
    return arrays,selected.loc[arrays['row']].reset_index(drop=True)

def fit_stats(b):
    y=b['y'];u=b['u']
    mean=lambda x:x.mean((0,1),dtype='f8')
    std=lambda x:x.std((0,1),ddof=1,dtype='f8')
    ym,ys,um,us=mean(y),std(y),mean(u),std(u)
    new=np.sqrt(np.mean((y[:,:,2:4]-ym[2:4])**2))
    ys[2:4]=np.sqrt(np.mean(y[:,:,2:4].astype('f8')**2))
    w=np.ones(8);w[2:4]=(ys[2]/new)**2;w*=8/w.sum()
    em=mean(b['extra']);es=std(b['extra']);es[es<1e-8]=1
    return {k:v.tolist() for k,v in dict(ym=ym,ys=ys,um=um,us=us,em=em,es=es,weights=w).items()}

def initial_stats():
    import torch
    ck=torch.load(V8/'weights/M5_L2_S2_17_3200.pt',map_location='cpu',weights_only=True)
    stat={k:v.tolist() for k,v in zip(['ym','ys','um','us'],ck['stats'])}
    return dict(**stat,em=[0.,0.],es=[1.,1.],weights=pd.read_csv(V8/'results/scale.csv').L2.tolist())

if __name__=='__main__':build()
