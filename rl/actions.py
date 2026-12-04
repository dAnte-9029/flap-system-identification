from pathlib import Path
import sys
import numpy as np
import torch
from scipy.spatial import cKDTree
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'world_model'))
from mission_windows import ARCH,AX,roster
OUT=HERE/'results'

def read(split,name):
    return np.load(ARCH/f'{split}_{name}.npy',mmap_mode='r')

def features(prev,u):
    d=np.diff(np.concatenate([prev[:,None],u],1),axis=1)
    return np.column_stack([prev,u.mean(1)-prev,u[:,-1]-prev,np.sqrt((d*d).mean(1)),u[:,u.shape[1]//2]-prev])

class Neighbors:
    def __init__(self,x,groups):
        self.sd=x.std(0).clip(.0001)
        x=x/self.sd
        self.tree=cKDTree(x); errors=np.empty(len(x))
        folds=np.unique(groups,return_inverse=True)[1]%5
        for fold in range(5):
            mask=folds==fold
            errors[mask]=cKDTree(x[~mask]).query(x[mask])[0]
        self.limit=np.quantile(errors,.99)
    def outside(self,x):
        shape=x.shape[:-1]
        x=np.nan_to_num(x.reshape(-1,x.shape[-1]),nan=1e9,posinf=1e9,neginf=-1e9)
        return (self.tree.query(x/self.sd)[0]>self.limit).reshape(shape)

class Decoder:
    def __init__(self,q,kind,device='cpu'):
        self.q=q; self.kind=kind; self.dim=6 if kind=='C' else 3
        ref=read('train','u')
        u=ref[:,26:26+q];prev=ref[:,25]
        sd=u.std((0,1),dtype='d')
        delta=(u-prev[:,None])/sd
        mean=delta.reshape(len(u),-1).mean(0)
        z=delta.reshape(len(u),-1)-mean
        _,vec=np.linalg.eigh(z.T@z)
        basis=vec[:,-6:][:,::-1].copy()
        # Pin the arbitrary sign of each PCA loading.
        basis*=np.sign(basis[np.abs(basis).argmax(0),np.arange(6)])
        lin=np.arange(1,q+1)/q
        if kind=='A': coeff=delta.mean(1)
        elif kind=='B':coeff=(delta*lin[None,:,None]).sum(1)/(lin@lin)
        else:coeff=z@basis
        lo,hi=np.quantile(coeff,[.005,.995],axis=0)
        raw=ref[:,25:26+q]
        amin,amax=np.quantile(raw,[.001,.999],axis=(0,1))
        slew=np.quantile(abs(np.diff(raw,axis=1)),.999,axis=(0,1))
        for k,value in dict(sd=sd,mean=mean,basis=basis,lo=lo,hi=hi,amin=amin,amax=amax,slew=slew,lin=lin).items():
            setattr(self,k,torch.tensor(value,dtype=torch.float32,device=device))

    def encode(self,prev,u):
        d=(u-prev[:,None])/self.sd
        if self.kind=='A':z=d.mean(1)
        elif self.kind=='B':z=(d*self.lin[None,:,None]).sum(1)/self.lin.square().sum()
        else:z=(d.flatten(1)-self.mean)@self.basis
        return ((2*z-self.lo-self.hi)/(self.hi-self.lo).clamp_min(1e-7)).clamp(-1,1)

    def __call__(self,prev,action):
        z=(self.lo+self.hi+action.clamp(-1,1)*(self.hi-self.lo))*.5
        if self.kind=='A':d=z[:,None].expand(-1,self.q,-1)
        elif self.kind=='B':d=z[:,None]*self.lin[None,:,None]
        else:d=(self.mean+z@self.basis.T).reshape(-1,self.q,3)
        raw=d*self.sd
        diff=torch.diff(raw,dim=1,prepend=torch.zeros_like(raw[:,:1])).clamp(-self.slew,self.slew)
        return (prev[:,None]+diff.cumsum(1)).clamp(self.amin,self.amax)
