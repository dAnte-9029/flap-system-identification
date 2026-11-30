"""Project diagnostic intervals onto each sensor clock with explicit reset discontinuities."""
import numpy as np
from diagnostics import AXES
from score import filtered_prediction


class NativeScores:
    def __init__(self,ids,native):
        self.groups=[]
        for trace,g in ids.groupby("trace"):
            with np.load(native/(trace+".npz")) as z:
                data=dict(z)
            for row in g.itertuples():
                dec=row.decision_us*1e-6
                channels=[]
                for ch in "vw":
                    t=data["t"+ch]
                    lo,hi=t.searchsorted([dec,dec+2],"right")
                    pos=((t[lo:hi]-dec)*50).clip(0,100)
                    # A node coincident with an intervention belongs to the interval just completed.
                    ix=np.ceil(pos).astype(int).clip(1,100)-1
                    channels.append((data,ch,lo,hi,ix,pos-ix,dec))
                self.groups.append((row.Index,channels))
        self.groups=dict(self.groups)

    def score(self,pred,reference,period,arm,indices,moving):
        from collections import defaultdict
        errors=defaultdict(list)
        for n,i in enumerate(indices):
            row={}
            for j,(d,ch,lo,hi,ix,alpha,dec) in enumerate(self.groups[i]):
                axes=slice(3*j,3*j+3)
                left=pred[n,ix,axes]
                if period:
                    left=np.where(((ix>0)&(ix%period==0))[:,None],reference[n,ix,axes],left)
                series=left+(pred[n,ix+1,axes]-left)*alpha[:,None]
                target=d[("raw" if arm=="C1" else "avg")+ch][lo:hi]
                paths={"native":(series,target)}
                if moving and arm=="C1":
                    mean,truth=filtered_prediction(d["t"+ch],d["raw"+ch],d["left"+ch][lo:hi],lo,hi,series[:,None,:],dec,d["pub"+ch],np.ones(len(ix),bool))
                    paths["moving"]=(mean[:,0],truth)
                for name,(p,y) in paths.items():
                    mse=(p-y)**2
                    for end in (10,25,50,100):
                        mask=(d["t"+ch][lo:hi]-dec)<=end/50+1e-10
                        row.setdefault((name,end),[]).extend(mse[mask].mean(0))
            for k,v in row.items():errors[k].append(v)
        return errors
