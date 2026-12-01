"""A fitted residual memory for V2 forecasts made with an issue-time held command."""
import numpy as np
class HeldCommandMemory:
    def __init__(self, archive):
        self.parts=[(archive[f'mu{i}'],archive[f'sd{i}'],archive[f'bank{i}']) for i in range(4)]
        self.residual=archive['OOF_residual']
    @staticmethod
    def groups(motion,history_ref,current_ref,phase):
        return (motion,history_ref,current_ref,np.column_stack([np.cos(phase[:,0]),np.sin(phase[:,0]),phase[:,1]]))
    @classmethod
    def fit(cls,motion,history_ref,current_ref,phase,residual,rows):
        state=dict(OOF_residual=residual,rows=rows)
        for i,x in enumerate(cls.groups(motion,history_ref,current_ref,phase)):
            x=x.reshape(len(x),-1).astype('f8')
            mu=x.mean(0);sd=x.std(0);sd[sd<1e-5]=np.inf
            state.update({f'mu{i}':mu,f'sd{i}':sd,f'bank{i}':((x-mu)/sd).astype('f4')})
        return state
    def retrieve(self,motion,history_ref,current_ref,phase,channels=4):
        groups=self.groups(motion,history_ref,current_ref,phase)
        indices=[]
        for i in range(0,len(motion),128):
            dist=0.
            for x,(mu,sd,bank) in zip(groups[:channels],self.parts):
                z=((x[i:i+128].reshape(-1,len(mu))-mu)/sd).astype('f4')
                dist=dist+np.maximum((z*z).sum(1)[:,None]+(bank*bank).sum(1)[None]-2*z@bank.T,0)/np.isfinite(sd).sum().clip(1)
            indices.append(np.argpartition(dist,31,axis=1)[:,:32])
        return np.concatenate(indices)
    def apply(self,base,motion,history_ref,current_ref,phase):
        idx=self.retrieve(motion,history_ref,current_ref,phase)
        corrected=base.copy()
        corrected[:,10:,5]+=self.residual[idx,10:].mean(1)
        return corrected
