from v16 import *
from scipy.fft import dct
from scipy.linalg import solve
from frequency import predict
from dense_head import DenseCorrection
class RankSix(DenseCorrection):
    def __init__(self):
        super().__init__(AB_PHASE)
        del self.weight
        basis=dct(np.eye(10),axis=0,norm='ortho')[:6].T
        self.mix=torch.nn.Parameter(torch.tensor(basis.copy(),dtype=torch.float32))
        self.coeff=torch.nn.Parameter(torch.zeros(6,3,216))
    def correction(self,waveform,prediction):
        h=waveform.flatten(1)[:,None].expand(-1,10,-1)
        x=torch.cat([h,prediction[:,:10]],-1)
        return torch.einsum('bkd,kad->bka',x,torch.einsum('kl,lad->kad',self.mix,self.coeff))+self.bias
def calibration(b,clock):
    phase=b['phase'];origin=phase[:,25];omega=phase[:,:26,1]
    diff=np.angle(np.exp(1j*np.diff(phase[:,:26,0],axis=1)))/(.02*2*np.pi)
    hist=np.column_stack([omega[:,-1],omega[:,-5:].mean(1),omega.mean(1),omega[:,-1]-omega[:,0],diff[:,-5:].mean(1),diff.mean(1),np.sin(origin[:,0]),np.cos(origin[:,0])])
    hz,angle=predict(b['u'][:,:,2],origin,clock)
    target=np.angle(np.exp(1j*(phase[:,26:,0]-angle)))
    weights=[];bias=[]
    for k in range(50):
        x=np.column_stack([hist,hz[:,k],b['u'][:,k+26,2],b['u'][:,26:27+k,2].mean(1)])
        mu=x.mean(0);sd=x.std(0).clip(1e-5);z=(x-mu)/sd
        offset=target[:,k].mean()
        w=solve(z.T@z+.05*len(z)*np.eye(z.shape[1]),z.T@(target[:,k]-offset),assume_a='pos')/sd
        weights.append(w);bias.append(offset-mu@w)
    return np.array(weights),np.array(bias)
class Calibrated(Predictor):
    def __init__(self,w,b):
        super().__init__(build(AB_PHASE),'P2')
        self.register_buffer('coef',torch.as_tensor(w,dtype=torch.float64))
        self.register_buffer('offset',torch.as_tensor(b,dtype=torch.float64))
    def encode_inputs(self,y,head,u,origin,extra):
        h,un=self.prepare(y,head,u,origin,extra)
        omega=extra[:,:,1];d=extra[:,1:,0]-extra[:,:-1,0]
        diff=torch.atan2(d.sin(),d.cos())/(.02*2*np.pi)
        hist=torch.stack([omega[:,-1],omega[:,-5:].mean(1),omega.mean(1),omega[:,-1]-omega[:,0],diff[:,-5:].mean(1),diff.mean(1),origin[:,0].sin(),origin[:,0].cos()],1)
        demand=u[:,26-self.delay:76-self.delay,2].double()
        hz=origin[:,1:2].double()*self.free+(self.bias+self.gain*demand)@self.kernel.T
        thrust=u[:,26:,2]
        x=torch.cat([hist[:,None].expand(-1,50,-1),hz[:,:,None],thrust[:,:,None],(thrust.cumsum(1)/torch.arange(1,51,device=u.device))[:,:,None]],-1)
        phi=self.angles(u,origin)+(x*self.coef).sum(-1)+self.offset
        return h,torch.cat([un,self.features(phi)],-1)
def main():
    fit.gpu();b,r=data('train');dev,dr=data('dev')
    for packet,roster_ in [(b,r),(dev,dr)]:
        packet['phase']=grid_phase(roster_)
        packet['extra']=packet['phase'][:,:26].copy()
    c=ck(AB_PHASE,17)
    w,bias=calibration(b,c['clock']);np.savez(HERE/'weights/clock.npz',coef=w,bias=bias)
    training.ROOT=HERE
    for arm in ('rank6','calibrated'):
        for seed in SEEDS:
            def factory(n,s,stats):
                torch.manual_seed(s)
                return (Predictor(RankSix(),'P2') if arm=='rank6' else Calibrated(w,bias)).cuda().train()
            training.new_model=factory
            m=training.train(arm,seed,c['stats'],b,r,f'{arm}_{seed}')
            args=fit.input_args(dev)
            with torch.no_grad():
                pred=torch.cat([m(*[v[i:i+256] for v in args]) for i in range(0,len(dr),256)])
                sample=[v[:8].clone() for v in args]
                sample[2][:,26+10:]+=.1
                torch.testing.assert_close(m(*sample)[:,:10],pred[:8,:10],atol=1e-5,rtol=1e-5)
                np.save(PRED/f'{arm}_{seed}.npy',pred.cpu().numpy())
            print(arm,seed,flush=True)
if __name__=='__main__':main()
