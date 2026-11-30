"""Date-cross-fitted causal residual models. Targets and corrections are physical."""
from metrics import *
import torch
from torch import nn

class Inputs:
    def __init__(self,split,pred):
        self.y=array(split+'_y')
        self.u=array(split+'_u')
        self.head=array(split+'_head')
        self.p=pred
        self.prefix=np.cumsum(self.u[:,26:],axis=1)/np.arange(1,51,dtype='f4')[None,:,None]
        h=self.y[:,:26];u=self.u[:,:26]
        self.hist=np.concatenate([h[:,[0,10,20,24]].reshape(len(h),-1),h.mean(1),h.std(1),
                                  u[:,[0,12,25]].reshape(len(h),-1),self.head[:,[0,12,25]].reshape(len(h),-1)],axis=1)
    def features(self,i,k):
        t=(k[:,None]+1).astype('f4')/50
        origin=self.y[i,25]
        x=[t,t*t,t**3]
        x+= [self.p[i,k],origin]
        x+= [self.hist[i]]
        x+= [self.u[i,26+k],self.prefix[i,k],self.u[i,26+k]-self.u[i,25]]
        return np.column_stack(x).astype('f4')

def fit_models(inputs, frame, tag):
    # Eight stratified leads for every training window. Fixed with respect to outcomes.
    ix=frame.index.to_numpy()
    k=((np.arange(8)[None,:]*50//8+ix[:,None]*7)%50).ravel()
    i=np.repeat(ix,8)
    x=inputs.features(i,k);y=inputs.y[i,26+k]-inputs.p[i,k]
    perflight=frame.groupby(['date','flight']).idx.transform('size')
    flights=frame.groupby('date').flight.transform('nunique')
    wt=np.repeat((1/(perflight*flights)).to_numpy(),8)
    wt=wt/wt.sum()
    xm=(wt@x).astype('f4');xs=np.sqrt(wt@((x-xm)**2)).astype('f4').clip(.0001)
    ym=(wt@y).astype('f4');ys=np.sqrt(wt@((y-ym)**2)).astype('f4').clip(.0001)
    x=(x-xm)/xs
    y=(y-ym)/ys
    # Unit-standardized ridge objective mean weighted MSE + .001 ||W||^2.
    gram=(x.T*wt)@x;rhs=(x.T*wt)@y
    sizes=[3,19,x.shape[1]-9,x.shape[1]]
    slopes=[np.linalg.solve(gram[:n,:n]+.001*np.eye(n),rhs[:n]).astype('f4') for n in sizes]
    torch.manual_seed(17)
    mlp=nn.Sequential(nn.Linear(x.shape[1],48),nn.SiLU(),nn.Linear(48,8)).cuda()
    opt=torch.optim.AdamW(mlp.parameters(),lr=.001)
    xt,yt=[torch.from_numpy(v).cuda() for v in (x,y)]
    rng=np.random.default_rng(17)
    losses=[]
    for _ in range(500):
        idx=rng.choice(len(i),512,p=wt)
        loss=(mlp(xt[idx])-yt[idx]).square().mean()
        opt.zero_grad();loss.backward();opt.step()
        losses.append(loss.item())
    pd.DataFrame({'step':np.arange(1,501),'loss':losses}).to_csv(ROOT/'logs'/f'R5_{tag}.csv',index=False)
    np.savez(ROOT/'weights'/f'Rlinear_{tag}.npz',xm=xm,xs=xs,ym=ym,ys=ys,**{f'R{n+1}':v for n,v in enumerate(slopes)})
    torch.save(mlp.state_dict(),ROOT/'weights'/f'R5_{tag}.pt')
    return xm,xs,ym,ys,slopes,mlp.eval()

@torch.inference_mode()
def evaluate(models,inputs,frame,split,seed,tag):
    xm,xs,ym,ys,slopes,mlp=models
    ix=frame.index.to_numpy()
    base=inputs.p[ix]
    rows=[];r2=[]
    for n in range(6):
        pred=base.copy()
        if n:
            for start in range(0,len(ix),256):
                ids=ix[start:start+256]
                z=(inputs.features(np.repeat(ids,50),np.tile(np.arange(50),len(ids)))-xm)/xs
                if n==5: delta=mlp(torch.from_numpy(z).cuda()).cpu().numpy()
                else:
                    slope=slopes[n-1]
                    delta=z[:,:len(slope)]@slope
                pred[start:start+len(ids)]+=(ym+ys*delta).reshape(-1,50,8)
        rows+=score(pred,split,frame,'R'+str(n),seed,base)
        obs=inputs.y[ix,26:];res=obs-base
        mse=((obs-pred)**2).mean((0,1),dtype='f8')
        sst=res.var((0,1),dtype='f8')
        for a,m,v,raw in zip(AXES,mse,sst,(res**2).mean((0,1),dtype='f8')):
            r2.append(dict(tag=tag,seed=seed,model='R'+str(n),axis=a,r2=1-m/v,skill_vs_R0=1-m/raw))
    return rows,r2

def main():
    from archive import fit
    fit.gpu()
    train=roster('train');dev=roster('dev').query("scope=='new_mission'")
    inp=Inputs('train',array('oof_P0'));rows=[];r2=[]
    for fold,group in train.groupby('fold'):
        for date in group.date.unique():
            tag=f'fold{fold}_{date}'
            m=fit_models(inp,group[group.date!=date],tag)
            sub,res=evaluate(m,inp,group[group.date==date],'train',17,tag)
            rows.extend(sub);r2.extend(res)
        print('matched',fold,flush=True)
    pd.DataFrame(rows).to_csv(RESULT/'residual_matched_flight.csv.gz',index=False)
    models=fit_models(inp,train,'all')
    rows=[]
    for seed in SEEDS:
        obj=Inputs('dev',array(f'dev_P0_{seed}'))
        sub,res=evaluate(models,obj,dev,'dev',seed,'full')
        rows.extend(sub);r2.extend(res)
    df=pd.DataFrame(rows)
    df.to_csv(RESULT/'residual_flight.csv.gz',index=False)
    pd.DataFrame(r2).to_csv(RESULT/'residual_r2.csv',index=False)
    for key,values in zip(('days','summary'),summaries(df)):
        values.to_csv(RESULT/f'residual_{key}.csv',index=False)
if __name__=='__main__':main()
