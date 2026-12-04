import numpy as np
import pandas as pd
import torch
from actions import Decoder,Neighbors,read,features,roster,OUT
from block_dynamics import Dynamics,load
from frozen import rollout

def main():
    rows=[];motion=[];eq=[];ranges=[]
    r=roster('dev');tr=roster('train');m=load('Full',17).cuda()
    dyn=Dynamics(m,'dev')
    ids=np.concatenate([g.index[np.linspace(0,len(g)-1,4,dtype=int)] for _,g in r.groupby('flight')])
    u0=read('dev','u')
    t=lambda x:torch.tensor(np.asarray(x),device='cuda')
    for q in [10,25]:
        train=read('train','u')
        sel=np.arange(0,len(train),3)
        support=Neighbors(features(train[sel,25],train[sel,26:26+q]),tr.flight.values[sel])
        # Two consecutive blocks on every dev window, passing the decoded final reference.
        for kind in ['A','B','C']:
            dec=Decoder(q,kind,'cuda')
            out=[];paths=[]; samples=[]
            for ix in np.array_split(r.index.to_numpy(),32):
                prev=t(u0[ix,25]); start=prev
                for k in [0,q]:
                    true=t(u0[ix,26+k:26+k+q])
                    approx=dec(prev,dec.encode(prev,true))
                    diff=(approx-true)/dec.sd
                    rate=torch.diff(approx,dim=1,prepend=prev[:,None])
                    rd=torch.diff(true,dim=1,prepend=t(u0[ix,25+k:26+k]))
                    samples.append(torch.stack([true,approx,rd/.02,rate/.02],2).reshape(-1,4,3).cpu().numpy())
                    outside=support.outside(features(prev.cpu().numpy(),approx.cpu().numpy()))
                    outside_true=support.outside(features(u0[ix,25+k],true.cpu().numpy()))
                    vals=torch.cat([diff.square().mean((1,2))[:,None],((rate-rd)/dec.sd).square().mean((1,2))[:,None],
                                    (rate[:,0]/dec.sd).abs().mean(1,keepdim=True),((approx<dec.amin)|(approx>dec.amax)).float().mean((1,2))[:,None],
                                    (approx-true).square().mean(1),(rate/.02).square().mean(1),
                                    (rd/.02).square().mean(1),((rate[:,0]-rd[:,0])/dec.sd).square().mean(1,keepdim=True)],1).cpu().numpy()
                    out.append(np.column_stack([ix,np.full(len(ix),k),outside,outside_true,vals]));prev=approx[:,-1]
            quant=np.quantile(np.concatenate(samples),[.01,.5,.99],axis=0)
            for j,label in enumerate(['logged','decoded','logged_rate','decoded_rate']):
                for c,ch in enumerate(['roll','pitch','thrust']):
                    ranges.append([q*20,kind,label,ch,*quant[:,j,c]])
            d=pd.DataFrame(np.concatenate(out),columns=['ix','k','outside','original_outside','nmse','rate_nmse','boundary_abs','amp_out','roll_mse','pitch_mse','thrust_mse','roll_rate2','pitch_rate2','thrust_rate2','log_roll_rate2','log_pitch_rate2','log_thrust_rate2','boundary_mse'])
            d['flight']=r.loc[d.ix.astype(int),'flight'].values
            for fl,g in d.groupby('flight'):
                rows.append(dict(block=q*20,kind=kind,flight=fl,**g.drop(columns=['ix','k','flight']).mean().to_dict()))
            tape=t(u0[ids,26:26+2*q]); dyn.reset(ids)
            factual=torch.cat([dyn.step(tape[:,k:k+q])[0] for k in [0,q]],1)
            b=dict(y=read('dev','y')[ids,:26],yaw=np.arctan2(read('dev','head')[ids,:,0],read('dev','head')[ids,:,1]),u=u0[ids],phase=np.repeat(read('dev','phase')[ids,None],26,axis=1))
            baseline=rollout(m,b,q,2*q,dev='cuda')
            diff=abs(factual.cpu().numpy()-baseline[0]).max()
            assert diff<1e-4
            eq.append([q,kind,diff])
            dyn.reset(ids)
            for k in [0,q]:
                prev=dyn.hist_u[:,-1]
                cmd=dec(prev,dec.encode(prev,tape[:,k:k+q]))
                paths.append(dyn.step(cmd)[0])
            altered=torch.cat(paths,1)
            truth=t(read('dev','y')[ids,26:26+2*q])
            for label,v in [('factual_error',factual-truth),('model_difference',altered-factual)]:
                for fl,ii in r.loc[ids].groupby('flight').indices.items():
                    motion.append([q*20,kind,label,fl,*v[ii].square().mean((0,1)).sqrt().cpu().numpy()])
    pd.DataFrame(ranges,columns=['block','kind','source','channel','q01','q50','q99']).to_csv(OUT/'reference_ranges.csv',index=False)
    pd.DataFrame(rows).to_csv(OUT/'reconstruction.csv',index=False)
    pd.DataFrame(motion,columns=['block','kind','metric','flight','roll','pitch','vx','vy','vD','p','q','r']).to_csv(OUT/'motion.csv',index=False)
    pd.DataFrame(eq,columns=['steps','kind','max_abs']).to_csv(OUT/'equivalence.csv',index=False)
if __name__=='__main__':main()
