"""Empirical centered input ranks on the training roster at a stated tolerance."""
import numpy as np
import pandas as pd
import torch
from analyze_v21 import OUT,arrays,args,load,v16

@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    m=load('GRU-ABC',17,None)
    inputs=arrays('train')
    hs=[];cs=[]
    for ids in np.array_split(np.arange(len(v16.roster('train'))),128):
        h,_=m.encode_inputs(*args(inputs,ids))
        hs.append(h.numpy())
        cs.append(m.net.base.base.enc(h)[1][0].numpy())
    h=np.concatenate(hs);ctx=np.concatenate(cs)
    taps=[0,10,20,24]
    matrices={'A-full':h[:,taps],'A-origin':h[:,[25]*4],'A-velocity':h[:,taps,2:5],
              'A-context':ctx,'A-100':h[:,[20,22,23,24]],'A-300':h[:,[10,15,20,24]],
              'B-raw-init':h,'B-context-init':ctx,'B-full-dense':h[:,:,:8],
              'B-100':h[:,-6:,:8],'B-200':h[:,-11:,:8]}
    rows=[]
    for name,z in matrices.items():
        mat=z.reshape(len(h),-1).astype(float)
        mat-=mat.mean(0)
        singular=np.linalg.svd(mat,compute_uv=False)
        rank=(singular>singular[0]*1e-6).sum()
        rows.append((name,mat.shape[1],rank,singular[0],1e-6))
    rows.append(('B-NoDense',208,0,0,1e-6))
    pd.DataFrame(rows,columns='source columns centered_rank largest_singular relative_tol'.split()).to_csv(OUT/'tables/effective_inputs.csv',index=False)
if __name__=='__main__':main()
