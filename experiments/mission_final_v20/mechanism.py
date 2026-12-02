from evaluation import *
from nearfield import base_features
@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    records=[]
    for fold,seed in [(f,17) for f in range(3)]+[(None,s) for s in SEEDS]:
        split='dev' if fold is None else 'train'
        r=v16.roster(split)
        r=r.query("scope=='new_mission'") if fold is None else r[r.fold==fold]
        tag=f'joint_direct_{seed}'+('' if fold is None else f'_fold{fold}')
        ck=checkpoint(V19/'weights'/f'{tag}.pt')
        net=build_arm('Full',seed)
        net.load_state_dict(ck['network'])
        m=wrapper(net,ck['stats'],ck['clock'])
        inp=arrays(split)
        prefix=np.empty((len(r),10,8),dtype="f4")
        raw_rows=r.index.to_numpy()
        for (date,flight),group in r.groupby(['date','flight']):
            sums=np.zeros((4,17,8))
            for ids in np.array_split(group.index,1+len(group)//256):
                h,t=m.encode_inputs(*args(inp,ids))
                b,l=base_features(net.base,h,t)
                c=net.head(h,l)*m.ys
                prefix[np.searchsorted(raw_rows,ids)]=c.numpy()
                tail=c[:,-1:]*c.new_tensor([.896,.648,.352,.104,0,0,0])[None,:,None]
                correction=torch.cat([c,tail],1).numpy()
                residual=inp[0][ids,26:43]-(b[:,:17]*m.ys+m.ym).numpy()
                sums+=np.stack([(correction**2).sum(0),(residual**2).sum(0),(correction*residual).sum(0),
                    (np.diff(correction,axis=1,prepend=np.zeros_like(correction[:,:1]))**2).sum(0)])
            for i in range(17):
                for j,axis in enumerate(v16.AXES):
                    a,b,ab,d=sums[:,i,j]/len(group)
                    records.append((split,seed,date,flight,20*(i+1),axis,np.sqrt(a),np.sqrt(b),ab/np.sqrt(a*b) if a*b else np.nan,np.sqrt(d)))
        folder=OUT/"corrections"
        folder.mkdir(exist_ok=True)
        np.savez_compressed(folder/f"{tag}.npz",rows=raw_rows,correction=prefix)
    pd.DataFrame(records,columns='split seed date flight ms axis correction_rms base_residual_rms cosine increment_rms'.split()).to_parquet(OUT/'correction.parquet',index=False)
if __name__=='__main__':main()
