from models13 import *

def inspect_reads(gpus=(0,1),out=RES):
    data=[torch.tensor(x[:256]) for x in model_data.inputs('train','C1',100)]
    logs=[]
    filters=[]
    for gpu in gpus:
        for r in pd.read_csv(RES/f'baseline{gpu}.csv').itertuples():
            if r.model not in LEAD:continue
            for v in ['Full',*POOL]:
                uid=f'{r.model}_{v}_{r.seed}'
                file=D/r.path if v=='Full' else LOCAL/uid/'best.pt'
                ck=torch.load(file,map_location='cpu',weights_only=True)
                net=construct(r.model,v,r.seed,*map(torch.tensor,model_data.stats('C1')))
                net.load_state_dict(ck['state'])
                with torch.no_grad():
                    net.trace=[]
                    net(data[0],data[2],data[1])
                    g=pd.DataFrame(net.trace)
                    logs.append(g.assign(member=uid))
                    net.trace=None
                if r.model=='tcn':
                    model_data.native_loss(net,data).mean().backward()
                    for j,l in enumerate(net.encoder.layers):
                        w=l.filter.weight
                        a,b,_=w.chunk(3,1)
                        c,d,_=w.grad.chunk(3,1)
                        filters.append(dict(member=uid,layer=j,sum_norm=(a+b).norm().item(),diff_norm=(a-b).norm().item(),
                           grad_a=c.norm().item(),grad_b=d.norm().item(),grad_sum=(c+d).norm().item(),grad_diff=(c-d).norm().item()))
    frame=pd.concat(logs,ignore_index=True)
    if gpus==[0]:
        frame=pd.concat([frame,pd.read_parquet(LOCAL/'read_steps.parquet')],ignore_index=True)
        filters.extend(pd.read_csv(LOCAL/'filters.csv').to_dict('records'))
    frame.to_parquet(out/'read_steps.parquet',index=False)
    rows=frame.groupby(['member','layer']).agg(active=('active','sum'),ms=('ms','mean'),energy=('energy','mean'))
    rows['rms']=np.sqrt(rows.ms)
    rows['relative_rms']=np.sqrt(rows.ms/rows.energy)
    rows.to_csv(out/'reads.csv')
    pd.DataFrame(filters).to_csv(out/'filters.csv',index=False)
    assert (frame.loc[frame.active==0,'ms']==0).all()
    assert (frame.loc[frame.active==1,'ms']>0).all()
    frame.query("member=='transformer_Full_17' and k in [0,1,2,10,29,30,31,99]").to_csv(out/'positions.csv',index=False)

def harmonics(label,names,offset=0):
    ids=pd.read_parquet(LOCAL/DEV/(label+'_keys.parquet'))
    co=np.load(LOCAL/DEV/(label+'_coeff.npy'),mmap_mode='r')
    assert co.shape[3]>=1+offset+len(names)
    co=co[:,:,:,[0,*range(offset+1,offset+1+len(names))]]
    rows=[]
    for ch,axis,h,j in [('v','vD',1,2),('w','q',2,1)]:
        subset=ids[ids.channel==ch]
        for f,g in subset.groupby('flight'):
            z=co[g.index,h-1,0,:,j].astype(float)+1j*co[g.index,h-1,1,:,j].astype(float)
            a,b=z[:,:1],z[:,1:]
            angle,rad,phase,err=coefficients.polar(a,b)
            win=g.window.to_numpy()
            adj=(np.diff(g.cycle)==1)&(win[1:]==win[:-1])
            metrics=dict(amplitude=abs(b),truth=np.broadcast_to(abs(a),b.shape),mae=abs(abs(a)-abs(b)),radial=rad,
                         phase_weighted=phase,complex_mse=abs(a-b)**2)
            t=pd.DataFrame({k:coefficients.reduce_windows(win,x) for k,x in metrics.items()})
            t['adjacent']=coefficients.reduce_windows(win[1:][adj],abs(np.diff(b-a,axis=0)[adj]))
            rows.append(t.assign(member=names,flight=f,axis=axis,order=h))
    return pd.concat(rows,ignore_index=True)
