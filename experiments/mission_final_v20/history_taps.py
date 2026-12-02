from evaluation import *
@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    r=v16.roster('dev').query("scope=='new_mission'")
    inp=arrays('dev')
    rows=[]
    for seed in SEEDS:
        ck=checkpoint(V19/'weights'/f'joint_direct_{seed}.pt')
        net=build_arm('Full',seed)
        net.load_state_dict(ck['network'])
        m=wrapper(net,ck['stats'],ck['clock'])
        w=net.base.readout.weight.reshape(3,2,4,13)
        for (date,flight),g in r.groupby(['date','flight']):
            h,_=m.encode_inputs(*args(inp,g.index))
            z=h.index_select(1,net.base.history_indices)*net.base.mask
            a,b=torch.einsum('bnf,axnf->xbna',z,w)
            for lead in (5,10,25,50):
                contribution=(a+b*(lead/50))*m.ys[2:5]
                total=contribution.sum(1)+net.base.readout.bias*m.ys[2:5]
                exact=net.base.readout(torch.cat([z.flatten(1),z.flatten(1)*(lead/50)],-1))*m.ys[2:5]
                torch.testing.assert_close(total,exact,atol=5e-6,rtol=1e-5)
                rms=contribution.square().mean(0).sqrt().numpy()
                for lag,v in zip((-500,-300,-100,-20),rms):
                    rows.append((seed,date,flight,lead*20,lag,*v))
    pd.DataFrame(rows,columns='seed date flight lead_ms lag_ms vx_rms vy_rms vD_rms'.split()).to_csv(OUT/'history_taps.csv',index=False)
if __name__=='__main__':main()
