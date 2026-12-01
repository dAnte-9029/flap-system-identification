"""Identify the part of the observed 500-ms endpoint responsible for the reset gain."""
import numpy as np
import pandas as pd
import torch
from run import (AB_PHASE, AXES, HERE, SEEDS, Predictor, archived, array, build, ck,
                 predictions, raw_metadata, relative_history, relative_yaw, roster)


@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    rows = roster('dev').query("scope=='new_mission'")
    motion, controls, phase = [array('dev_'+name) for name in ('y','u','phase')]
    k = 25
    result = []
    for seed in SEEDS:
        net = Predictor(build(AB_PHASE),'P2').eval()
        net.net.load_state_dict(ck(AB_PHASE,seed)['network'])
        source = archived(AB_PHASE,seed)
        for (date,flight), group in rows.groupby(['date','flight']):
            ids = group.index.to_numpy()
            measured, _ = raw_metadata(group)
            errs = {}
            for start in range(0,len(ids),128):
                sel = ids[start:start+128]
                truth, sim = motion[sel], source[sel]
                yaw = measured[start:start+128]
                est = relative_yaw(truth[:,25],sim)
                u = torch.from_numpy(controls[sel])
                plan = torch.cat([u[:,k:],u[:,-1:].expand(-1,k,-1)],dim=1)
                angle = net.angles(u,torch.from_numpy(phase[sel]))[:,k:]
                angle = torch.cat([angle,angle[:,-1:].expand(-1,k)],dim=1)
                for name, axes in [('R2',[]),('attitude',[0,1]),('velocity',[2,3,4]),
                                   ('rates',[5,6,7]),('heading',[]),('R3',list(range(8)))]:
                    x = sim.copy()
                    x[:,k-1,axes] = truth[:,25+k,axes]
                    heading = est.copy()
                    if name in ('heading','R3'):
                        heading[:,k-1] = yaw[:,25+k]
                    y, h, psi = relative_history(truth,x,yaw,heading,k,'R2')
                    hist, un = net.prepare(torch.from_numpy(y),torch.from_numpy(h),plan,None,None)
                    tape = torch.cat([un,net.features(angle)],dim=-1)
                    p,_ = predictions(net,hist,tape,psi,50-k)
                    error = np.square(p-truth[:,26+k:],dtype=np.float64)
                    errs.setdefault(name,[]).append(error)
            for name, elements in errs.items():
                ax = np.sqrt(np.concatenate(elements).mean((0,1)))
                result.append((seed,date,flight,name,len(ids),*ax,np.linalg.norm(ax[2:5]),np.linalg.norm(ax[5:])))
    metrics = [*AXES,'v_vec','w_vec']
    table = pd.DataFrame(result,columns=['seed','date','flight','observed_endpoint','n',*metrics])
    table.to_csv(HERE/'endpoint_flights.csv.gz',index=False)
    avg = table.groupby(['seed','date','observed_endpoint'])[metrics].mean().groupby('observed_endpoint').mean()
    avg.to_csv(HERE/'endpoint_summary.csv')
    main = pd.read_csv(HERE/'summary.csv').query("reset_ms==500 and clock=='original' and B=='full' and band=='suffix'").set_index('model')
    np.testing.assert_allclose(avg.loc[['R2','R3']],main.loc[['R2','R3'],metrics],atol=1e-5)


if __name__ == '__main__':
    main()
