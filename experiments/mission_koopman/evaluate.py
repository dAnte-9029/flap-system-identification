"""Flight-equal physical scoring, matched natural events, and exact linear step responses."""
import argparse

import numpy as np
import pandas as pd
import torch

from experiment import AXES, OUT, Model, load_data, rotate

INPUTS = ['roll_sp','pitch_sp','thrust']
FRAMES = ('ned','local')


def event_features(bundle):
    y = bundle['y'].numpy()
    heading = bundle['heading'].numpy()
    u = bundle['u'].numpy()
    actions = u[:,26:]
    change = actions[:,15:20].mean(1)-actions[:,0]
    context = np.column_stack((y[:,25],y[:,25]-y[:,:10].mean(1),heading[:,25],
                               u[:,:26].mean(1),actions[:,0]))
    return context,change


def match_events(train, val):
    base_train, dc_train = event_features(train)
    base, dc = event_features(val)
    lo, hi = np.quantile(np.abs(dc_train),[.25,.75],axis=0)
    rows = val['rows']
    pairs = []
    for j in range(3):
        other = np.arange(3)!=j
        scale = np.column_stack((base_train,dc_train[:,other])).std(0).clip(.00001)
        feat = np.column_stack((base,dc[:,other]))/scale
        for flight,group in rows.groupby('log_id'):
            t = rows.origin_timestamp_us.to_numpy()/1e6
            ix = group.index.to_numpy()
            used_times = []
            for a in ix[np.abs(dc[ix,j])>=hi[j]]:
                if any(abs(t[a]-s)<1.52 for s in used_times):
                    continue
                quiet = ix[(np.abs(dc[ix,j])<=lo[j]) & (np.abs(t[ix]-t[a])>=1.52)]
                for s in used_times:
                    quiet = quiet[np.abs(t[quiet]-s)>=1.52]
                if not len(quiet):
                    continue
                distance = np.sqrt(((feat[quiet]-feat[a])**2).mean(1))
                best = distance.argmin()
                b = quiet[best]
                used_times.extend([t[a],t[b]])
                pairs.append(dict(input=INPUTS[j],flight=flight,event=int(a),match=int(b),
                                  event_id=rows.window_id[a],match_id=rows.window_id[b],
                                  sign=np.sign(dc[a,j]-dc[b,j]),distance_sd=distance[best],
                                  **dict(zip(INPUTS,dc[a]-dc[b]))))
    return pd.DataFrame(pairs),hi


def velocity_ned(y, bundle):
    v=y.copy()
    v[...,2:5] = rotate(v[...,2:5],-bundle['psi'].numpy())
    return v


def scores(pred, actual, bundle, frame, kind, h, mode, mask, cohort):
    frame_output = pred
    pred = velocity_ned(pred,bundle)
    obs = velocity_ned(actual,bundle)
    local_err = frame_output-actual
    err = pred-obs
    positions = bundle['pos'].numpy()
    pos_err = np.cumsum(.02*pred[:,:,2:5],axis=1)-(positions[:,1:]-positions[:,:1])
    rows = []
    for flight, group in bundle['rows'].groupby('log_id'):
        ix = group.index[mask[group.index]].to_numpy()
        if not len(ix): continue
        for horizon, sl in [('wave',slice(None)),('200ms',slice(9,10)),('500ms',slice(24,25)),('1s',slice(49,50))]:
            e = err[ix,sl]
            rms = np.sqrt((e**2).mean((0,1)))
            hr = np.linalg.norm(rms[2:4]);vr = np.linalg.norm(rms[2:5]);wr = np.linalg.norm(rms[5:])
            pos = np.sqrt(np.square(pos_err[ix,sl]).sum(-1).mean())
            rms_local = np.sqrt((local_err[ix,sl,2:4]**2).mean((0,1)))
            rows.append(dict(frame=frame,model=kind,h=h,mode=mode,cohort=cohort,flight=flight,n=len(ix),
                             horizon=horizon,**dict(zip(AXES,rms)),v_horizontal=hr,v_vec=vr,w_vec=wr,
                             position_vec=pos,v_frame_x=rms_local[0],v_frame_y=rms_local[1]))
    return rows


@torch.no_grad()
def evaluate(widths, destination):
    destination.mkdir(exist_ok=True,parents=True)
    metric_rows, wave_rows, step_rows, event_rows, fits = [],[],[],[],[]
    datasets = {f:load_data(f,'cpu') for f in FRAMES}
    (train,val),_ = datasets['ned']
    events, amps = match_events(train,val)
    events.to_csv(destination/'pairs.csv',index=False)
    roll_threshold = np.quantile(train['rows'].roll_range_rad,.75)
    big_roll = val['rows'].roll_range_rad.to_numpy()>=roll_threshold
    for frame in FRAMES:
        (_,bundle),stats = datasets[frame]
        rows = bundle['rows']
        assert rows.window_id.equals(val['rows'].window_id)
        ymean,yscale,um,us=stats
        actual = bundle['y'][:,26:].numpy()
        origin = bundle['y'][:,25:26].numpy()
        hist = bundle['x'][:,:26]
        u = bundle['future']
        cases = ([('persistence',0)] if 16 in widths else [])+[(kind,h) for kind in ['autonomous','nonlinear','koopman'] for h in widths]
        for kind,h in cases:
            if kind=='persistence':
                modes={'logged':np.broadcast_to(origin,actual.shape)}
            else:
                ck=torch.load(OUT/f'{frame}_{kind}_{h}.pt',map_location='cpu',weights_only=True)
                assert ck['steps']==1600 and all(torch.allclose(x,y,atol=2e-5,rtol=2e-5) for x,y in zip(stats,ck['stats']))
                fits.append(dict(frame=frame,model=kind,h=h,steps=ck['steps'],seconds=ck['seconds'],
                                 first400_loss=ck['curve'][0][1],last400_loss=ck['curve'][-1][1],
                                 latent_last=ck['curve'][-1][2]))
                model=Model(kind,h).eval()
                model.load_state_dict(ck['model'])
                def predict(commands):
                    return torch.cat([model(x,c)[:,:,:8]*yscale+ymean for x,c in zip(hist.split(96),commands.split(96))]).numpy()
                modes={'logged':predict(u)}
                if kind!='autonomous':
                    modes['hold']=predict(u[:,:1].expand_as(u))
                if kind=='koopman':
                    A=torch.eye(8+h)+model.drift.weight
                    B=model.input.weight
                    base=model(hist[:1],u[:1])
                    for j,amp in enumerate(amps):
                        for sign in [-1,1]:
                            jump = B[:,j]*(amp*sign/us[j])
                            z=torch.zeros_like(jump)
                            pert=u[:1].clone()
                            pert[:,:,j]+=amp*sign/us[j]
                            numeric=(model(hist[:1],pert)-base)[0,:,:8]*yscale
                            for k in range(50):
                                z=A@z+jump
                                dy=z[:8]*yscale
                                torch.testing.assert_close(numeric[k],dy,atol=4e-5,rtol=2e-4)
                                step_rows.append(dict(frame=frame,h=h,input=INPUTS[j],amplitude=amp*sign,
                                                      time=.02*(k+1),**dict(zip(['roll','pitch','vx','vy','vD','p','q','r'],dy.tolist()))))
            for mode,pred in modes.items():
                for cohort, mask in [('all',np.ones(len(rows),bool)),('roll_active',big_roll)]:
                    metric_rows.extend(scores(pred,actual,bundle,frame,kind,h,mode,mask,cohort))
                if h not in (0,16): continue
                # Compare all primary predictions in the same origin-heading frame for event matching.
                delta=velocity_ned(pred-origin,bundle)
                truth=velocity_ned(actual-origin,bundle)
                psi=datasets['local'][0][1]['psi'].numpy()
                for a in (delta,truth):
                    a[:,:,2:5]=rotate(a[:,:,2:5],psi)
                if mode=='logged':
                    common_err=velocity_ned(pred,bundle)-velocity_ned(actual,bundle)
                    for flight, group in rows.groupby('log_id'):
                        pointwise=np.sqrt((common_err[group.index]**2).mean(0))
                        for k,rmse in enumerate(pointwise):
                            wave_rows.append(dict(frame=frame,model=kind,h=h,flight=flight,time=.02*(k+1),
                                                  **dict(zip(AXES,rmse))))
                for channel, group in events.groupby('input'):
                    for sign, side in group.groupby('sign'):
                        for flight, pairs in side.groupby('flight'):
                            a,b=pairs.event.to_numpy(),pairs.match.to_numpy()
                            observed=truth[a]-truth[b]
                            predicted=delta[a]-delta[b]
                            for k in range(50):
                                event_rows.append(dict(frame=frame,model=kind,h=h,mode=mode,input=channel,
                                    sign=sign,flight=flight,n=len(a),time=.02*(k+1),
                                    **{label+'_'+axis:value for label,values in [('obs',observed[:,k].mean(0)),('pred',predicted[:,k].mean(0)),
                                       ('rmse',np.sqrt(((predicted[:,k]-observed[:,k])**2).mean(0)))]
                                       for axis,value in zip(['roll','pitch','vf','vr','vD','p','q','r'],values)}))
            print('evaluated',frame,kind,h,flush=True)
    pd.DataFrame(wave_rows).to_csv(destination/'time_resolved_primary.csv',index=False)
    pd.DataFrame(fits).to_csv(destination/'training.csv',index=False)
    pd.DataFrame(step_rows).to_csv(destination/'steps.csv',index=False)
    pd.DataFrame(event_rows).to_csv(destination/'matched_curves.csv.gz',index=False)
    metrics=pd.DataFrame(metric_rows)
    metrics.to_csv(destination/'per_flight.csv',index=False)
    metrics.groupby(['frame','model','h','mode','cohort','horizon'])[AXES+['v_horizontal','v_vec','w_vec','position_vec','v_frame_x','v_frame_y']].mean().to_csv(destination/'summary.csv')
    obs=val['y'][:,26:,2:5].numpy()
    residual=np.cumsum(.02*obs,axis=1)-(val['pos'][:,1:]-val['pos'][:,:1]).numpy()
    pd.DataFrame([dict(flight=f,position_rms_1s=np.sqrt((residual[g.index,-1]**2).sum(-1).mean()))
                  for f,g in val['rows'].groupby('log_id')]).to_csv(destination/'position_consistency.csv',index=False)


if __name__=='__main__':
    torch.set_num_threads(1)
    parser=argparse.ArgumentParser()
    parser.add_argument('--widths',nargs='+',type=int,default=[8,16,32])
    parser.add_argument('--subdir',default='')
    args=parser.parse_args()
    evaluate(args.widths,OUT/args.subdir)
