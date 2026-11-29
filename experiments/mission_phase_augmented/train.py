import argparse
import csv
import time

import torch

from models import CFG, RESULT, WEIGHTS, PhaseClock, inputs, load_split, make, rate, weight_path


def fit(model_id, seed, train, stats, clock):
    steps = CFG['checkpoints']
    paths = [weight_path(model_id,seed,n) for n in steps]
    if any(p.exists() for p in paths):
        raise FileExistsError(paths)
    torch.manual_seed(seed)
    device = train['x'].device
    net = make(model_id).to(device)
    rng = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(net.parameters(),lr=rate(1))
    rows = torch.arange(CFG['batch_size'],device=device)
    offsets = torch.arange(26,device=device)
    history = train['x'][:,:26]
    features = clock(history,train['future'],train['origin_phase_hz'])
    scheduled = inputs(model_id,train['future'],features)
    losses, curve = [], []
    torch.cuda.synchronize()
    start = time.perf_counter()
    logpath = RESULT/'training'/f'{model_id}_{seed}.csv'
    with logpath.open('x') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow(['step','lr','physical_mse','latent_mse','seconds'])
        for step in range(1,steps[-1]+1):
            opt.param_groups[0]['lr'] = rate(step)
            ids = torch.randint(len(history),(len(rows),),generator=rng).to(device)
            k = torch.randint(1,51,(len(rows),),generator=rng).to(device)
            pred = net(history[ids],scheduled[ids])
            teacher = net.encode(train['x'][ids[:,None],k[:,None]+offsets])
            phys = (pred[:,:,:8]-train['target'][ids]).square().mean()
            latent = (pred[rows,k-1,8:]-teacher).square().mean()
            opt.zero_grad()
            (phys+CFG['consistency']*latent).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),CFG['grad_clip'],error_if_nonfinite=True)
            opt.step()
            losses.append(torch.stack((phys.detach(),latent.detach())))
            if step%400==0:
                avg = torch.stack(losses).mean(0).tolist()
                elapsed = time.perf_counter()-start
                curve.append([step,*avg])
                writer.writerow([step,rate(step),*avg,elapsed])
                f.flush()
                losses.clear()
                print(model_id,seed,step,round(avg[0],5),round(elapsed,2),flush=True)
            if step in steps:
                ck = dict(model=net.state_dict(),kind=model_id,seed=seed,steps=step,stats=[v.cpu() for v in stats],
                          seconds=elapsed,curve=list(curve),gpu=torch.cuda.get_device_name(device))
                path = weight_path(model_id,seed,step)
                temp = path.with_suffix('.tmp')
                torch.save(ck,temp)
                temp.replace(path)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('runs',nargs='+',help='MODEL:SEED')
    args = parser.parse_args()
    torch.set_num_threads(1)
    (train,_), stats = load_split('cuda')
    clock = PhaseClock(stats).cuda()
    WEIGHTS.mkdir(parents=True,exist_ok=True)
    (RESULT/'training').mkdir(parents=True,exist_ok=True)
    for run in args.runs:
        model, seed = run.split(':')
        fit(model,int(seed),train,stats,clock)
