from benchmark import *
@torch.inference_mode()
def main():
    v16.fit.gpu()
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    ids=np.flatnonzero(v16.roster('dev').scope=='new_mission')[:1]
    h=args(arrays('dev'),ids)[0]
    rows=[]
    for device in ('cpu','cuda'):
        hist=h.to(device)
        steps=torch.arange(1,51,device=device)[None,:,None]
        for arm in ('hold','linear'):
            def predict():
                if arm=='hold':
                    return hist[:,-1:].expand(-1,50,-1).clone()
                return hist[:,-1:]+steps*(hist[:,-1:]-hist[:,-6:-5])/5
            times=[]
            for i in range(140):
                ts=time.perf_counter_ns()
                predict()
                if device=='cuda':torch.cuda.synchronize()
                if i>=20:times.append((time.perf_counter_ns()-ts)/1e6)
            rows.append((arm,0,device,0,0,0,0,*np.percentile(times,[50,95])))
    file=OUT/'benchmark.csv'
    d=pd.read_csv(file)
    pd.concat([d[~d.arm.isin(['hold','linear'])],pd.DataFrame(rows,columns=d.columns)]).to_csv(file,index=False)
if __name__=='__main__':main()
