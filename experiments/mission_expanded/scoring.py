"""End-to-end prediction from history + planned controls + origin measurements only."""
import time
from model import *
from data import rows,load
from compare import load_predictor
from catalog import SETTINGS

def scope(r):
    return np.select([r.cohort=='G0',(r.date=='2026-09-07')&(r['mode']==3),r['mode']==3,r.date=='2026-09-07'],
                     ['G0','sep7_other','new_mission','sep7_stabilized'],default='new_stabilized')

def settings(arm):
    key=types(arm)
    stats=json.loads((OUT/'stats.json').read_text());clocks=json.loads((OUT/'clocks.json').read_text())
    if arm=='mixed':return dict(stats['mission'],em=stats['mixed']['em'],es=stats['mixed']['es']),clocks['mission']
    return stats[key],clocks[key]

class Deploy(nn.Module):
    def __init__(self,net,name,arm,stat,clock):
        super().__init__();self.net=net;self.name=name;self.mixed=arm=='mixed'
        for k in ('ym','ys','um','us','em','es'):
            self.register_buffer(k,torch.as_tensor(stat[k],dtype=torch.float32))
        self.delay=int(clock['delay']);self.gain=float(clock['gain']);self.bias=float(clock['bias'])
        lag=torch.arange(50,dtype=torch.float64)
        self.register_buffer('free',clock['p']**(lag+1))
        L=lag[:,None]-lag
        self.register_buffer('kernel',(1-clock['p'])*clock['p']**L.clamp_min(0)*(L>=0))
    def forward(self,y,head,u,origin,extra):
        un=(u-self.um)/self.us
        history=[(y-self.ym)/self.ys,head,un[:,:26]]
        plan=[un[:,26:]]
        if self.mixed:
            ex=(extra-self.em)/self.es;history.append(ex[:,:26])
            if self.name=='Transformerphase':plan.append(ex[:,26:])
        if self.name=='M5plain':plan.append(un.new_zeros((len(u),50,4)))
        if self.name in PHASE:
            demand=u[:,26-self.delay:76-self.delay,2].double()
            hz=origin[:,1:2].double()*self.free+(self.bias+self.gain*demand)@self.kernel.T
            prev=torch.cat([origin[:,1:2],hz[:,:-1]],1)
            phi=origin[:,:1]+torch.cumsum(.02*np.pi*(hz+prev),1)
            plan.append(torch.stack([phi.cos(),phi.sin(),(2*phi).cos(),(2*phi).sin()],-1).float())
        if self.mixed and self.name=='M5':plan.append(ex[:,26:])
        return self.net(torch.cat(history,-1),torch.cat(plan,-1))[:,:,:8]*self.ys+self.ym

def input_args(b):
    return [tensor(x) for x in [b['y'][:,:26],b['head'][:,:26],b['u'],b['phase'][:,25],b['extra']]]

def metrics(pred,b,r,model,seed,arm,schedule,step):
    rec=[];bands=[]
    for (group,date,flight),ix in r.groupby(['scope','date','flight']).indices.items():
        a,c=score(pred[ix],b['y'][ix,26:],b['pos'][ix],b['psi'][ix],model=='HoldState')
        key=dict(scope=group,date=date,flight=flight,n=len(ix),model=model,seed=seed,arm=arm,schedule=schedule,step=step)
        rec.extend([dict(**key,**v) for v in a]);bands.extend([dict(**key,**v) for v in c])
    return rec,bands

@torch.inference_mode()
def evaluate_model(net,b,r,model,seed,arm,schedule,step,args):
    net.eval()
    pred=torch.cat([net(*[x[i:i+256] for x in args]) for i in range(0,len(r),256)]).cpu().numpy()
    assert np.isfinite(pred).all()
    one=[x[:1] for x in args]
    for _ in range(5):net(*one)
    times=[]
    for _ in range(24):
        torch.cuda.synchronize();t=time.perf_counter_ns();net(*one);torch.cuda.synchronize();times.append((time.perf_counter_ns()-t)/1e6)
    timing=dict(arm=arm,schedule=schedule,model=model,seed=seed,step=step,parameters=sum(p.numel() for p in net.parameters()),
                median_ms=np.median(times),p90_ms=np.quantile(times,.9))
    return *metrics(pred,b,r,model,seed,arm,schedule,step),timing

def dev():
    r=rows().query("split=='dev'").copy();r['scope']=scope(r)
    return load(r)

def write(name,rec,bands,cost):
    dest=OUT/'evaluation';dest.mkdir(exist_ok=True)
    pd.DataFrame(rec).to_csv(dest/(name+'_metrics.csv.gz'),index=False)
    pd.DataFrame(bands).to_csv(dest/(name+'_bands.csv.gz'),index=False)
    pd.DataFrame(cost).to_csv(dest/(name+'_cost.csv'),index=False)

def baseline():
    gpu();b,r=dev();args=input_args(b)
    rec=[];bands=[];cost=[]
    for name in ['HoldState','ConstantVelocity']:
        vals=np.broadcast_to(b['y'][:,25:26],b['y'][:,26:].shape)
        x,y=metrics(vals,b,r,name,0,'simple','none',0);rec+=x;bands+=y
    for name,(loss,sched) in SETTINGS.items():
        for seed in SEEDS:
            older,_=load_predictor(name,loss,sched,seed)
            stat,clk=settings('D0')
            model=Deploy(older.net,name,'D0',stat,clk).cuda()
            x,y,t=evaluate_model(model,b,r,name,seed,'D0',sched,3200,args);rec+=x;bands+=y;cost.append(t)
    write('D0',rec,bands,cost)
    arch=pd.read_csv(V8/'results/per_flight.csv.gz')
    actual=pd.DataFrame(rec).query("scope=='G0' and arm=='D0'")
    arch=pd.concat([arch.query("model==@n and loss==@lo and schedule==@sc and step==3200") for n,(lo,sc) in SETTINGS.items()])
    keys=['model','seed','flight','horizon']
    both=actual.merge(arch,on=keys,suffixes=('','_v8'),validate='one_to_one')
    assert len(both)==336 and (both.n==both.n_v8).all()
    cols=AXES+['v_vec','w_vec','position_vec','vN','vE','v_horizontal']
    delta=max((both[c]-both[c+'_v8']).abs().max() for c in cols)
    assert delta<5e-5,delta
    (OUT/'baseline_check.json').write_text(json.dumps(dict(rows=len(both),g0_max_abs=delta,weights=21))+'\n')

if __name__=='__main__':baseline()
