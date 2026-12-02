from evaluation import *
from benchmark import load
@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    losses=[]
    tracks=[]
    r=v16.roster('dev').query("scope=='new_mission'")
    inp=arrays('dev')
    for arm in ('GRUcontext','Transformer','Base','C','TransformerD2','V2','Full','wide','mlp','M5','GRU','LSTM','MLP'):
        for seed in SEEDS:
            model,path,_=load(arm,seed)
            tag=path.stem.removesuffix('_8000')
            log=pd.read_csv(path.parents[1]/'logs'/f'{tag}.csv')
            for k,l in zip(log.step,log['physical' if 'physical' in log else 'l2']):
                losses.append((arm,seed,k,l))
            if arm not in ('Base','C','TransformerD2','V2'):continue
            for step in (3200,4800,5600,6400,7200,8000):
                dest=path.with_name(f'{tag}_{step}.pt')
                if arm=='Base' and step<=4800:dest=OUT.parent/'mission_phase_tcn/weights'/dest.name
                if not dest.exists():continue
                model.net.load_state_dict(checkpoint(dest)['network'])
                ids=r.index.to_numpy()
                pred=np.concatenate([model(*args(inp,ids[j:j+256])).numpy() for j in range(0,len(ids),256)])
                err=(pred-inp[0][ids,26:])**2
                for (date,flight),ii in r.groupby(['date','flight']).indices.items():
                    e=err[ii].mean((0,1))
                    tracks.append((arm,seed,step,date,flight,np.sqrt(e[2:5].sum()),np.sqrt(e[5:].sum())))
    pd.DataFrame(losses,columns='arm seed step weighted_l2'.split()).to_csv(OUT/'training_curves.csv',index=False)
    pd.DataFrame(tracks,columns='arm seed step date flight speed rate'.split()).to_parquet(OUT/'checkpoint_development.parquet',index=False)
if __name__=='__main__':main()
