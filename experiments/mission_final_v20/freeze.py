from evaluation import *
import hashlib
def main():
    torch.set_num_threads(1)
    rows=[]
    for split,seed,fold in [('dev',s,None) for s in SEEDS]+[('train',17,f) for f in range(3)]:
        frame=v16.roster(split)
        frame=frame.query("scope=='new_mission'") if fold is None else frame[frame.fold==fold]
        pred=predictions(split,'Full',seed,fold,frame)
        suffix=str(seed)+('' if fold is None else f'_fold{fold}')
        dest=OUT/'predictions'/f'Full_{suffix}.npy'
        if not dest.exists():np.save(dest,pred)
        weight=V19/'weights'/f'joint_direct_{suffix}.pt'
        rows.append((split,seed,fold,len(frame),str(weight.relative_to(OUT.parent)),hashlib.sha256(weight.read_bytes()).hexdigest(),str(dest.relative_to(OUT))))
    pd.DataFrame(rows,columns='split seed fold windows weight sha256 prediction'.split()).to_csv(OUT/'deployment_archive.csv',index=False)
if __name__=='__main__':main()
