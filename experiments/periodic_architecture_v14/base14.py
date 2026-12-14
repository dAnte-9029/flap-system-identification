from pathlib import Path
import sys,os,subprocess
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'periodic_architecture_v12'))
from variants import *
import diagnostics as diag,archives,score
C=D/'cache'
O=D/'results'
X=sibling(10).parents[1].with_name('periodic-dynamics-architecture-comparison-v10-lite')/'experiments/periodic_architecture_v10/results'
os.environ.update(FLAP_PERIODIC_RUN_DIR=str(C),MPLCONFIGDIR=str(C/'mpl'))
study.OUT=C
nets=['tcn','transformer']
def weights():
    return pd.read_csv(O/'members.csv').set_index('id',verify_integrity=True)
def archive10(pop):
    return pd.read_parquet(X/pop/'flight_seed_axis_mse.parquet')
def audit():
    assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=X,text=True).strip()=='9ce012b9032e54d0ef58961d9ae027889f41094d'
    subprocess.run(['git','diff','--exit-code','HEAD','--','.', '../analyze.py'],cwd=X,check=True)
    matrix=pd.read_csv(X/'matrix_135.csv').merge(pd.read_csv(X/'local_weight_paths.csv'),on=['id','weight_sha256'],validate='1:1')
    assert len(matrix)==135
    src=archives.members().set_index('id')
    for i,r in matrix.iterrows():
        path=src.loc[r.id,'path'] if r.id in src.index else Path(r.local_weight_path)
        assert digest(path)==r.weight_sha256
        ck=torch.load(path,map_location='cpu',weights_only=True)
        assert ck['epoch']==r.selected_epoch
        for k in ['mean','scale']:matrix.loc[i,k]=json.dumps(ck['state'][k].tolist())
        matrix.loc[i,'path']=str(path)
    matrix.to_csv(O/'members.csv',index=False)
    for pop,(n,nw) in POPS.items():
        d=archive10(pop).query('scope=="full" and horizon==2')
        assert not d.duplicated(['flight','path','model','seed','train_steps']).any()
        assert len(d)==182*n and sorted(d.flight.unique())==archive.roster(pop)[0]
        a=d.query('train_steps==100').groupby(['model','path','seed'])[AXES].mean()
        roots=np.sqrt(a)
        roots['velocity']=np.sqrt(a.iloc[:,:3].sum(axis=1))
        roots['rate']=np.sqrt(a.iloc[:,3:].sum(axis=1))
        for k in ['raw','slow']:
            hold=np.sqrt(d[d.path==k+'_hold'][AXES].mean())
            ix=(a.index.get_level_values('path')=='C1_raw')==(k=='raw')
            roots.loc[ix,'relative_score']=(roots.loc[ix,AXES]/hold).mean(axis=1)
        tab=roots.groupby(level=[0,1]).mean()
        ref=pd.read_parquet(X/pop/'paired_statistics.parquet').query('scope=="full" and horizon==2 and kind=="performance" and steps==100').pivot(index=['model','path'],columns='metric',values='value')
        strict(tab,ref.loc[tab.index,tab.columns])
        print(tab.iloc[:,-3:].round(4))
        tab.to_csv(O/(pop+'_table.csv'))
        def diff(mode):
            b={}
            for m in nets:
                for arm in ['C1','C2','C3']:
                    vals=[]
                    for s in SEEDS:
                        name=f'{m}_{arm}_{s}_n100.parquet'
                        f=pd.read_parquet(old(8)/'native'/pop/name)
                        rd='moving' if arm=='C1' else 'native'
                        sub=f.query('mode==@mode and end==100 and readout==@rd').set_index('flight').sort_index()[AXES]
                        path='C1_avg' if arm=='C1' else arm
                        ref=d.query('train_steps==100 and model==@m and seed==@s and path==@path').set_index('flight').sort_index()[AXES]
                        assert sub.index.equals(ref.index)
                        if mode=='autonomous':np.testing.assert_allclose(sub,ref,atol=2e-5,rtol=5e-4)
                        vals.append(sub.mean().values)
                    b[m,arm]=np.array(vals)
            return (b[nets[1],'C1']-b[nets[1],'C2'])-(b[nets[0],'C1']-b[nets[0],'C2'])
        for mode in ['local','autonomous']:
            x=diff(mode);print(pop,mode,x[:,3:]*1000,x.mean(0)*1000,x.mean(0)[3:5].sum()/x.mean(0)[3:].sum())
    import preflight
    preflight.RES=O
    (O/HIST).mkdir(exist_ok=True)
    import shutil
    shutil.copy(old(12)/'results'/HIST/'windows.parquet',O/HIST/'windows.parquet')
    preflight.check_data()
    _,link,_,prov=checked(DEV)
    link.to_parquet(O/'development_windows.parquet')
    dump(O/'development_sources.json',prov)
if __name__=='__main__':audit()
