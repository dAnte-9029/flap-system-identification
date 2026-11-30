"""Independent reproducibility checks on the locked support and train-only frequency fit."""
from frequency import *
import subprocess

def main():
    frozen='b451a41'
    w=OUT/'window_contract.csv.gz'
    historical=subprocess.check_output(['git','show',f'{frozen}:experiments/mission_expanded/results/window_contract.csv.gz'],cwd=ROOT)
    assert hashlib.sha256(historical).hexdigest()==digest(w)
    cfg=json.loads((OUT/'split.json').read_text());r=rows()
    inv=pd.read_csv(OUT/'identity.csv')
    hashes=set(inv.loc[inv.protected,'identity'].dropna())
    assert not hashes&set(r.sha256)
    assert not set(r[r.split=='train'].sha256)&set(r[r.split=='dev'].sha256)
    assert not set(cfg['dev_dates'])&set(cfg['train_dates'])
    assert not r.duplicated(['sha256','t_us']).any()
    spans=r.groupby(['log','flight','date','split','sha256']).utc_us.agg(['min','max']).reset_index()
    spans.to_csv(OUT/'physical_flights.csv',index=False)
    for _,g in spans.groupby('date'):
        for a in g.itertuples():
            assert g[(g.log!=a.log)&(g['max']+1000000>=a.min-520000)&(g['min']-520000<=a.max+1000000)].empty
    clock=json.loads((OUT/'clocks.json').read_text())
    checks=[]
    for key in ['mission','mixed']:
        sel=r[(r.split=='train')&((r['mode']==3) if key=='mission' else True)]
        b,tr=load(sel);model,_=fit(b,tr)
        err=max(abs(model[k]-clock[key][k]) for k in model)
        assert err<1e-8,err
        checks.append(dict(contract=key,logs=tr.sha256.nunique(),date_count=tr.date.nunique(),windows=len(tr),
                          frozen_fit_max_difference=err))
    pd.DataFrame(checks).to_csv(OUT/'train_only_refit_check.csv',index=False)
if __name__=='__main__':main()
