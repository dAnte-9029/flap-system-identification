"""T01 train-only predictions to daily statistics. Validate against T01."""
import io
import subprocess
import pandas as pd
from design import *


def recover():
    m = t.Mission()
    files = {Path(r.file).name:r for r in t.table("harmonic_history_v21","sha256.csv").itertuples()}
    for name in ("train.csv.gz","train_y.npy","train_u.npy","train_phase.npy"):
        assert files[name].sha256 == m.src[name][1]
    raw = subprocess.check_output(['git','show',C['base']+':experiments/mission_p1_s02_t01/scores.csv.gz'])
    ref = pd.read_csv(io.BytesIO(raw),compression='gzip')
    data = {}
    for f in range(3):
        keys = m.keys(f,support='dense')
        i = m.positions(f,'eval',keys)
        np.testing.assert_array_equal(i,m.rows.groupby('fold').indices[f])
        pred = {}
        for n,arm in [('F','M14M10_T3'),('W','wide')]:
            for s in C['seeds']:
                r = files[f'{arm}_{s}_fold{f}.npy']
                assert t.sha256(Path(r.file).read_bytes()).hexdigest()==r.sha256
                v = np.load(r.file)
                assert v.shape==(len(i),50,8)
                pred[n,str(s)] = v[:,:,2:].astype(float)
        for a,b in [(17,23),(17,42),(23,42)]:
            pred['WW',f'{a}+{b}'] = (pred['W',str(a)]+pred['W',str(b)])/2
        for (n,s),v in pred.items():
            for support,mask in [('TS',m.ts[i]),('dense',np.ones(len(i),bool))]:
                data.setdefault(f'{n}/{s}/{support}',[]).append(score.score(m,f,keys[mask],v[mask],support))
    data = {k:np.concatenate(v) for k,v in data.items()}
    for n in ['F','W','WW']:
        for support in ['TS','dense']:
            avg = np.mean([v for k,v in data.items() if k.startswith(n+'/') and k.endswith('/'+support)],(0,1))
            x = ref.query('support==@support and model==@n').pivot(index='period',columns='axis',values='mse')
            np.testing.assert_allclose(avg,x.loc[score.periods,score.cols],rtol=1e-8,atol=1e-12)
    np.savez(O/'legacy.npz',**data)
    print('T01 F W WW all matched')


if __name__=='__main__':
    recover()
