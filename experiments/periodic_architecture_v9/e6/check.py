"""Independently check estimands with weighted least squares, sampled whole flights and residual correlations."""
from regression import *
d=pd.read_parquet(OUT/"development_windows.parquet").query("axis=='q'")
ref=seed_errors(d,"transformer")
tcn=seed_errors(d,"tcn")
sc=pd.read_csv(OUT/"development_scales.csv").query("reference=='transformer' and axis=='q'").set_index("variable")
x=((d[PRIMARY]-sc.dev_mean[PRIMARY])/sc.dev_sd[PRIMARY]).to_numpy()
y=outcomes(ref,tcn,sc.eps.iloc[0]).mean(1)
np.testing.assert_allclose(y[:,0],ref.mean(1)-tcn.mean(1))
flights=d.flight.to_numpy()
labels,codes=np.unique(flights,return_inverse=True)
n=len(labels)
w=weights(flights)
intercepts=np.eye(n)[codes]
design=np.column_stack([intercepts,x])
def independent(a,b,w):
    keep=w>0
    return np.linalg.lstsq(a[keep]*np.sqrt(w[keep,None]),b[keep]*np.sqrt(w[keep,None]),rcond=None)[0]
g,r,s=flight_moments(x,y,flights)
beta,p=fit(g.mean(0),r.mean(0),s.mean(0))
np.testing.assert_allclose(beta,independent(design,y,w)[n:],atol=3e-12)
adj=np.column_stack([intercepts,x[:,1:]])
targets=np.column_stack([x[:,0],y])
rx=targets-adj@independent(adj,targets,w)
cor=weighted_corr(rx,w)[0,1:]
np.testing.assert_allclose(p[0],cor,atol=3e-12)
print("Explicit flight-indicator WLS and partial correlations agree on observed data.")
bs,ps=bootstrap(g,r,s)
counts=np.random.default_rng(17).multinomial(n,np.ones(n)/n,size=2000)
for i in [0,29,499,1999]:
    coef=independent(design,y,w*counts[i,codes])
    np.testing.assert_allclose(bs[i],coef[n:],atol=4e-12)
saved=pd.read_parquet(OUT/"effects.parquet").query("reference=='transformer' and axis=='q' and population=='development' and spec=='primary' and metric=='mse_gap' and stat=='per_x_sd'").set_index("feature").loc[PRIMARY]
np.testing.assert_allclose(saved.estimate,beta[:,0])
np.testing.assert_allclose(saved.lower,np.quantile(bs[:,:,0],.025,axis=0))
np.testing.assert_allclose(saved.upper,np.quantile(bs[:,:,0],.975,axis=0))
print("Four cluster-bootstrap draws match explicit WLS refits; 2000-draw interval reproduced.")
for pop,nf,nw in zip(POPS,[27,28],[2851,3382]):
    rows=pd.read_parquet(OUT/f"{pop}_windows.parquet")
    assert rows.flight.nunique()==nf and len(rows)==nw*6
    assert not rows.duplicated(["window","axis"]).any()
    assert np.isfinite(rows[FEATURES]).all().all()
    np.testing.assert_allclose(rows.strength,(rows.harmonic_rms/rows.within_rms)**2,atol=1e-11)
    print(pop,"unique windows/axes, native amplitude identity and feature finiteness passed.")
