"""Independent algebra, admission, support, persisted results and bootstrap checks."""
from analyze import *
from beat_errors import decode
from statistics import cluster_ci
from pypdf import PdfReader


def test_orthogonal_cycles():
    # Pure between-beat first-order motion has zero shared coefficients on a balanced grid.
    n=24
    phi=np.arange(3*n)*TAU/n+TAU/(2*n)
    beat_id=np.arange(3*n)//n
    bet=np.array([-1.,0.,1.])[beat_id]*np.cos(phi)
    high=.3*np.sin(4*phi)
    x=np.zeros((3*n,16,3))
    x[:,1:,0]=(bet+high)[:,None]
    accepted=[(b,np.flatnonzero(beat_id==b),4,.3) for b in range(3)]
    mse,*_=split(phi,x,np.zeros_like(x),accepted,3)
    np.testing.assert_allclose(mse[:,0,2],0,atol=1e-12)
    np.testing.assert_allclose(mse[:,0,3],np.mean(bet**2),atol=1e-12)
    np.testing.assert_allclose(mse[:,0,4],np.mean(high**2),atol=1e-12)
    np.testing.assert_allclose(mse[:,0,5],0,atol=1e-12)
    # Even densely measured high-frequency beats are limited by 50 Hz prediction nodes.
    assert supported(phi[:n],np.arange(n)*.12/n,0,.12,0)<3
    filled=np.repeat([[1.,2.]],5,axis=0)
    np.testing.assert_allclose(cluster_ci(filled),[[1,1,1],[2,2,2]])
    print("Synthetic nested projection, high-order energy, model Nyquist support and cluster bootstrap passed.")


def verify(pop):
    directory=OUT/pop
    parts=[pd.read_parquet(directory/f"windows_{v}.parquet") for v in ("primary","low2","high_support")]
    base,low,high=parts
    keys=["flight","window","axis","model","seed"]
    pd.testing.assert_frame_equal(base[keys],low[keys])
    np.testing.assert_allclose(base.total,low.total,atol=1e-14)
    for frame in parts:
        assert frame.groupby(["window","axis"]).size().eq(15).all()
        assert frame[keys].duplicated().sum()==0
        np.testing.assert_allclose(frame.total,frame[METRICS[1:]].sum(1),atol=1e-10)
    assert not len(pd.MultiIndex.from_frame(high[keys]).difference(pd.MultiIndex.from_frame(base[keys])))
    screen=pd.read_parquet(directory/"screen.parquet")
    assert screen.loc[screen.max_order>=3,"samples"].min()>=10
    # Reproduce each B window/support from the independent admission table.
    for degree,frame in [(3,base),(4,high)]:
        for ch in "vw":
            g=screen[(screen.max_order>=degree)&(screen.channel==ch)].groupby("window").size()
            assert set(g.index[g>=2])==set(frame.loc[frame.axis==("q" if ch=="w" else "vD"),"window"])
    for path in directory.glob("*.pdf"):
        assert len(PdfReader(path).pages)==1
    index=pd.read_csv(directory/"coefficient_index.csv").iloc[0]
    sample=decode(directory/index.file,index.first_window,"q","B")
    assert len(sample)>0 and (sample["phase_mae_deg"].between(0,180)).all()
    sample.to_csv(directory/"q_first_beat_errors.csv",index=False)
    print(pop,"native outputs all closed; identical low2 support; order4 subset and model memberships verified; per-beat decoder and PDFs passed.")


if __name__=="__main__":
    test_orthogonal_cycles()
    for pop in ("development","historical_holdout"):verify(pop)
