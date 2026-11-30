from archives import *
from pypdf import PdfReader

def main():
    ids=members()
    cohort=ids[ids.train_steps.isin([25,100])]
    assert len(cohort)==114
    identity=pd.read_csv(HERE/"identity.csv")
    assert identity[["verified_weight","development","historical_holdout"]].all().all()
    for pop,nflight,nwin in (("development",27,2851),("historical_holdout",28,3382)):
        for folder,models in (("history",cohort),("native",cohort[cohort.arm.str.startswith("C")]),("diagnostics",cohort[cohort.arm.str.startswith("C")])):
            files=list((HERE/folder/pop).glob("*.parquet"))
            assert {p.stem for p in files}==set(models.id)
            for p in files:
                d=pd.read_parquet(p)
                assert d.flight.nunique()==nflight
                if folder=="history":
                    assert np.isfinite(np.concatenate(d["values"].values)).all()
                    assert d.groupby("flight").windows.first().sum()==nwin
                    if p.stem.startswith("tcn_"):
                        fixed=d.query("mode=='direct' and step>=50")
                        assert np.max(np.concatenate(fixed["values"].values))==0
                    if p.stem.startswith("transformer_"):
                        fixed=d.query("mode=='direct' and step==100")
                        assert np.max(np.concatenate(fixed["values"].values))==0
                else:
                    assert np.isfinite(d[["p","q","r","vN","vE","vD"]].to_numpy()).all()
        d=pd.read_parquet(HERE/(pop+"_windows.parquet"))
        assert d.window.nunique()==nwin and len(d)==6*nwin and not d.isna().any().any()
        sums=pd.read_parquet(HERE/(pop+"_components.parquet"))
        assert len(sums)==15*nflight*6*5
        np.testing.assert_allclose(sums.total,sums[["slow","harmonic","residual","slow_harmonic","slow_residual","harmonic_residual"]].sum(axis=1),atol=1e-10)
    for p in HERE.glob("*.pdf"):
        assert len(PdfReader(p).pages)>0
    print("Verified model coverage, finite outputs, flight/window support, decomposition, gradient support, PDF containers.")
if __name__=="__main__":main()
