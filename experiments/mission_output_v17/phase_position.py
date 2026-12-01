"""Stratify the contemporaneous and lagged Jacobian by the model clock's current phase."""
from phase_task import *


def main():
    _, r, rows = dataset("dev")
    entries=[]
    for name in (COMBINED,AB_PHASE):
        saved=np.load(ROOT/"predictions"/f"h1_jacobian_{name}.npz")
        ids=pd.Series(np.arange(len(rows)),index=rows).loc[saved["rows"]].to_numpy()
        j=saved["jacobian"]
        ph=saved["native"]
        phase_error=np.angle(np.exp(1j*(saved["measured"]-ph)))
        angular_bin=(np.mod(ph,2*np.pi)*8/(2*np.pi)).astype(int).clip(0,7)
        for k in range(50):
            diag=j[:,k,:,k]
            past=(j[:,k,:,:k]**2).sum(-1)
            for date,ii in r.iloc[ids].groupby("date").indices.items():
                for group in range(8):
                    ix=ii[angular_bin[ii,k]==group]
                    if not len(ix): continue
                    for a,axis in enumerate(("vD","p","q","r")):
                        entries.append((name,date,k+1,axis,group,len(ix),(diag[ix,a]**2).sum(),
                                        past[ix,a].sum(),np.abs(phase_error[ix,k]).sum()))
    pd.DataFrame(entries,columns="model date lead axis bin n diag_sse past_sse phase_ae".split()).to_parquet(ROOT/"results/h1_phase_position.parquet",index=False)


if __name__=="__main__": main()
