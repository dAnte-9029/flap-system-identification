"""Extra prehistory for the AVG tokens and encoder period strictly available at decision time."""
import json
import numpy as np
import pandas as pd
from protocol import *
from prepare import clocks

def main():
    _,d=registry("velocity_rate")
    meta={a["flight_id"]:a for a in json.loads((d/"flight_provenance.json").read_text()) if a["split"] in ("train","validation")}
    for part in ("train","validation"):
        enc=pd.read_parquet(d/f"native_encoder_count_{part}.parquet").groupby("flight_id")
        ids=pd.read_parquet(CACHE/part/"windows.parquet")
        rows=[]
        for f,g in ids.groupby("flight"):
            et,av,rev,T=clocks(enc.get_group(f),meta[f]["transmission_ratio"])
            for tr,windows in g.groupby("trace"):
                with np.load(CACHE/part/(tr+".npz")) as a: traces={k:a[k] for k in a.files if k.startswith(("pub","t","left"))}
                for row in windows.itertuples():
                    dec=row.decision_us*1e-6;ix=av.searchsorted(dec,"right")-1
                    assert ix>=0 and av[ix]<=dec and et[ix]<=dec
                    rec=dict(index=row.Index,window=row.window,flight=f,known_period=T[ix],encoder_age=dec-et[ix],period_valid=bool(np.isfinite(T[ix]) and .06<=T[ix]<=.6 and dec-et[ix]<=.05))
                    tokens=dec+np.arange(-20,1)*.02
                    for ch in "vw":
                        t,pub=traces["t"+ch],traces["pub"+ch]
                        sel=pub.searchsorted(tokens+1e-12,"right")-1
                        left=traces["left"+ch][sel]
                        first=t.searchsorted(left,"right")-1
                        assert (first>=0).all()
                        rec["oldest_raw_s_"+ch]=dec-t[sel].min()
                        rec["oldest_avg_s_"+ch]=dec-t[first].min()
                        rec["avg_extra_s_"+ch]=t[sel].min()-t[first].min()
                        rec["initial_avg_span_s_"+ch]=dec-t[first[-1]]
                        rec["B1_support_s_"+ch]=max(rec["oldest_raw_s_"+ch],rec["initial_avg_span_s_"+ch])
                        rec["B2_support_s_"+ch]=rec["oldest_avg_s_"+ch]
                        rec["extra_B2_over_B1_s_"+ch]=rec["B2_support_s_"+ch]-rec["B1_support_s_"+ch]
                    rows.append(rec)
        frame=pd.DataFrame(rows).set_index("index").sort_index()
        assert frame.window.to_list()==ids.window.to_list()
        frame.to_parquet(OUT/(part+"_history_support.parquet"),index=False)
if __name__=="__main__":main()
