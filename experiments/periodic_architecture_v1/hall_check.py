"""Check the registered relative-turn scale against independently recorded Hall intervals."""
import json
import numpy as np
import pandas as pd
from common import CACHE,OUT,registry
from prepare import clocks

def main():
    _,d=registry("velocity_rate")
    meta={m["flight_id"]:m for m in json.loads((d/"flight_provenance.json").read_text()) if m["split"] in ("train","validation")}
    for split in ("train","validation"):
        e=pd.read_parquet(d/f"native_encoder_count_{split}.parquet").groupby("flight_id")
        hall=pd.read_parquet(d/f"native_hall_event_{split}.parquet")
        members=pd.read_parquet(CACHE/split/"windows.parquet").flight.unique()
        rows=[]
        for f,s in hall[hall.flight_id.isin(members)&hall.in_reviewed_flight].groupby("flight_id"):
            t=s.timestamp_us.to_numpy()*1e-6
            if len(t)<5:continue
            ratio=meta[f]["transmission_ratio"]
            et,av,rev,dur=clocks(e.get_group(f),ratio)
            delta=np.diff(np.interp(t,et,rev))
            # Single pulse, physical beat length and valid enclosing encoder samples.
            idx=et.searchsorted(t).clip(1,len(et)-1)
            ok=(np.diff(s.pulse_count)==1)&(np.diff(t)>.06)&(np.diff(t)<.6)
            aligned=(t>=et[0])&(t<=et[-1])&((et[idx]-et[idx-1])<=.05)
            ok &= aligned[:-1]&aligned[1:]
            if ok.sum()>4:
                rows.append(dict(flight=f,encoder_turns_per_hall=np.median(delta[ok]),hall_intervals=int(ok.sum()),configured_ratio=ratio))
        pd.DataFrame(rows).to_csv(OUT/f"hall_crosscheck_{split}.csv",index=False)
if __name__=="__main__":main()
