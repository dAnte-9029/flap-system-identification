"""Reference-minus-candidate paired changes at flight, date, and seed levels."""
import numpy as np
import pandas as pd
from analyze_v21 import OUT,V20
from stats_v21 import definitions

def main():
    parts=[pd.read_parquet(p) for p in sorted((OUT/'scores').glob('*.parquet'))]
    df=pd.concat(parts,ignore_index=True)
    cols=['v_frame_x','v_frame_y','q','speed','rate','position']
    bands=['20-100','120-200','220-500','520-1000','all','200','500','1000']
    rec=[]
    for split,g in df[df.band.isin(bands)].groupby('split'):
        arms={arm:b.set_index(['band','date','flight','seed'])[cols].sort_index() for arm,b in g.groupby('arm')}
        for (sp,label),terms in definitions().items():
            if sp!=split: continue
            delta=sum(w*arms[a] for a,w in terms.items())
            assert np.isfinite(delta).all().all()
            rec.append(delta.assign(split=split,contrast=label).reset_index())
    out=pd.concat(rec,ignore_index=True)
    out.to_parquet(OUT/'tables/paired_flight_seed.parquet',index=False)
    out.groupby(['split','contrast','band','date','seed'])[cols].mean().to_csv(OUT/'tables/paired_date_seed.csv.gz')
    out.groupby(['split','contrast','band','date','flight'])[cols].mean().to_csv(OUT/'tables/paired_flight.csv.gz')
if __name__=='__main__': main()
