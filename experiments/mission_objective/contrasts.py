"""All requested comparisons on shared flight, seed, horizon and checkpoint support."""
import pandas as pd
from compare import RESULTS,ALLMETRICS,MAIN,BASE


def main():
    data=pd.read_csv(RESULTS/'per_flight.csv.gz')
    terms=[]
    for m in MAIN:
        terms.extend([((m,'L0','S0',3200),(m,l,'S0',3200)) for l in ('L1','L2')])
        terms.extend([((m,'L0','S0',1600),(m,'L0',s,3200)) for s in ('S0','S1','S2')])
        terms.append(((m,'L2','S0',3200),(m,'L2','S2',3200)))
    for m in BASE:
        terms.append(((m,'L0','S0',3200),(m,'L2','S0',3200)))
        terms.append(((m,'L2','S0',3200),(m,'L2','S2',3200)))
    for m in MAIN+BASE: terms.append(((m,'L0','S0',3200),(m,'L2','S2',3200)))
    for m in MAIN+('GRU','TCN','Transformer'):
        terms.append(((m,'L2','S2',3200),('Transformerphase','L2','S2',3200)))
    for m in ('GRU','TCN','Transformer'):
        for l,s in [('L0','S0'),('L2','S2')]:
            terms.append(((m,l,s,3200),(m+'phase',l,s,3200)))
    terms.append((('AngTanh','L2','S2',3200),('AngTanh','L2event','S2',3200)))
    terms.append((('AngTanh','L2event','S2',3200),('Transformerphase','L2','S2',3200)))
    for m in MAIN:
        terms.append(((m,'L2','S0',3200),('Transformerphase','L2','S0',3200)))
    terms.append((('AngTanh','L2event','S2',3200),('Transformerphase','L2','S0',3200)))
    data=data.set_index(['model','loss','schedule','step']).sort_index()
    rows=[]
    for a,b in dict.fromkeys(terms):
        def scores(key):return data.loc[key].set_index(['seed','flight','horizon'])[ALLMETRICS].sort_index()
        x,y=scores(a),scores(b)
        assert x.index.equals(y.index) and len(x)==48
        rows.append((y-x).assign(reference='_'.join(map(str,a)),candidate='_'.join(map(str,b))).reset_index())
    pd.concat(rows,ignore_index=True).to_csv(RESULTS/'contrasts.csv',index=False)


if __name__=='__main__': main()
