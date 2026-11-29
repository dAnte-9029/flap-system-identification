"""Summarize paired differences without counting overlapping windows as replicates."""
import pandas as pd
from common import AXES,OUT


def main():
    data=pd.read_csv(OUT/'supplement_per_flight.csv').query("horizon=='wave'")
    metrics=AXES+['v_vec','w_vec']
    seeds=data.groupby(['step','model','seed'])[metrics].mean().reset_index()
    seeds.groupby(['step','model'])[metrics].agg(['mean','min','max']).to_csv(OUT/'budget_ranges.csv')
    pairs=[]
    for step,d in data.groupby('step'):
        for base,other in [('koopman','nonlinear'),('no_hidden','koopman'),('no_consistency','koopman')]:
            def table(kind):
                return d[d.model==kind].set_index(['seed','flight'])[metrics].sort_index()
            dif=table(base)-table(other)
            mean=dif.groupby('seed').mean()
            for metric in metrics:
                pairs.append(dict(step=step,base=base,other=other,metric=metric,improved_seeds=int((mean[metric]>0).sum()),
                                  improved_seed_flights=int((dif[metric]>0).sum()),mean_reduction=mean[metric].mean(),
                                  worst_seed=mean[metric].min(),best_seed=mean[metric].max()))
    pd.DataFrame(pairs).to_csv(OUT/'paired_differences.csv',index=False)
    modes=pd.read_csv(OUT/'supplement_modes.csv')
    print('largest frequency across modes')
    print(modes.groupby(['step','seed']).hz.max().round(3))
    print('seed means and ranges')
    print(seeds.groupby(['step','model'])[['v_vec','w_vec','vD','q']].agg(['mean','min','max']).round(4))
    print('step results')
    print(pd.read_csv(OUT/'supplement_steps.csv').query("time==1").groupby(['model','step','channel','seed']).response.mean().unstack().round(5))


if __name__=='__main__':main()
