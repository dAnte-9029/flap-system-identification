from base14 import *
paper=D/'paper'
d=pd.read_parquet(O/DEV/'effects.parquet')
def export(name,g):
    cols=['stage','effect','axis','model','mode','k','steps','start','end','value','lo','hi','sim_lo','sim_hi','seed17','seed29','seed43','n']
    g[cols].to_csv(paper/(name+'.csv'),index=False)
export('reset',d.query('stage=="E19" and axis in ["p","q"] and effect in ["B","D"] and end==100 and scope=="full"'))
export('history',d.query('stage=="E21" and effect=="H" and model in @nets and axis=="score" and (start>0 or end==10)'))
if 'selection' in d:
    export('tradeoff',d.query('axis in ["p","q","r"] and ((stage=="E20" and selection=="raw" and effect in ["U","R","fixed_cost","RAW_cost"]) or (stage=="E18" and effect=="B"))'))
