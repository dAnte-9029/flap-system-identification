"""Resolve the V20 archive for every trained arm and every reused prediction."""
from evaluation import *
def main():
    rows=[]
    for arm in ('Base','A','C','AC','B','AB','BC','Full','mlp','dense','prop','wide','V2','TransformerD2','GRUcontext','Transformer','GRU','LSTM','MLP','M5','hold','linear'):
        for seed in SEEDS:
            fresh=arm in ('B','AB','BC','mlp','wide','GRUcontext','Transformer','GRU','LSTM','MLP','M5')
            result=OUT/'scores'/f'dev_{arm}.parquet'
            assert result.exists()
            rows.append(('dev',arm,seed,'','缺失，需要补训' if fresh else '已有结果，需重新评价','已完成',str(result.relative_to(OUT))))
    for arm in ('Full','P0','P2','V2','wide'):
        for seed in SEEDS:
            for fold in range(3):
                reused=seed==17 and arm in ('Full','P0','V2')
                result=OUT/'scores'/f'train_{arm}.parquet'
                assert result.exists()
                rows.append(('held_date',arm,seed,fold,'已有结果，需重新评价' if reused else '缺失，需要补训','已完成',str(result.relative_to(OUT))))
    for tag,file in [('E1','transition.csv'),('E5','contrasts.csv'),('E6','harmonics.csv'),('E7','closure_flights.csv'),('E8','benchmark.csv')]:
        rows.append((tag,'diagnostics','','','已有结果，需重新评价','已完成',file))
    rows.extend([('E4','TransformerD1','','','不符合当前合同，不纳入正式比较','D1 归一化',''),
        ('E4','M5/M6 original','','','不符合当前合同，不纳入正式比较','4800 步；M5 已匹配重训',''),
        ('E6','V11 phase interventions','','','已有结果，可复用','历史参考','../mission_phase_tcn/results/diagnostics_by_group.csv.gz')])
    pd.DataFrame(rows,columns='evaluation arm seed fold initial_status final_status evidence'.split()).to_csv(OUT/'experiment_manifest.csv',index=False)
if __name__=='__main__':main()
