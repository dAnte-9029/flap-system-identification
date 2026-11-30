"""Resolve the second raw archive by pre-existing identity metadata only."""
from catalog import ROOT,RESULT,Path,pd

def main():
    prior=ROOT/'docs/analysis/results/september_data_sufficiency_v1/inventory.csv'
    a=pd.read_csv(prior,usecols=['relative_path','sha256'])
    paths={str(p.relative_to('/home/zn/数据')) for p in Path('/home/zn/数据').rglob('*.ulg') if not p.name.startswith('._')}
    assert paths==set(a.relative_path)
    source=pd.read_csv(RESULT/'inventory.csv')
    metadata=source[source.identity.notna() & source.status.ne('filesystem_metadata')].copy()
    metadata['priority']=metadata.status.map({'alias':1}).fillna(0)
    target=metadata.sort_values('priority').drop_duplicates('identity').set_index('identity')
    out=a.join(target[['log','date','status','historical','protected']],on='sha256',validate='many_to_one')
    assert out.log.notna().all()
    out.to_csv(RESULT/'alternate_paths.csv',index=False)

if __name__=='__main__':main()
