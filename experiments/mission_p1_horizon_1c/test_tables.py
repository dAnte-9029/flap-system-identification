"""Independent checks from published daily values, including paired changes."""
from common import pd,np,here,cfg,score

primary=pd.read_csv(here/'primary.csv')
assert len(primary)==6
for case in 'ABC':
    frames=[pd.read_csv(here/f'{case}_{kind}.csv.gz',dtype={'period':str})
            for kind in ['bands','steps']]
    z=pd.concat(frames).set_index(['method','axis','item','period'])
    days=z.columns[-12:]
    daily=z[days].sort_index()
    def eq(a,b):
        np.testing.assert_allclose(a,b,rtol=0,atol=2e-9)
    z=z.sort_index()
    eq(daily.mean(axis=1),z['mean'])
    for c,op in [('min11',np.min),('max11',np.max)]:
        eq(op((daily.values.sum(1,keepdims=True)-daily.values)/11,axis=1),z[c])
    for i,dates in enumerate([[6,14,18,25],[11,15,23,27],[12,17,24,29]]):
        eq(daily[[f'2026-09-{d:02}' for d in dates]].mean(1),z[f'f{i}'])
    def band(p):
        return daily.xs(p,level='period').sort_index()
    eq(band('end'),band('1000'))
    eq(band('far'),sum(band(str(k)) for k in range(520,1001,20))/25)
    for a,b in score.changes:
        left,right=score.parts[a],score.parts[b]
        eq(band(left+'-'+right),band(left)-band(right))
    def item(x):
        return daily.xs(x,level='item').sort_index()
    if case=='A':
        eq(item('GH'),item('BRL')-item('BLHR'))
        eq(item('GL'),item('BRH')-item('BLHR'))
    if case=='B':
        for bits in ['00','01','10','11']:
            eq(item('VH'+bits),item('BL'+bits)-item('BLH'+bits))
        eq(item('VHI'),item('VH11-10')-item('VH01-00'))
        for a in ['p','q']:
            for arm in ['BL','BLH','VH']:
                eq(daily.loc[('ref',a,arm+'11')].sort_index(),
                   daily.loc[('fixed',a,arm+'00')].sort_index())
    if case=='C':
        for side in ['own','other']:
            eq(item('joint'),item('empty-'+side)+item(side+'-full'))
print('published pairs, folds, omissions, period differences and identities passed')
