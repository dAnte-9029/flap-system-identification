from run import *
def propose(n,t,f):
    file=R/f'round{n}.json'
    assert not file.exists()
    out={}
    for m,prefix,items in [(T,'T',t),(F,'F',f)]:
        start=sum(a==m for a,v in pairs)
        assert len(items)%2==0
        for i,p in enumerate(items):
            v=f'{prefix}{start+i+1:02}'
            ref=f'{prefix}{start+(i^1)+1:02}'
            out[v]=[m,p,ref]
            d=info(m,p)
            print(v,d['span_ms'],d['first_two_ms'],d['count'])
    file.write_text(json.dumps(out,ensure_ascii=False,indent=1)+'\n')
