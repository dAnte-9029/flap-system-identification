"""Independent donor arithmetic, chronological trace audit and event reconstruction."""
import json
from collections import Counter, defaultdict
import numpy as np
from e43_run import LOCAL, OUT, DAYS, SPEC, MAIN, T, frozen, execute, winner, EPS
from e43_score import reference

checks = Counter()
errors = defaultdict(float)


def close(key,x,y):
    diff = float(np.max(np.abs(np.asarray(x)-np.asarray(y))))
    assert diff <= EPS, (key,diff)
    errors[key] = max(errors[key],diff)


def options(l):
    q,r = 1+l//6%2,5+l%6
    return [(k,s) for k in range(r+q+1,15-q) for s in (1,-1) if 5<=r+s<=10]


BANK = []
for l in range(36):
    candidates = [i for i,line in enumerate(SPEC) if line[0]==l and MAIN[i]]
    assert [tuple(SPEC[i,4:6]) for i in candidates]==options(l)
    BANK.append(candidates)
assert sum(map(len,BANK))==210


def edge_tests():
    # q=1 r=6. All candidate paths score equally at target 5.
    n = np.zeros((15,2))
    c = np.zeros((252,15,2))
    c[:,13:,0] = 5
    n[12,0] = c[:,12,0] = 5
    donors = np.zeros((1,15,2)),np.ones(1)
    for feedback in (False,True):
        def test(l,t,read):
            return execute(l,t,n,c,donors,read,feedback)
        assert test(11,5,lambda j: 1/0)[0]==-1
        seen = []
        def observe(j):
            seen.append(j)
            return np.array([0.,11. if j==6 else 0.])
        u,tr,_ = test(1,5,observe)
        assert seen==list(range(6,12)) and tr[1]==-1 and (tr[2:]==u).all()
        assert tuple(SPEC[u,4:6])==(13,1)
        assert test(1,50,observe)[0]==-1
        n[12,0] = c[:,12,0] = 0
        assert test(1,5,observe)[0]==-1
        n[12,0] = c[:,12,0] = 5
    ids = np.array(BANK[1])
    assert winner(ids,np.full(len(ids),EPS))==-1
    assert winner(ids,np.linspace(.1,.1-EPS/2,len(ids)))==ids[-2]


def audit_choice(l,t,n,c,donors,path,feedback,action,trace,values,full):
    ids = BANK[l]
    taken = -1
    for k in range(7,14):
        proposal = trace[k-7]
        row = values[k-7]
        available = [i for i in ids if SPEC[i,4]>=k]
        if taken>=0 or not any(SPEC[i,4]==k for i in available):
            assert proposal==-2 and np.isnan(row).all()
            continue
        prefix = path[:k-1].copy()
        if abs(prefix[-1,1])>10:
            assert proposal==-1 and np.isnan(row).all()
            checks["band_wait"]+=1
            continue
        v = row[:len(available)]
        assert np.isfinite(v).all() and np.isnan(row[len(v):]).all()
        if full:
            # Re-anchor each donor's whole B forecast, then add N action contrasts.
            e,p = donors
            forecast = e+n
            if feedback:
                forecast += (prefix[-1]-forecast[:,k-2])[:,None,:]
            def hit(x):
                return np.max(np.abs(x-[t,0])/[2,10],axis=(1,2))<=1
            tail = forecast[:,-3:]
            baseline = hit(tail)
            expected = []
            for i in available:
                s = SPEC[i,4]
                gate = True if s==k else abs(forecast[:,s-2,1])<=10
                change = c[i,-3:]-n[-3:]
                success = hit(tail+change)
                net = np.where(gate,np.where(success,1,0)-baseline,0)
                expected.append(sum(float(w)*int(z) for w,z in zip(p,net)))
                checks["donor_terms"]+=len(p)
            close("V",v,expected)
            v = expected
            checks["independent_decisions"]+=1
        choices = [i for i,z in zip(available,v) if z>1e-9 and max(v)-z<=1e-9]
        best = max(choices,key=lambda i:tuple(SPEC[i,4:6]),default=-1)
        assert proposal==best
        if best>=0 and SPEC[best,4]==k:
            taken = best
        checks["open_decisions"]+=1
    assert action==taken
    if full:
        # Run the real executor again with only a copied prefix. Perturb L's angles.
        last = SPEC[taken,4] if taken>=0 else max((SPEC[i,4] for i in ids),default=1)
        visible = path[:last-1].copy()
        if not feedback:
            visible[:,0] += 123
            visible[:,1] = np.where(abs(visible[:,1])<=10,-10,11)
        u,tr,vs = execute(l,t,n,c,donors,lambda j:visible[:j+1].copy()[-1].copy(),feedback)
        assert u==action and np.array_equal(tr,trace) and np.array_equal(vs,values,equal_nan=True)
        checks["truncated_runs"]+=1


def reconstruct(b,old,new,actions):
    paths = np.concatenate((old,new))
    ok = (abs(paths[:,None,:,0]-T[:,None])<=2)&(abs(paths[:,None,:,1])<=10)
    windows = np.lib.stride_tricks.sliding_window_view(ok[:,:,3:],3,axis=2).all(-1)
    w,y = windows.any(2),windows[:,:,-1]
    records = defaultdict(list)
    for j,l in enumerate(b):
        B = bool(y[l,j])
        O0 = any(y[6*(l//6):6*(l//6)+6,j])
        times = {SPEC[i,4] for i in BANK[l] if y[36+i,j] and abs(old[l,SPEC[i,4]-2,1])<=10}
        opportunity = bool(times) and not B
        result = dict(B_S=B,B_W=w[l,j],O0=O0,OB=B or opportunity,R_B=opportunity,
                      R_old=opportunity and O0,R_new=opportunity and not O0)
        for p,u in zip(("L_","F_"),actions[:,j]):
            idx = l if u<0 else 36+u
            hit = bool(y[idx,j])
            assert not hit or result["OB"]
            loss = B and not hit
            gain = hit and not B
            miss = opportunity and not hit
            reason = None
            if miss:
                if u<0:
                    reason = "never"
                elif max(times)<SPEC[u,4]:
                    reason = "missed"
                elif SPEC[u,4] in times:
                    reason = "direction"
                else:
                    reason = "early"
            for key in ("never","missed","direction","early"):
                result[p+key] = key==reason
            result.update({p+"S":hit,p+"W":w[idx,j],p+"trigger":u>=0,p+"M":miss,
                           p+"C_old":gain and O0,p+"C_new":gain and not O0,p+"L_loss":loss,
                           p+"G":int(hit and O0)-int(B)})
            assert int(opportunity)==int(hit)-int(B)+int(miss)+int(loss)
        result["H"] = result["F_G"]-result["L_G"]
        for key,value in result.items():
            records[key].append(int(value))
    for p in "BLF":
        bits = records[p+"_W"]
        records[p+"_J"] = [bits[j]&bits[j^1] for j in range(42)]
    return records


def events():
    totals = defaultdict(Counter)
    seen = set()
    for i,d,b,n,new,donors,old,offset in frozen():
        lock = dict(np.load(LOCAL/f"lock{i}.npz"))
        saved = dict(np.load(LOCAL/f"score{i}.npz"))
        assert np.array_equal(lock["b"],b)
        for u in np.flatnonzero(MAIN):
            l,_,_,_,k,_,_ = SPEC[u]
            close("prefix",new[:,u,:k],old[:,l,:k])
        for a,m in enumerate([1,2,3,1,2,3,0]):
            stream = ["offset","raw","N"][a//3]
            shift = offset[m] if a<3 or a==6 else np.zeros_like(offset[m])
            base,corr = old[m]+shift,new[m]+shift
            actions = lock["action"][a]
            for f,j in np.ndindex(2,42):
                l = b[j]
                audit_choice(l,T[j],n[l],new[0],donors,base[l],f,actions[f,j],
                             lock["trace"][a,f,j],lock["v"][a,f,j],d not in seen)
            rebuilt = reconstruct(b,base,corr,actions)
            assert saved.keys()==rebuilt.keys()
            total = totals[stream,d]
            for key,bits in rebuilt.items():
                assert np.array_equal(bits,saved[key][a]),(i,a,key)
                total[key]+=sum(bits)
            total["count"]+=42
            checks[stream]+=42
        seen.add(d)
    assert seen==set(DAYS)
    assert [checks[k] for k in ("offset","raw","N")]==[18018,18018,6006]
    return totals


def aggregate(totals):
    daily = {}
    e41 = reference(41,"daily").set_index(["stream","day"])
    e42 = reference(42,"daily").set_index(["stream","day"])
    for idx,c in totals.items():
        count = c.pop("count")
        row = {k:v/count for k,v in c.items()}
        for k in ("B_S","B_J"):
            close("E41",row[k],e41.loc[idx,k])
        for k in ("Z_S","Z_J"):
            row[k] = e41.loc[idx,k]
        for k in ("B","O0","OB","R_old","R_new","R_B"):
            close("E42",row["B_S" if k=="B" else k],e42.loc[idx,k])
        daily[idx] = row
    summary = reference(41,"summary").set_index("stream")
    for table,size in (("summary",3),("daily",21),("deletions",21)):
        df = reference(43,table)
        assert len(df)==size and not df.duplicated(list(df.columns[:1+(size==21)])).any()
        for actual in df.to_dict("records"):
            mode = actual.pop("stream")
            days = [d for d in DAYS if d==actual.get("day",d) and d!=actual.get("removed")]
            assert len(days)=={"summary":7,"daily":1,"deletions":6}[table]
            actual.pop("day",None)
            actual.pop("removed",None)
            r = {k:sum(daily[mode,d][k] for d in days)/len(days) for k in next(iter(daily.values()))}
            if table=="summary":
                for k in ("B_S","B_J","Z_S","Z_J"):
                    close("E41",r[k],summary.loc[mode,k])
            for p in ("L_","F_"):
                r[p+"minus_B_J"] = r[p+"J"]-r["B_J"]
                r[p+"minus_Z_S"] = r[p+"S"]-r["Z_S"]
                r[p+"minus_B_S"] = r[p+"S"]-r["B_S"]
                if r["R_old"]:
                    r[p+"ratio"] = r[p+"G"]/r["R_old"]
                else:
                    assert np.isnan(actual.pop(p+"ratio"))
                close("identities",r["R_B"],r[p+"minus_B_S"]+r[p+"M"]+r[p+"L_loss"])
                close("identities",r[p+"minus_B_S"],r[p+"G"]+r[p+"C_new"])
                close("identities",r[p+"M"],sum(r[p+k] for k in ("never","missed","direction","early")))
            r["strong_gap"] = min(r["F_minus_B_S"],r["F_minus_Z_S"])
            assert actual.keys()==r.keys()
            close(table,list(actual.values()),[r[key] for key in actual])


def decision():
    s = reference(43,"summary").set_index("stream")
    main,raw = s.loc["offset"],s.loc["raw"]
    daily,deleted = [reference(43,k).query("stream=='offset'") for k in ("daily","deletions")]
    def stable(key):
        return (daily[key]>EPS).sum()>=5 and deleted[key].min()>EPS
    rescue = main.F_G>=.01 and stable("F_G")
    info = main.H>EPS and stable("H")
    cross = raw.F_G>EPS and raw.H>EPS
    joint = main.F_minus_B_J>=-EPS
    upgrade = (main.strong_gap>=.01 and stable("strong_gap") and
               raw.strong_gap>EPS and main.F_minus_B_J>=0)
    route = (2 if cross and joint else 3) if rescue and info else 4
    return dict(net=bool(rescue),increment=bool(info),raw_positive=bool(cross),
                joint=bool(joint),upgrade=bool(upgrade),route=route)


if __name__=="__main__":
    edge_tests()
    aggregate(events())
    report = dict(counts=checks,max_abs=errors,discrete_mismatches=0,
                  edge_tests="passed",support_pairs=36036,donor_audit_starts=7,
                  decisions=decision())
    print(report)
    (OUT/"verification.json").write_text(json.dumps(report,indent=2)+"\n")
