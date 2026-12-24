"""Reusable prefix test. Adapter returns a flat mapping of numeric arrays."""
from interface import Mission, local, np, step, harmonics


def suffix(adapter, y, u, ph, clock):
    # Poison measurements and perturb commands independently, including thrust.
    yp, pp = y.copy(), ph.copy()
    yp[:,26:] = np.nan
    pp[:,26:] = np.nan
    for held in (False,True):
        for k in range(50):
            cut = 27 if held else 27+k
            up = u.copy()
            up[:,cut:] += np.array([3.,-7.,11.])
            a = adapter(y,u,ph,clock,k,held)
            for b in (adapter(y,up,ph,clock,k,held),adapter(yp,u,pp,clock,k,held)):
                assert a.keys() == b.keys()
                for n in a:
                    assert np.isfinite(a[n]).all()
                    np.testing.assert_array_equal(a[n],b[n],err_msg=f"{n} {k} {held}")


def wrong(*args):
    y,u,p,c,k,held = args
    return dict(step(*args), leak=u[:,min(27+k,75)])


if __name__ == "__main__":
    m = Mission()
    ts = m.ts
    with np.load(local["b"]/"history.npz") as z:
        np.testing.assert_allclose(m.coef[ts],z["coef"],atol=1e-12,rtol=0)
    theta = np.load(local["c"]/"fits/theta.npy")
    for f in range(3):
        train, test = m.keys(f,"train"), m.keys(f)
        assert not len(train.intersection(test))
        try:
            m.positions(f,"train",test[:1])
        except ValueError:
            pass
        else:
            raise AssertionError("cross-fold leak")
        i = m.positions(f,"eval",test[:3])
        args = (np.pad(m.y[i],((0,0),(0,50),(0,0)),constant_values=3),
                m.u[i],np.pad(m.phase[i],((0,0),(0,50),(0,0)),constant_values=7),
                m.clocks[f])
        suffix(step,*args)
        try:
            suffix(wrong,*args)
        except AssertionError as e:
            assert "leak 0 False" in str(e)
        else:
            raise AssertionError("missed negative control")
        j = m.rows.fold.values[ts] == f
        coef = m.coef[ts][j,2:]
        for k,x in enumerate(m.inputs(f,"eval",test)):
            t = theta[j,k]
            np.testing.assert_allclose(x["theta"],t,atol=1e-12,rtol=0)
            c,s = harmonics(t).reshape(len(t),2,2).transpose(2,0,1)
            z = (coef[:,::2]+1j*coef[:,1::2])*(c-1j*s)[:,:,None]
            np.testing.assert_allclose(x["H"][:,::2]+1j*x["H"][:,1::2],z,atol=1e-12,rtol=0)
        print(f,len(train),len(m.keys(f,"eval","dense")),len(test))
    print("cond cycles Hz",*[np.percentile(a,[0,50,100]) for a in
                             (m.cond,m.cycles,m.phase[:,:,1])])

    from interface import table, pd
    from score import score, periods
    for r in table("harmonic_history_v21","folds.csv").dropna(subset=["fold"]).itertuples():
        f = int(r.fold)
        assert r.fit_n == len(m.keys(f,"train"))
        assert r.eval_n == len(m.keys(f,"eval","dense"))
        assert r.held_dates.split() == sorted(m.rows.date[m.rows.fold==f].unique())
        for field in ("p","gain","bias","delay"):
            np.testing.assert_allclose(getattr(r,field),m.clocks[f][field],rtol=1e-14)
    # Exercise keyed scores out of order with known error, unequal flights/windows.
    keys = m.keys(0)[::-1]
    rows = m.rows.iloc[m.positions(0,"eval",keys)]
    a = np.arange(len(keys)) % 11
    err = a[:,None,None] + np.arange(50)[None,:,None]
    v = score(m,0,keys,m.labels(keys)+err)
    ref = pd.Series((a+37.)**2,index=rows.index).groupby(
        [rows.date,rows.flight]).mean().groupby(level=0).mean()
    np.testing.assert_allclose(v[:,periods.index("mean2"),6],2*ref)
    np.testing.assert_allclose(v[:,periods.index("centered"),7],3*np.var(np.arange(25)))
    for x in m.inputs(0,"train",m.keys(0,"train")[:2],held=True):
        np.testing.assert_array_equal(x["ref"][:,26:],np.broadcast_to(
            x["ref"][:,26:27],x["ref"][:,26:].shape))
    print("split, clock and keyed scoring checks passed")
    from interface import direct_tokens
    for held in (True,False):
        pack = direct_tokens(m.inputs(2,"eval",test[:3],held))
        for k,x in enumerate(m.inputs(2,"eval",test[:3],held)):
            np.testing.assert_array_equal(pack["command"][:,k],x["ref"][:,-1])
            for n in ("theta","delta","cs","hz","lead","H"):
                np.testing.assert_array_equal(pack[n][:,k],x[n])
    print("direct and transition inputs match")
