import numpy as np
import pandas as pd
import pytest
from core import aligned, nodes, modify, interpolate, feedback, node_terms, intervals


def test_missing_duplicate():
    for keys in [['a'],['a','a'],['b','c']]:
        with pytest.raises(AssertionError):
            aligned(pd.DataFrame({'x':keys}), ['x'], [('a',),('b',)])


def test_native_edges():
    t = np.array([0., .02, .021, 2., 2.001])
    sl, ix, a = nodes(t, 0.)
    np.testing.assert_array_equal(t[sl], t[1:4])
    np.testing.assert_array_equal(ix, [0,1,99])
    x = np.arange(101.)[:,None]
    y = interpolate(x*2,ix,a,x)
    np.testing.assert_allclose(y[:,0], [2,1.15,200])
    np.testing.assert_allclose(interpolate(x*2,ix,a)[:,0], [2,2.1,200])
    with pytest.raises(AssertionError):
        nodes(t[:-2],0.)


@pytest.mark.parametrize('axis',[0,1,2,4])
def test_history(axis):
    raw,avg = np.random.default_rng(8).normal(size=(2,4,21,16)).astype('f')
    init = raw[:,-1,:6].copy()
    assert np.array_equal(modify(raw,avg,axis,0,0)[0],raw)
    changed,info = modify(raw,avg,axis,.25,0)
    for shift in [-7,-3,3,7]:
        alt,_ = modify(raw,avg,axis,.25,shift)
        np.testing.assert_array_equal(alt[:,-1,:6],init)
        np.testing.assert_array_equal(alt[:,:,np.arange(16)!=axis],raw[:,:,np.arange(16)!=axis])
        np.testing.assert_allclose(np.roll((raw-changed)[:,:20,axis],shift,1),
                                   (raw-alt)[:,:20,axis],atol=3e-7)
    assert np.array_equal(modify(raw,np.zeros_like(raw) if axis<2 else raw,axis,.25,3)[0],raw)


def test_paths():
    for seq, expected in [([1,1,1,1],12),([1,-1,1,-1],-4)]:
        d=np.array(seq,dtype=float)[None,:,None]
        x=np.zeros((1,5,1))
        s,terms,err=node_terms(d,x)
        assert terms['cross'][0,-1,0]==expected and err==0
        assert np.array_equal(s[:,1:],d.cumsum(1))
        f=feedback(d,d,d,d)
        assert np.array_equal(s,node_terms(d+f['current']+f['memory'],x)[0])
        assert not f['memory'].any()
    vals=feedback(d,2*d,3*d,5*d)
    np.testing.assert_array_equal(vals['memory']+vals['current'],4*d)
    np.testing.assert_array_equal(vals['interaction'],d)


def test_paired():
    x=np.arange(27.)[:,None]*np.ones((1,3))
    tab=intervals(np.stack([x,-x,x*0]),[True]*3)
    assert tab.lo[0]==-tab.hi[1] and tab.zero_sd[2]
    assert tab.sim_lo[0]==-tab.sim_hi[1] and tab.loo_min[0]==12.5


@pytest.mark.parametrize('model',['mlp','gru','lstm','tcn','transformer'])
def test_cross_memory(model):
    import torch
    from infer import dual, diag
    torch.manual_seed(17)
    net=diag.ExplicitPredictor(model,torch.zeros(16),torch.ones(16)).eval()
    h,u,x=[torch.randn(3,n,c) for n,c in [(21,16),(40,4),(41,6)]]
    with torch.inference_mode():
        ll,al,la,aa,auto=dual(net,h,u,x)
        torch.testing.assert_close(auto,diag.rollout(net,h,u,x[:,0]),rtol=0,atol=0)
        local=diag.rollout(net,h,u,x[:,0],x,1)
        torch.testing.assert_close(x[:,:-1]+ll,local[:,1:],rtol=0,atol=0)
        if model=='mlp':
            assert torch.equal(ll,la) and torch.equal(aa,al)
