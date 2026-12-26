"""Independent CPU checks for the two mixed input routes and lead interpolation."""
from design import *


def check(m,f,c):
    i = m.positions(f,'train',m.keys(f,'train'))[:8]
    y,u,p = m.y[i],m.u[i],m.phase[i]
    rr,hr,rh,hh = [features('J',y,u,p,c,'cpu',dh,ch)
                   for dh,ch in [(False,False),(True,False),(False,True),(True,True)]]
    for a,b,w in [(hr,hh,rr),(rh,rr,hh)]:
        assert torch.equal(a[1][:,:,:3],b[1][:,:,:3])
        assert torch.equal(a[1][:,:,3:],w[1][:,:,3:])
        assert torch.equal(a[2],w[2])
    assert not torch.equal(rr[2],hh[2])
    assert torch.equal(hh[1][:,26:,:3],hh[1][:,26:27,:3].expand(-1,50,-1))
    assert not torch.equal(hh[1][:,26,3:5],hh[1][:,27,3:5])
    assert torch.equal(rr[2][:,:,:16],features('BRL',y,u,p,c)[2])
    assert torch.equal(rr[2][:,:,16:],features('BRH',y,u,p,c)[2])
    static = features('J-static',y,u,p,c)[2]
    assert torch.equal(static[:,0:1].expand_as(static),static)
    for z in (static,rr[2],hh[2]):
        amp = z[:,:,16:].reshape(len(i),50,2,2,8).norm(dim=3)
        if z is static:
            ref = amp
        torch.testing.assert_close(amp,ref)
    for y2,p2 in [(np.roll(y,1,1),p),(y,np.roll(p,1,1))]:
        assert not torch.allclose(features('J',y2,u,p2,c)[2],rr[2])
    y2 = y.copy()
    y2[:,25] += 100
    assert torch.equal(features('J',y2,u,p,c)[2],rr[2])
    net = model('Add',17)
    v = np.arange(10)**2
    np.testing.assert_allclose(net.interp.numpy()@v,np.interp(np.arange(50),np.linspace(0,49,10),v))
    print('mixed, static, offset and interpolation OK',f)


if __name__=='__main__':
    m = t.Mission()
    lock = json.loads((D/'lock.json').read_text())
    for f in range(3):
        check(m,f,lock[str(f)])
