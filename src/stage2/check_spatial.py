"""CPU reference checks and optional GPU/AMP gradient checks (no data)."""
import argparse
import numpy as np
import torch
from torch import nn
from . import model_spatial as m


def reference(beta, theta):
    s = np.eye(16, dtype=np.complex128)[:, 0]
    def gate(a, axis, q):
        c, t = np.cos(a/2), np.sin(a/2)
        g = np.array([[c,-t],[t,c]]) if axis=='y' else np.array([[c,-1j*t],[-1j*t,c]])
        result = np.array([[1.]])
        for i in range(4):
            result = np.kron(result, g if i==q else np.eye(2))
        return result
    for q in range(4):
        s = gate(beta[q], 'y', q) @ s
    for layer in theta:
        for q in range(4):
            s = gate(layer[q,0], 'x', q) @ s
            s = gate(layer[q,1], 'y', q) @ s
        for q in range(4):
            p = np.zeros((16,16))
            for k in range(16):
                b = list(format(k,'04b'))
                if b[q]=='1':
                    target=(q+1)%4
                    b[target]=str(1-int(b[target]))
                p[int(''.join(b),2),k]=1
            s = p @ s
    return np.abs(s)**2


def main():
    p=argparse.ArgumentParser(); p.add_argument('--cuda', action='store_true'); a=p.parse_args()
    torch.manual_seed(42)
    q=m.VQC().double()
    x=torch.randn(2,4,dtype=torch.double,requires_grad=True)
    out=q(x)
    ref=np.stack([reference(b,q.theta.detach().numpy()) for b in x.detach().numpy()])
    np.testing.assert_allclose(out.detach().numpy(),ref,rtol=1e-10,atol=1e-10)
    assert torch.autograd.gradcheck(q,(x,),fast_mode=True)
    # Independently check parameter gradients against finite differences.
    coeff=torch.arange(16,dtype=torch.double)
    loss=(q(x)*coeff).sum(); grad=torch.autograd.grad(loss,q.theta)[0]
    idx=(0,0,0); eps=1e-6
    with torch.no_grad():
        q.theta[idx]+=eps; plus=(q(x)*coeff).sum().item()
        q.theta[idx]-=2*eps; minus=(q(x)*coeff).sum().item()
        q.theta[idx]+=eps
    np.testing.assert_allclose(grad[idx].item(),(plus-minus)/(2*eps),rtol=1e-5,atol=1e-6)
    f=torch.rand(2,3,8,8,requires_grad=True); mask=torch.ones(2,1,16,16); mask[0,:,:8,:8]=0; mask[1]=0
    z,v=m.masked_regional_pool(f,mask); assert z.shape==(2,16,3) and v.sum()==12
    assert torch.equal(z[~v],torch.zeros_like(z[~v]))
    r=m.aggregate_regions(z,v); assert torch.equal(r[1],torch.zeros_like(r[1]))
    r.sum().backward(); assert torch.isfinite(f.grad).all()
    # Exercise complete spatial heads with an HRNet-shaped synthetic backbone.
    class Stub(nn.Module):
        def __init__(self,*args): super().__init__(); self.conv=nn.Conv2d(3,270,1)
        def forward(self,x): return self.conv(x)
    m.HRNetBackbone=Stub
    for device in (['cpu','cuda'] if a.cuda else ['cpu']):
        for arch in ['spatial_linear','spatial_mlp','spatial_trig','spatial_vqc']:
            for loss in ['ce','mse','coral']:
                model=m.SpatialHRNetClassifier(arch,loss).to(device)
                x=torch.randn(2,3,8,8,device=device); mask=torch.ones(2,1,8,8,device=device)
                with torch.autocast(device_type=device,dtype=torch.bfloat16,enabled=device=='cuda'):
                    out=model(x,mask); objective=out.float().square().mean()
                objective.backward()
                assert torch.isfinite(out).all()
                assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
                if arch=='spatial_vqc': assert model.regional_transform.theta.grad.abs().max()>0
                if arch!='spatial_linear':
                    prob=model.regional_transform(torch.randn(2,16,4,device=device))
                    torch.testing.assert_close(prob.sum(-1),torch.ones(2,16,device=device),atol=2e-6,rtol=2e-6)
                print(device,arch,loss,'OK')
    print('All checks passed')

if __name__=='__main__': main()
