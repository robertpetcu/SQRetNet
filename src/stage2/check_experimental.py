"""Synthetic forward/backward and legacy compatibility checks."""
import argparse
import torch
from torch import nn
from . import model_hrnet as h, model_spatial as m
from .model_experimental import ExperimentalHRNet, Spec
from .objectives import make_head, objective

class Stub(nn.Module):
    def __init__(self, *args):
        super().__init__()
        self.conv = nn.Conv2d(3,270,1)
    def forward(self,x): return self.conv(x)


def main():
    p=argparse.ArgumentParser(); p.add_argument('--cuda',action='store_true'); a=p.parse_args()
    m.HRNetBackbone=h.HRNetBackbone=Stub
    torch.set_num_threads(1)
    names=[f'{method}_{kind}' for method in ('residual','spatial','optim','drop10','drop25','drop50','aux10','aux25','aux50','aux100','drop02aux25','drop05aux25','drop10aux25','drop02aux50','drop05aux50','drop10aux50','d05a25_linearangle','d05a25_softsign','d05a25_tempered','d05a25_multi2','d05a25_multi4','d05a25_multi8','d05a25_reupload','norm','linearangle','softsign','tempered','attention','boost','multi','reupload') for kind in ('vqc','trig')]+['attention_linear','attention_mlp','noent_vqc','fixed_vqc']
    for device in (['cpu','cuda'] if a.cuda else ['cpu']):
        x=torch.randn(4,3,8,8,device=device); mask=torch.ones(4,1,8,8,device=device); mask[0,:,:4,:4]=0; mask[1]=0
        y=torch.tensor([0,1,3,4],device=device)
        torch.manual_seed(42); base=h.HRNetClassifier(False); base.classifier=make_head('coral',270); base.to(device).eval()
        for name in names:
            torch.manual_seed(42); model=ExperimentalHRNet(name,False).to(device)
            if name.startswith('d05a25_'):
                assert model.spec.dropout == .05 and model.spec.auxiliary == .25
                assert model.regional_dim == 32 * model.spec.circuits
                assert model.projection.out_features == model.angle_dim
                assert model.aux_classifier.score.in_features == model.regional_dim
                assert model.classifier.score.regional_readout.in_features == model.regional_dim
                assert torch.count_nonzero(model.classifier.score.regional_readout.weight) == 0
                other = ExperimentalHRNet(name.rsplit('_', 1)[0] + ('_trig' if name.endswith('_vqc') else '_vqc'), False)
                assert sum(p.numel() for p in model.parameters()) == sum(p.numel() for p in other.parameters())
                del other
            if name.startswith('boost_'):
                model.load_global(base.state_dict()); model.eval()
                torch.testing.assert_close(model(x,mask),base(x,mask),atol=2e-6,rtol=1e-5)
            if name.startswith('residual_'):
                torch.manual_seed(42); legacy=m.SpatialHRNetClassifier(name,'coral',False).to(device)
                torch.testing.assert_close(model(x,mask),legacy(x,mask),atol=2e-6,rtol=1e-5)
            model.train(); opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=1e-3)
            for i in range(3):
                opt.zero_grad(set_to_none=True); model.collect_diagnostics=True; model.diagnostics.clear()
                with torch.autocast(device_type=device,dtype=torch.bfloat16,enabled=device=='cuda'):
                    out=model(x,mask); loss=objective(out,y,'coral',torch.ones(5,device=device))
                    if model.aux_output is not None:
                        loss=loss+model.spec.auxiliary*objective(model.aux_output,y,'coral',torch.ones(5,device=device)); model.aux_output=None
                loss.backward()
                assert torch.isfinite(out).all() and all(torch.isfinite(v) for v in model.diagnostics.values())
                assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad),name
                assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
                if 'prob_mass_error_max' in model.diagnostics: assert model.diagnostics['prob_mass_error_max'] < 3e-6
                if i==2 and name.endswith('_vqc') and name!='fixed_vqc':
                    assert any(p.grad.abs().max()>0 for p in model.regional_transform.parameters()),name
                opt.step()
            if model.frozen_global: assert not model.backbone.training
            print(device,name,'OK',flush=True)
    print('All experimental checks passed')

if __name__=='__main__': main()
