"""CPU stub and actual GPU smoke for the final models; no dataset or test access."""
import argparse
import torch
from torch import nn
from torch.nn import functional as F
from . import model_hrnet as hr, model_spatial as sp
from .model_experimental import ExperimentalHRNet, FINAL_OPTIONS
from .objectives import objective, probabilities


class StubBackbone(nn.Module):
    def __init__(self, pretrained=False):
        super().__init__()
        self.proj = nn.Conv2d(3, 270, 1)

    def forward(self, x):
        return self.proj(F.adaptive_avg_pool2d(x, (8, 8)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--device', default='cuda')
    p.add_argument('--stub-backbone', action='store_true')
    p.add_argument('--dino', action='store_true')
    a = p.parse_args()
    if a.stub_backbone:
        hr.HRNetBackbone = sp.HRNetBackbone = StubBackbone
    device = torch.device(a.device)
    if device.type == 'cpu':
        torch.set_num_threads(2)
    for opt in (['dino'] if a.dino else [k for k,v in FINAL_OPTIONS.items() if v.get('backbone','hrnet') == 'hrnet']):
        for kind in ('vqc', 'trig'):
            torch.manual_seed(42)
            model = ExperimentalHRNet(f'final_{opt}_{kind}', pretrained=a.dino).to(device)
            if device.type == 'cuda':
                model.backbone.to(memory_format=torch.channels_last)
            size = 64 if a.stub_backbone and not a.dino else 448
            b = 4 if a.stub_backbone else 32
            if device.type == 'cuda': torch.cuda.reset_peak_memory_stats(device)
            x = torch.randn(b, 3, size, size, device=device).contiguous(memory_format=torch.channels_last)
            mask = torch.ones(b, 1, size, size, device=device)
            mask[0] = 0
            mask[1, :, :, :size//2] = 0
            y = torch.arange(b, device=device) % 5
            weights = torch.tensor([.7,.08,.15,.035,.035], device=device) if model.spec.loss == 'balanced' else torch.ones(5, device=device)
            model.collect_diagnostics = True
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type=='cuda'):
                out = model(x, mask)
                loss = objective(out, y, model.spec.loss, weights)
                aux = objective(model.aux_output, y, model.spec.loss, weights)
                loss = loss + .25*aux
                if model.spec.dual:
                    g = objective(model.global_aux_output, y, model.spec.loss, weights)
                    for v in (g, aux):
                        grad = torch.autograd.grad(v, model.gradient_probe, retain_graph=True)[0]
                        assert torch.isfinite(grad).all()
                    loss += .25*g
                    model.global_aux_output = model.gradient_probe = None
                model.aux_output = None
            loss.backward()
            assert torch.isfinite(out).all() and torch.isfinite(loss)
            assert all(torch.isfinite(v).all() for v in model.diagnostics.values())
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad), opt
            assert model.projection.weight.grad.abs().sum() > 0
            assert sum(p.grad.abs().sum().item() for p in model.regional_transform.parameters()) > 0
            if a.dino:
                assert model.backbone.adapter.weight.grad.abs().sum() > 0
                # Exercise full AdamW state and EMA memory before committing to the overnight run.
                from timm.utils import ModelEmaV3
                ema = ModelEmaV3(model, decay=.999)
                optim = torch.optim.AdamW(model.parameters(), lr=1e-5)
                optim.step(); ema.update(model)
                del ema, optim
            model.eval(); model.collect_diagnostics = False
            with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type=='cuda'):
                p = probabilities(model(x, mask), model.spec.loss)
                assert p.shape == (b,5) and torch.allclose(p.sum(-1), torch.ones(b, device=device), atol=1e-5)
            if opt == 'base':
                legacy = ExperimentalHRNet(f'n30_multiattreg05_{kind}', pretrained=False).to(device).eval()
                legacy.load_state_dict(model.state_dict(), strict=True)
                if device.type == "cuda": legacy.backbone.to(memory_format=torch.channels_last)
                with torch.no_grad():
                    assert torch.allclose(model(x, mask), legacy(x, mask), atol=1e-6, rtol=1e-5)
                del legacy
            print(f'PASS {opt}_{kind}, batch={b}, peak_gib={torch.cuda.max_memory_allocated(device)/2**30 if device.type=="cuda" else 0:.3f}', flush=True)
            del model, out, loss, aux, p
            if device.type == 'cuda': torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
