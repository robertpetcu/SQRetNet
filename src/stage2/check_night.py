"""Synthetic forward/backward, FOV masking, and legacy baseline equivalence checks."""
import argparse
import torch
from torch import nn
from torch.nn import functional as F
from . import model_hrnet as hr
from . import model_spatial as sp
from .model_experimental import ExperimentalHRNet, NIGHT_OPTIONS
from .objectives import objective


class StubBackbone(nn.Module):
    def __init__(self, pretrained=False):
        super().__init__()
        self.proj = nn.Conv2d(3, sum(hr.CHANNELS), 1)

    def forward(self, x):
        return self.proj(F.avg_pool2d(x, 4))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device', default='cuda')
    p.add_argument('--stub-backbone', action='store_true')
    p.add_argument('--options', nargs='+', choices=tuple(NIGHT_OPTIONS), default=None)
    a = p.parse_args()
    options = a.options or list(NIGHT_OPTIONS)
    if a.stub_backbone:
        hr.HRNetBackbone = StubBackbone
        sp.HRNetBackbone = StubBackbone
    device = torch.device(a.device)
    if device.type == 'cpu':
        torch.set_num_threads(2)
    torch.manual_seed(42)
    size = 64 if a.stub_backbone else 448
    for option in options:
        for kind in ('vqc', 'trig'):
            name = f'n30_{option}_{kind}'
            torch.manual_seed(42)
            model = ExperimentalHRNet(name, pretrained=False).to(device)
            if device.type == 'cuda':
                model.backbone.to(memory_format=torch.channels_last)
            # Include all-empty, partially masked and fully valid FOVs.
            b = 32 if device.type == 'cuda' and 8 in NIGHT_OPTIONS[option].get('grids', ()) else 4
            x = torch.randn(b, 3, size, size, device=device).contiguous(memory_format=torch.channels_last)
            mask = torch.ones(b, 1, size, size, device=device)
            mask[0] = 0
            mask[1, :, :, :size//2] = 0
            y = torch.arange(b, device=device) % 5
            model.collect_diagnostics = True
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type=='cuda'):
                out = model(x, mask)
                assert out.shape == (b, 4)
                assert model.aux_output.shape == (b, 4)
                loss = objective(out, y, 'coral', torch.ones(5, device=device))
                loss += .25 * objective(model.aux_output, y, 'coral', torch.ones(5, device=device))
            model.aux_output = None
            loss.backward()
            assert torch.isfinite(out).all() and torch.isfinite(loss)
            assert all(torch.isfinite(v).all() for v in model.diagnostics.values())
            assert all(p.grad is not None and torch.isfinite(p.grad).all()
                       for p in model.parameters() if p.requires_grad), name
            assert model.projection.weight.grad.abs().sum() > 0, name
            assert sum(p.grad.abs().sum().item() for p in model.regional_transform.parameters()) > 0, name
            # Initial main regional readout is zero; aux supervision must reach the aggregator.
            if model.spec.aggregation != 'meanmax':
                assert sum(p.grad.abs().sum().item() for p in model.attention_readout.parameters()) > 0, name
            model.eval()
            model.collect_diagnostics = False
            with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type=='cuda'):
                seen = []
                hook = model.classifier.register_forward_pre_hook(lambda _, args: seen.append(args[0]))
                pred = model(x, mask)
                hook.remove()
                assert torch.isfinite(pred).all() and seen[0].shape == (b, sum(hr.CHANNELS)+32)
                assert seen[0][0].abs().max() == 0
            # Existing 20/40-epoch code paths must agree with new 30-epoch baselines.
            if option in ('base', 'linear'):
                legacy = f'drop05aux25_{kind}' if option == 'base' else f'd05a25_linearangle_{kind}'
                old = ExperimentalHRNet(legacy, pretrained=False).to(device).eval()
                if device.type == 'cuda':
                    old.backbone.to(memory_format=torch.channels_last)
                with torch.no_grad():
                    # Test the regional path, not just the zero-initialized main readout.
                    model.classifier.score.regional_readout.weight.normal_(0, .1)
                old.load_state_dict(model.state_dict(), strict=True)
                with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type=='cuda'):
                    assert torch.allclose(model(x, mask), old(x, mask), atol=1e-6, rtol=1e-5), name
                del old
            print(f'PASS {name} params={sum(p.numel() for p in model.parameters())} batch={b}', flush=True)
            del model, out, loss, pred, seen
    print(f'All {2*len(options)} configurations passed.', flush=True)


if __name__ == '__main__':
    main()
