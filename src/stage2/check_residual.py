"""Synthetic CPU/CUDA checks for residual heads and diagnostics."""
import argparse
import torch
from torch import nn
from . import model_spatial as m, model_hrnet as h
from .objectives import make_head, objective


class Stub(nn.Module):
    def __init__(self, *args):
        super().__init__()
        self.conv = nn.Conv2d(3, 270, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--cuda', action='store_true')
    args = parser.parse_args()
    m.HRNetBackbone = h.HRNetBackbone = Stub
    for device in (['cpu', 'cuda'] if args.cuda else ['cpu']):
        for loss in ('ce', 'mse', 'coral'):
            torch.manual_seed(42)
            baseline = h.HRNetClassifier(pretrained=False)
            baseline.classifier = make_head(loss, 270)
            baseline.to(device)
            x = torch.randn(4, 3, 8, 8, device=device)
            mask = torch.ones(4, 1, 8, 8, device=device)
            mask[0, :, :4, :4] = 0
            mask[1] = 0
            y = torch.tensor([0, 1, 3, 4], device=device)
            reference = baseline(x, mask).detach()
            for kind in ('linear', 'mlp', 'trig', 'vqc'):
                torch.manual_seed(42)
                model = m.SpatialHRNetClassifier('residual_'+kind, loss, pretrained=False).to(device)
                torch.testing.assert_close(model(x, mask), reference, atol=1e-6, rtol=1e-5)
                model.collect_diagnostics = True
                optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
                for step in range(2):
                    optimizer.zero_grad(set_to_none=True)
                    model.diagnostics.clear()
                    with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device=='cuda'):
                        out = model(x, mask)
                        value = objective(out, y, loss, torch.ones(5, device=device))
                    value.backward()
                    assert torch.isfinite(out).all()
                    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
                    assert all(torch.isfinite(v) for v in model.diagnostics.values())
                    if step == 0:
                        assert model.diagnostics['regional_score_rms'] == 0
                    if kind != 'linear':
                        assert model.diagnostics['prob_mass_error_max'] < 2e-6
                        if step == 1:
                            assert model.projection.weight.grad.abs().max() > 0
                            assert any(p.grad.abs().max() > 0 for p in model.regional_transform.parameters())
                    optimizer.step()
                print(device, 'residual_'+kind, loss, 'OK')
    print('All residual checks passed')


if __name__ == '__main__':
    main()
