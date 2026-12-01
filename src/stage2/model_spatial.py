"""Regional HRNet heads: classical controls and a four-qubit statevector VQC.

Qubit 0 is the most significant computational-basis bit. The circuit is
shared over images and regions. All quantum operations use FP32/complex64
(or FP64/complex128 for numerical tests), independently of AMP.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from .model_hrnet import HRNetBackbone, HRNetClassifier, CHANNELS, masked_global_pool
from .objectives import CoralHead, make_head


def masked_regional_pool(fused: torch.Tensor, mask: torch.Tensor,
                         grid: int = 4) -> tuple[torch.Tensor, torch.Tensor]:
    if fused.ndim != 4 or mask.ndim != 4 or mask.shape[:2] != (fused.shape[0], 1):
        raise ValueError('Expected fused [B,C,H,W] and mask [B,1,H,W]')
    if any(s % grid for s in fused.shape[-2:]):
        raise ValueError('Feature dimensions must be divisible by grid')
    with torch.autocast(device_type=fused.device.type, enabled=False):
        w = F.interpolate(mask.float(), size=fused.shape[-2:], mode='area')
        mass = F.adaptive_avg_pool2d(w, (grid, grid))
        pooled = F.adaptive_avg_pool2d(fused.float() * w, (grid, grid)) / mass.clamp_min(1e-6)
        valid = mass.flatten(1) > 0
        return pooled.flatten(2).transpose(1, 2), valid


def aggregate_regions(z: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    v = valid.unsqueeze(-1)
    mean = z.masked_fill(~v, 0).sum(1) / v.sum(1).clamp_min(1)
    maximum = z.masked_fill(~v, -torch.inf).amax(1)
    maximum = torch.where(valid.any(1, keepdim=True), maximum, torch.zeros_like(maximum))
    return torch.cat((mean, maximum), dim=-1)


def rotate(state: torch.Tensor, angle: torch.Tensor, q: int, axis: str) -> torch.Tensor:
    """Apply RX or RY; angle scalar or one angle per flattened sample."""
    s = state.reshape(-1, 2**q, 2, 2**(3-q))
    a, b = s.unbind(2)
    c = torch.cos(angle / 2).reshape(-1, 1, 1)
    t = torch.sin(angle / 2).reshape(-1, 1, 1)
    if axis == 'y':
        a1, b1 = c*a - t*b, t*a + c*b
    elif axis == 'x':
        a1, b1 = c*a - 1j*t*b, -1j*t*a + c*b
    else:
        raise ValueError(axis)
    return torch.stack((a1, b1), dim=2).reshape(-1, 16)


class VQC(nn.Module):
    def __init__(self, depth: int = 2, entangle: bool = True) -> None:
        super().__init__()
        self.theta = nn.Parameter(torch.empty(depth, 4, 2))
        nn.init.uniform_(self.theta, -0.2, 0.2)
        self.entangle = entangle
        idx = torch.arange(16)
        for q in range(4):
            target = (q+1) % 4
            perm = idx ^ (((idx >> (3-q)) & 1) << (3-target))
            self.register_buffer(f'cnot_{q}', perm, persistent=False)

    def forward(self, beta: torch.Tensor) -> torch.Tensor:
        shape = beta.shape[:-1]
        if beta.shape[-1] != 4:
            raise ValueError('Four input angles required')
        with torch.autocast(device_type=beta.device.type, enabled=False):
            beta = beta.to(torch.float64 if self.theta.dtype == torch.float64 else torch.float32).reshape(-1, 4)
            state = torch.zeros((len(beta), 16), device=beta.device,
                                dtype=torch.complex128 if beta.dtype == torch.float64 else torch.complex64)
            state[:, 0] = 1
            for q in range(4):
                state = rotate(state, beta[:, q], q, 'y')
            for layer in self.theta:
                for q in range(4):
                    state = rotate(state, layer[q, 0], q, 'x')
                    state = rotate(state, layer[q, 1], q, 'y')
                if self.entangle:
                    for q in range(4):
                        state = state.index_select(-1, getattr(self, f'cnot_{q}'))
            return (state.real.square() + state.imag.square()).reshape(*shape, 16)


class TrigControl(nn.Module):
    """16 trainable mixing parameters; classical product probability features."""
    def __init__(self) -> None:
        super().__init__()
        self.mix = nn.Linear(4, 4, bias=False)
        with torch.no_grad():
            self.mix.weight.copy_(torch.eye(4))

    def forward(self, beta: torch.Tensor) -> torch.Tensor:
        x = self.mix(beta) / 2
        probs = torch.stack((x.cos().square(), x.sin().square()), dim=-1)
        p = probs[..., 0, :]
        for q in range(1, 4):
            p = (p.unsqueeze(-1) * probs[..., q, :].unsqueeze(-2)).flatten(-2)
        return p


class MLPControl(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(4, 4), nn.GELU(), nn.Linear(4, 16))

    def forward(self, beta: torch.Tensor) -> torch.Tensor:
        return self.net(beta).softmax(-1)


class SpatialHRNetClassifier(nn.Module):
    def __init__(self, architecture: str, loss: str, pretrained: bool = True,
                 head_norm: str = 'none') -> None:
        super().__init__()
        c = sum(CHANNELS)
        self.architecture = architecture
        self.residual = architecture.startswith('residual_')
        kind = architecture.split('_', 1)[1]
        if kind not in ('linear', 'mlp', 'trig', 'vqc'):
            raise ValueError(architecture)
        self.kind = kind
        if self.residual:
            # Reproduce the global baseline's initialization sequence exactly.
            base = HRNetClassifier(pretrained=pretrained, head_norm=head_norm)
            self.backbone = base.backbone
            self.head_norm = base.head_norm
            global_classifier = make_head(loss, c)
        else:
            self.backbone = HRNetBackbone(pretrained)
            self.head_norm = nn.LayerNorm(c) if head_norm == 'layer' else nn.Identity()
        self.projection = nn.Identity()
        self.regional_transform = nn.Identity()
        self.collect_diagnostics = False
        self.diagnostics: dict[str, torch.Tensor] = {}
        regional_dim = 2*c if kind == 'linear' else 32
        if kind != 'linear':
            self.projection = nn.Linear(c, 4)
        self.classifier = make_head(loss, regional_dim + (c if self.residual else 0))
        if self.residual:
            # Initial predictions match the global model. The regional readout
            # learns immediately; projection/circuit gradients start after step 1.
            with torch.no_grad():
                dst = self.classifier
                src = global_classifier
                if isinstance(dst, CoralHead):
                    dst.score.weight.zero_()
                    dst.score.weight[:, :c].copy_(src.score.weight)
                    dst.first.copy_(src.first)
                    dst.gaps.copy_(src.gaps)
                else:
                    dst.weight.zero_()
                    dst.weight[:, :c].copy_(src.weight)
                    dst.bias.copy_(src.bias)
        if kind != 'linear':
            self.regional_transform = {'mlp': MLPControl,
                'trig': TrigControl, 'vqc': VQC}[kind]()

    @torch.no_grad()
    def _record_encoding(self, pre: torch.Tensor, beta: torch.Tensor,
                         prob: torch.Tensor, valid: torch.Tensor) -> None:
        # Batch reductions only over valid FOV regions; no retained autograd graph.
        v = valid.unsqueeze(-1)
        n = valid.sum().clamp_min(1)
        u = pre.detach().tanh()
        p = prob.detach().float()
        entropy = -(p * p.clamp_min(1e-12).log()).sum(-1)
        self.diagnostics.update({
            'valid_region_fraction': valid.float().mean(),
            'angle_abs_mean': (beta.detach().abs()*v).sum()/(4*n),
            'tanh_saturation_fraction': ((u.abs() > .95) & v).sum().float()/(4*n),
            'tanh_derivative_mean': ((1-u.square())*v).sum()/(4*n),
            'prob_entropy_norm': (entropy*valid).sum()/(n*math.log(16)),
            'prob_mass_error_max': (p.sum(-1)-1).abs().max(),
        })

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        fused = self.backbone(x)
        z, valid = masked_regional_pool(fused, mask)
        z = self.head_norm(z)
        if self.kind != 'linear':
            with torch.autocast(device_type=x.device.type, enabled=False):
                z = F.layer_norm(z.float(), (z.shape[-1],))
                pre = self.projection(z)
                beta = math.pi * pre.tanh()
                prob = self.regional_transform(beta)
                if self.collect_diagnostics:
                    self._record_encoding(pre, beta, prob, valid)
                z = 16 * prob
        regional = aggregate_regions(z, valid)
        if not self.residual:
            return self.classifier(regional)
        global_z = self.head_norm(masked_global_pool(fused, mask))
        if self.collect_diagnostics:
            with torch.no_grad(), torch.autocast(device_type=x.device.type, enabled=False):
                weight = (self.classifier.score.weight if isinstance(self.classifier, CoralHead)
                          else self.classifier.weight).float()
                c = global_z.shape[-1]
                self.diagnostics.update({
                    'global_score_rms': (global_z.detach().float() @ weight[:, :c].T).square().mean().sqrt(),
                    'regional_score_rms': (regional.detach().float() @ weight[:, c:].T).square().mean().sqrt(),
                })
        return self.classifier(torch.cat((global_z, regional), dim=-1))
