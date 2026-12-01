"""Experimental CORAL heads. Legacy models remain in model_spatial.py."""
from dataclasses import dataclass
import math
import torch
from torch import nn
from torch.nn import functional as F
from . import model_spatial as m
from .model_hrnet import CHANNELS, masked_global_pool
from .objectives import CoralHead, make_head

C = sum(CHANNELS)

@dataclass(frozen=True)
class Spec:
    topology: str = 'residual'
    kind: str = 'vqc'
    encoding: str = 'tanh'
    normalized: bool = False
    dropout: float = 0.
    auxiliary: float = 0.
    global_lr_factor: float = 1.
    transform_lr_factor: float = 1.
    circuits: int = 1
    reupload: bool = False
    entangle: bool = True
    fixed: bool = False


@dataclass(frozen=True)
class NightSpec(Spec):
    aggregation: str = 'meanmax'
    positional: bool = False
    grids: tuple[int, ...] = (4,)
    regional_dropout: float = 0.
    aux_decay: bool = False


@dataclass(frozen=True)
class FinalSpec(NightSpec):
    loss: str = 'coral'
    dual: bool = False
    dynamic: bool = False
    gate: bool = False
    backbone: str = 'hrnet'


FINAL_OPTIONS = {
    'base': {},
    'dual': dict(dual=True),
    'dynamic': dict(dual=True, dynamic=True),
    'gate': dict(gate=True),
    'dualnodrop': dict(dual=True, regional_dropout=0.),
    'ce': dict(loss='ce'),
    'rps': dict(loss='ce_rps'),
    'corn': dict(loss='corn'),
    'nll': dict(loss='coral_nll'),
    'focalrps': dict(loss='focal_rps'),
    'balanced': dict(loss='balanced'),
    'dino': dict(backbone='dinov2_vits14'),
    'dinolarge': dict(backbone='dinov2_vitl14'),
    'dinolargefull': dict(backbone='dinov2_vitl14_full'),
    'dinolargelinear': dict(backbone='dinov2_vitl14', encoding='linear'),
    'dinolargefocal': dict(backbone='dinov2_vitl14', loss='focal_rps'),
}


NIGHT_OPTIONS = {
    'base': {},
    'linear': dict(encoding='linear'),
    'pool': dict(aggregation='attention'),
    'poolpos': dict(aggregation='attention', positional=True),
    'self': dict(aggregation='self'),
    'selfpos': dict(aggregation='self', positional=True),
    'selflin': dict(aggregation='self', encoding='linear'),
    'selflinpos': dict(aggregation='self', encoding='linear', positional=True),
    'multiscale': dict(grids=(2, 4, 8)),
    'multiscaleatt': dict(grids=(2, 4, 8), aggregation='attention'),
    'auxdecay': dict(aux_decay=True),
    'regdrop': dict(regional_dropout=.10),
    # Follow-up: same NightSpec and protocol; only these intervention flags change.
    'linpool': dict(encoding='linear', aggregation='attention'),
    'linmultiatt': dict(encoding='linear', grids=(2, 4, 8), aggregation='attention'),
    'linauxdecay': dict(encoding='linear', aux_decay=True),
    'multiattaux': dict(grids=(2, 4, 8), aggregation='attention', aux_decay=True),
    'linmultiattaux': dict(encoding='linear', grids=(2, 4, 8), aggregation='attention', aux_decay=True),
    'regdrop02': dict(regional_dropout=.02),
    'regdrop05': dict(regional_dropout=.05),
    'linregdrop05': dict(encoding='linear', regional_dropout=.05),
    'multiattreg05': dict(grids=(2, 4, 8), aggregation='attention', regional_dropout=.05),
    'auxreg05': dict(aux_decay=True, regional_dropout=.05),
    'multiattauxreg05': dict(grids=(2, 4, 8), aggregation='attention', aux_decay=True, regional_dropout=.05),
    'linmultiattauxreg05': dict(encoding='linear', grids=(2, 4, 8), aggregation='attention', aux_decay=True, regional_dropout=.05),
}


class SpatialAggregator(nn.Module):
    """Masked token mixing, weighted mean plus max; fixed 32-dimensional output."""
    def __init__(self, spec: NightSpec):
        super().__init__()
        self.spec = spec
        self.position = nn.Parameter(torch.zeros(1, 16, 16)) if spec.positional else None
        self.norm = nn.LayerNorm(16) if spec.aggregation == 'self' else nn.Identity()
        self.self_attention = (nn.MultiheadAttention(16, 4, batch_first=True, dropout=0.)
                               if spec.aggregation == 'self' else None)
        self.pool_score = nn.Linear(16, 1, bias=False)
        nn.init.zeros_(self.pool_score.weight)

    def forward(self, tokens: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        v = valid.unsqueeze(-1)
        z = tokens if self.position is None else tokens + self.position
        z = z.masked_fill(~v, 0.)
        if self.self_attention is not None:
            # Unmask one dummy key for all-empty rows to avoid softmax NaNs.
            safe = valid.clone()
            safe[:, 0] |= ~valid.any(dim=1)
            n = self.norm(z)
            h, _ = self.self_attention(n, n, n, key_padding_mask=~safe, need_weights=False)
            z = (z + h).masked_fill(~v, 0.)
        logits = self.pool_score(z).squeeze(-1).masked_fill(~valid, -1e9)
        a = logits.softmax(-1) * valid
        a = a / a.sum(-1, keepdim=True).clamp_min(1e-8)
        mean = (a.unsqueeze(-1)*z).sum(1)
        maximum = m.aggregate_regions(z, valid)[..., 16:]
        return torch.cat((mean, maximum), dim=-1)


def spec_for(name: str) -> Spec:
    if name == 'attention_linear':
        return Spec(topology='attention', kind='linear')
    method, kind = name.rsplit('_', 1)
    if method.startswith('final_'):
        option = method.removeprefix('final_')
        if kind not in ('vqc', 'trig') or option not in FINAL_OPTIONS:
            raise ValueError(name)
        defaults = dict(kind=kind, dropout=.05, auxiliary=.25, grids=(2, 4, 8),
                        aggregation='attention', regional_dropout=.05)
        defaults.update(FINAL_OPTIONS[option])
        return FinalSpec(**defaults)
    if method.startswith('n30_'):
        option = method.removeprefix('n30_')
        if kind not in ('vqc', 'trig') or option not in NIGHT_OPTIONS:
            raise ValueError(name)
        return NightSpec(kind=kind, dropout=.05, auxiliary=.25, **NIGHT_OPTIONS[option])
    if kind not in ('vqc', 'trig', 'mlp'):
        raise ValueError(name)
    options = {
        'residual': {}, 'spatial': dict(topology='spatial'),
        'optim': dict(global_lr_factor=.1, transform_lr_factor=3.),
        'drop10': dict(dropout=.1), 'drop25': dict(dropout=.25), 'drop50': dict(dropout=.5),
        'aux10': dict(auxiliary=.1), 'aux25': dict(auxiliary=.25), 'aux50': dict(auxiliary=.5), 'aux100': dict(auxiliary=1.),
        'drop02aux25': dict(dropout=0.02, auxiliary=0.25),
        'drop05aux25': dict(dropout=0.05, auxiliary=0.25),
        'd05a25_linearangle': dict(dropout=0.05, auxiliary=0.25, encoding='linear'),
        'd05a25_softsign': dict(dropout=0.05, auxiliary=0.25, encoding='softsign'),
        'd05a25_tempered': dict(dropout=0.05, auxiliary=0.25, encoding='tempered'),
        'd05a25_multi2': dict(dropout=0.05, auxiliary=0.25, circuits=2),
        'd05a25_multi4': dict(dropout=0.05, auxiliary=0.25, circuits=4),
        'd05a25_multi8': dict(dropout=0.05, auxiliary=0.25, circuits=8),
        'd05a25_reupload': dict(dropout=0.05, auxiliary=0.25, reupload=True),
        'drop10aux25': dict(dropout=0.10, auxiliary=0.25),
        'drop02aux50': dict(dropout=0.02, auxiliary=0.50),
        'drop05aux50': dict(dropout=0.05, auxiliary=0.50),
        'drop10aux50': dict(dropout=0.10, auxiliary=0.50),
        'norm': dict(normalized=True),
        'linearangle': dict(encoding='linear'), 'softsign': dict(encoding='softsign'),
        'tempered': dict(encoding='tempered'),
        'attention': dict(topology='attention'),
        'boost': dict(topology='boost'),
        'multi': dict(topology='spatial', circuits=4),
        'reupload': dict(topology='spatial', reupload=True),
        'noent': dict(topology='spatial', entangle=False),
        'fixed': dict(topology='spatial', fixed=True),
    }
    if method not in options or (method in ('noent', 'fixed') and kind != 'vqc'):
        raise ValueError(name)
    if method in ('reupload', 'd05a25_reupload') and kind == 'mlp':
        raise ValueError('Reupload uses VQC and matched trigonometric control')
    return Spec(kind=kind, **options[method])


class SplitScore(nn.Module):
    def __init__(self, regional_dim: int, global_dim: int = C):
        super().__init__()
        self.global_readout = nn.Linear(global_dim, 1, bias=False)
        self.regional_readout = nn.Linear(regional_dim, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        d = self.global_readout.in_features
        return self.global_readout(x[..., :d]) + self.regional_readout(x[..., d:])


class FinalSplitScore(SplitScore):
    def __init__(self, regional_dim: int, out_dim: int, gate: bool = False):
        super().__init__(regional_dim)
        if out_dim != 1:
            self.global_readout = nn.Linear(C, out_dim, bias=False)
            self.regional_readout = nn.Linear(regional_dim, out_dim, bias=False)
            nn.init.zeros_(self.regional_readout.weight)
        self.gate = None
        if gate:
            self.gate = nn.Sequential(nn.LayerNorm(C + regional_dim),
                                      nn.Linear(C + regional_dim, 32), nn.GELU(), nn.Linear(32, 1))
            nn.init.zeros_(self.gate[-1].weight)
            nn.init.zeros_(self.gate[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sg = self.global_readout(x[..., :C])
        sr = self.regional_readout(x[..., C:])
        if self.gate is None:
            return sg + sr
        a = self.gate(x).sigmoid()
        return 2*a*sg + 2*(1-a)*sr


class FinalNominalHead(nn.Module):
    def __init__(self, regional_dim: int, out_dim: int):
        super().__init__()
        self.score = FinalSplitScore(regional_dim, out_dim)
        self.bias = nn.Parameter(torch.zeros(out_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.score(x) + self.bias


class ReuploadVQC(m.VQC):
    def forward(self, beta: torch.Tensor) -> torch.Tensor:
        shape = beta.shape[:-1]
        if beta.shape[-1] != 8:
            raise ValueError('Expected eight angles')
        with torch.autocast(device_type=beta.device.type, enabled=False):
            b = beta.to(torch.float64 if self.theta.dtype == torch.float64 else torch.float32).reshape(-1, 2, 4)
            state = torch.zeros((len(b), 16), device=b.device, dtype=torch.complex128 if b.dtype == torch.float64 else torch.complex64)
            state[:, 0] = 1
            for i, layer in enumerate(self.theta):
                for q in range(4):
                    state = m.rotate(state, b[:, i, q], q, 'y')
                for q in range(4):
                    state = m.rotate(state, layer[q, 0], q, 'x')
                    state = m.rotate(state, layer[q, 1], q, 'y')
                if self.entangle:
                    for q in range(4):
                        state = state.index_select(-1, getattr(self, f'cnot_{q}'))
            return (state.real.square() + state.imag.square()).reshape(*shape, 16)


class ReuploadTrig(nn.Module):
    """Two independent 4D input chunks, 16 learned coefficients, nonlinear mixing.
    A parameter-matched classical comparator, not an exact classical emulation.
    """
    def __init__(self):
        super().__init__()
        self.mix = nn.Linear(4, 4, bias=False)
        with torch.no_grad():
            self.mix.weight.copy_(torch.eye(4))

    def forward(self, beta: torch.Tensor) -> torch.Tensor:
        x = self.mix(beta[..., :4]).sin() + beta[..., 4:]
        p = torch.stack(((x/2).cos().square(), (x/2).sin().square()), dim=-1)
        z = p[..., 0, :]
        for q in range(1, 4):
            z = (z.unsqueeze(-1) * p[..., q, :].unsqueeze(-2)).flatten(-2)
        return z


class ExperimentalHRNet(m.SpatialHRNetClassifier):
    def __init__(self, name: str, pretrained: bool = True, head_norm: str = 'none'):
        self.spec = spec_for(name)
        s = self.spec
        # Reuse initialization of the corresponding legacy architecture.
        super().__init__(('residual_' if s.topology in ('residual', 'boost') else 'spatial_') + s.kind,
                         'coral', pretrained and not (isinstance(s, FinalSpec) and s.backbone != 'hrnet'), head_norm)
        self.experiment = name
        self.global_dim = C
        self.aux_output = None
        self.frozen_global = s.topology == 'boost'
        self.angle_dim = 8 if s.reupload else 4*s.circuits
        self.regional_dim = 32*s.circuits
        if s.kind == 'linear':
            self.regional_dim = 2*C
        elif self.angle_dim != 4:
            self.projection = nn.Linear(C, self.angle_dim)
            if s.reupload:
                self.regional_transform = ReuploadVQC() if s.kind == 'vqc' else ReuploadTrig()
            else:
                factory = {'vqc': m.VQC, 'trig': m.TrigControl, 'mlp': m.MLPControl}[s.kind]
                self.regional_transform = nn.ModuleList(factory() for _ in range(s.circuits))
        if s.kind == 'vqc' and not s.entangle:
            self.regional_transform.entangle = False
        if s.fixed:
            self.regional_transform.requires_grad_(False)
        self.attention_readout = nn.Identity()
        self.aux_classifier = nn.Identity()
        if isinstance(s, NightSpec) and s.aggregation != 'meanmax':
            self.attention_readout = SpatialAggregator(s)
        if s.topology in ('residual', 'boost'):
            orig = self.classifier.score.weight.detach().clone()
            self.classifier.score = SplitScore(self.regional_dim)
            with torch.no_grad():
                self.classifier.score.global_readout.weight.copy_(orig[:, :C])
                # Wider residual heads must still start at the global-only prediction.
                if orig.shape[-1] == C + self.regional_dim:
                    self.classifier.score.regional_readout.weight.copy_(orig[:, C:])
                else:
                    nn.init.zeros_(self.classifier.score.regional_readout.weight)
        elif s.topology == 'attention':
            self.attention_readout = nn.Linear(C if s.kind == 'linear' else 16, 1, bias=False)
            nn.init.zeros_(self.attention_readout.weight)
            self.classifier = CoralHead(C)
        elif s.circuits > 1:
            self.classifier = CoralHead(self.regional_dim)
        if s.auxiliary:
            self.aux_classifier = CoralHead(self.regional_dim)
        if isinstance(s, FinalSpec):
            self.global_aux_classifier = nn.Identity()
            self.global_aux_output = None
            self.gradient_probe = None
            if s.backbone != 'hrnet':
                from .model_dino import DINOBackbone
                self.backbone = DINOBackbone(pretrained, variant=s.backbone)
                self.global_dim = self.backbone.output_channels
                if self.global_dim != C:
                    if s.loss != 'coral' or s.gate or s.dual or s.circuits != 1:
                        raise ValueError('FullDim is supported for the matched CORAL presets only')
                    self.head_norm = nn.LayerNorm(self.global_dim) if head_norm == 'layer' else nn.Identity()
                    self.projection = nn.Linear(self.global_dim, self.angle_dim)
                    self.classifier.score = SplitScore(self.regional_dim, self.global_dim)
                    nn.init.zeros_(self.classifier.score.regional_readout.weight)
            if s.loss not in ('coral', 'coral_nll'):
                self.classifier = FinalNominalHead(self.regional_dim, 4 if s.loss == 'corn' else 5)
                self.aux_classifier = make_head(s.loss, self.regional_dim)
            if s.dual:
                self.global_aux_classifier = make_head(s.loss, C)
            if s.dynamic:
                self.register_buffer('aux_ema', torch.zeros(2))
                self.register_buffer('aux_initial', torch.zeros(2))
            if s.gate:
                old = self.classifier.score
                self.classifier.score = FinalSplitScore(self.regional_dim, 1, gate=True)
                self.classifier.score.global_readout.load_state_dict(old.global_readout.state_dict())
                self.classifier.score.regional_readout.load_state_dict(old.regional_readout.state_dict())
        if self.frozen_global:
            self.backbone.requires_grad_(False)
            self.head_norm.requires_grad_(False)
            self.classifier.score.global_readout.requires_grad_(False)
            self.classifier.first.requires_grad_(False)
            self.classifier.gaps.requires_grad_(False)

    def load_global(self, state: dict) -> None:
        """Load a trained fold-specific global EMA. Never load a different fold."""
        self.backbone.load_state_dict({k.removeprefix('backbone.'):v for k,v in state.items() if k.startswith('backbone.')})
        self.head_norm.load_state_dict({k.removeprefix('head_norm.'):v for k,v in state.items() if k.startswith('head_norm.')})
        with torch.no_grad():
            self.classifier.score.global_readout.weight.copy_(state['classifier.score.weight'])
            self.classifier.first.copy_(state['classifier.first'])
            self.classifier.gaps.copy_(state['classifier.gaps'])

    def train(self, mode: bool = True):
        super().train(mode)
        if self.frozen_global:
            self.backbone.eval()
            self.head_norm.eval()
        return self

    def encode(self, a: torch.Tensor) -> torch.Tensor:
        if self.spec.encoding == 'linear':
            return a  # one radian per unit; no saturating activation
        if self.spec.encoding == 'softsign':
            return math.pi * F.softsign(a)
        return math.pi * (a / (2. if self.spec.encoding == 'tempered' else 1.)).tanh()

    def _record_new(self, pre, beta, prob, valid):
        # prob [B,R,K,16]; measure probability normalization per circuit.
        with torch.no_grad():
            v = valid.unsqueeze(-1)
            n = valid.sum().clamp_min(1)
            a = pre.detach().float()
            if self.spec.encoding == 'linear':
                der = torch.ones_like(a)
                sat = torch.zeros_like(a, dtype=torch.bool)
            elif self.spec.encoding == 'softsign':
                der = math.pi / (1 + a.abs()).square()
                sat = F.softsign(a).abs() > .95
            else:
                t = 2. if self.spec.encoding == 'tempered' else 1.
                u = (a/t).tanh()
                der = math.pi/t*(1-u.square())
                sat = u.abs() > .95
            p = prob.detach().float()
            entropy = -(p*p.clamp_min(1e-12).log()).sum(-1)
            self.diagnostics.update(valid_region_fraction=valid.float().mean(),
                angle_abs_mean=(beta.detach().abs()*v).sum()/(self.angle_dim*n),
                encoding_saturation_fraction=(sat & v).sum().float()/(self.angle_dim*n),
                encoding_derivative_mean=(der*v).sum()/(self.angle_dim*n),
                prob_entropy_norm=(entropy*v).sum()/(n*p.shape[-2]*math.log(16)),
                prob_mass_error_max=(p.sum(-1)-1).abs().max())

    def forward(self, x, mask):
        s = self.spec
        if self.frozen_global:
            with torch.no_grad():
                fused = self.backbone(x)
        else:
            fused = self.backbone(x)
        if isinstance(s, NightSpec):
            return self._forward_night(fused, x, mask)
        z, valid = m.masked_regional_pool(fused, mask)
        z = self.head_norm(z)
        with torch.autocast(device_type=x.device.type, enabled=False):
            z = z.float()
            if s.kind == 'linear':
                r = z
            else:
                pre = self.projection(F.layer_norm(z, (self.global_dim,)))
                beta = self.encode(pre)
                if s.circuits > 1:
                    p = torch.stack([c(b) for c,b in zip(self.regional_transform, beta.split(4, dim=-1))], dim=-2)
                else:
                    p = self.regional_transform(beta).unsqueeze(-2)
                if self.collect_diagnostics:
                    self._record_new(pre, beta, p, valid)
                r = (16*p).flatten(-2)
            if s.topology == 'attention':
                e = self.attention_readout(r).squeeze(-1)
                # Handle all-empty masks without softmax(NaN).
                e = e.masked_fill(~valid, -1e9)
                a = e.softmax(-1)*valid
                a = a/a.sum(-1, keepdim=True).clamp_min(1e-8)
                if self.collect_diagnostics:
                    self.diagnostics['attention_max_mean'] = a.detach().amax(-1).mean()
                return self.classifier((a.unsqueeze(-1)*z).sum(1))
            regional = m.aggregate_regions(r, valid)
            if s.normalized:
                regional = 5 * F.layer_norm(regional-1, (regional.shape[-1],))
                regional = regional * valid.any(-1, keepdim=True)
            if s.topology == 'spatial':
                return self.classifier(regional)
            global_z = self.head_norm(masked_global_pool(fused, mask)).float()
            if self.training and s.auxiliary:
                self.aux_output = self.aux_classifier(regional)
            if self.collect_diagnostics:
                with torch.no_grad():
                    sg = self.classifier.score.global_readout(global_z)
                    sr = self.classifier.score.regional_readout(regional)
                    self.diagnostics['global_score_rms'] = sg.square().mean().sqrt()
                    self.diagnostics['regional_score_rms'] = sr.square().mean().sqrt()
                    self.diagnostics['global_score_std'] = sg.std(unbiased=False)
                    self.diagnostics['regional_score_std'] = sr.std(unbiased=False)
            if self.training and s.dropout:
                keep = (torch.rand((len(x),1), device=x.device) >= s.dropout)
                global_z = global_z*keep
            return self.classifier(torch.cat((global_z, regional), dim=-1))

    def _forward_night(self, fused, x, mask):
        s = self.spec
        with torch.autocast(device_type=x.device.type, enabled=False):
            regions = [m.masked_regional_pool(fused, mask, grid=g) for g in s.grids]
            z = self.head_norm(torch.cat([z for z, _ in regions], dim=1)).float()
            valid = torch.cat([v for _, v in regions], dim=1)
            pre = self.projection(F.layer_norm(z, (self.global_dim,)))
            beta = self.encode(pre)
            prob = self.regional_transform(beta)
            if self.collect_diagnostics:
                self._record_new(pre, beta, prob.unsqueeze(-2), valid)
            r = 16 * prob
            parts = []
            flags = []
            offset = 0
            for g in s.grids:
                end = offset + g*g
                v = valid[:, offset:end]
                tokens = r[:, offset:end]
                pooled = (m.aggregate_regions(tokens, v) if s.aggregation == 'meanmax'
                          else self.attention_readout(tokens, v))
                parts.append(pooled)
                flags.append(v.any(-1))
                offset = end
            # Equal weight per nonempty scale, not per token. Shared circuit and aggregator.
            regional = torch.stack(parts, dim=1).sum(1) / torch.stack(flags, dim=1).sum(1, keepdim=True).clamp_min(1)
            global_z = self.head_norm(masked_global_pool(fused, mask)).float()
            if self.training:
                self.aux_output = self.aux_classifier(regional)
                if isinstance(s, FinalSpec) and s.dual:
                    self.global_aux_output = self.global_aux_classifier(global_z)
                    if self.collect_diagnostics:
                        self.gradient_probe = fused
            if self.collect_diagnostics:
                with torch.no_grad():
                    sg = self.classifier.score.global_readout(global_z)
                    sr = self.classifier.score.regional_readout(regional)
                    self.diagnostics.update(global_score_rms=sg.square().mean().sqrt(),
                        regional_score_rms=sr.square().mean().sqrt(),
                        global_score_std=sg.std(unbiased=False),
                        regional_score_std=sr.std(unbiased=False))
            if self.training:
                u = torch.rand((len(x), 1), device=x.device)
                global_z = global_z * (u >= s.dropout)
                # Mutually exclusive masks: never drop both branches.
                if s.regional_dropout:
                    regional = regional * (u < 1-s.regional_dropout)
            return self.classifier(torch.cat((global_z, regional), dim=-1))
