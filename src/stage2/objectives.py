"""Nominal and ordinal objectives for the HRNet baseline."""
import torch
from torch import nn
from torch.nn import functional as F

NUM_CLASSES = 5


class CoralHead(nn.Module):
    """Shared score with ordered cutpoints (rank-consistent CORAL-style head)."""
    def __init__(self, in_features: int) -> None:
        super().__init__()
        self.score = nn.Linear(in_features, 1, bias=False)
        self.first = nn.Parameter(torch.tensor(-1.5))
        self.gaps = nn.Parameter(torch.full((3,), 0.54132485))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        cuts = torch.cat((self.first.reshape(1), self.first + F.softplus(self.gaps).cumsum(0)))
        return self.score(x) - cuts


def make_head(name: str, in_features: int) -> nn.Module:
    if name in ('coral', 'coral_nll'):
        return CoralHead(in_features)
    if name in ('ce_rps', 'focal_rps', 'balanced'):
        return nn.Linear(in_features, 5)
    if name == 'corn':
        return nn.Linear(in_features, 4)
    if name not in ('ce', 'mse'):
        raise ValueError(name)
    return nn.Linear(in_features, 5 if name == 'ce' else 1)


def class_weights(labels: torch.Tensor, mode: str = 'sqrt') -> torch.Tensor:
    counts = torch.bincount(labels.long(), minlength=5).float()
    if (counts == 0).any():
        raise ValueError('All classes must occur in fold training data')
    if mode == 'none':
        return torch.ones_like(counts)
    if mode == 'balanced':
        return counts / counts.sum()
    if mode == 'sqrt':
        return (counts.sum() / (5 * counts)).sqrt()
    raise ValueError(mode)


def probabilities(logits: torch.Tensor, name: str) -> torch.Tensor:
    logits = logits.float()
    if name in ('ce', 'ce_rps', 'focal_rps', 'balanced'):
        return logits.softmax(-1)
    if name in ('coral', 'coral_nll', 'corn'):
        q = logits.sigmoid()
        if name == 'corn':
            q = q.cumprod(-1)
        p = torch.cat((1-q[:, :1], q[:, :-1]-q[:, 1:], q[:, -1:]), dim=-1)
        return p.clamp_min(0)
    raise ValueError(name)


def sample_weights(labels: torch.Tensor, name: str, weights: torch.Tensor) -> torch.Tensor:
    return torch.ones_like(labels, dtype=torch.float32) if name == 'balanced' else weights[labels].float()


def objective(logits: torch.Tensor, labels: torch.Tensor, name: str,
              weights: torch.Tensor) -> torch.Tensor:
    logits = logits.float()
    w = sample_weights(labels, name, weights)
    if name == 'ce':
        per_sample = F.cross_entropy(logits, labels, reduction='none')
    elif name in ('ce_rps', 'focal_rps'):
        ce = F.cross_entropy(logits, labels, reduction='none')
        p = logits.softmax(-1)
        if name == 'focal_rps':
            ce = (1-p.gather(1, labels[:, None]).squeeze(1)) * ce
        cdf = p.cumsum(-1)[:, :-1]
        target = (labels[:, None] <= torch.arange(4, device=labels.device)).float()
        per_sample = ce + (cdf-target).square().mean(-1)  # lambda=1
    elif name == 'balanced':
        per_sample = F.cross_entropy(logits + weights.log(), labels, reduction='none')
    elif name == 'corn':
        k = torch.arange(4, device=labels.device)
        eligible = labels[:, None] >= k
        target = (labels[:, None] > k).float()
        terms = F.binary_cross_entropy_with_logits(logits, target, reduction='none')
        # Canonical conditional-task average, class weighting of eligible terms.
        return (w[:, None]*terms*eligible).sum() / (w[:, None]*eligible).sum().clamp_min(1e-12)
    elif name == 'mse':
        per_sample = (logits.squeeze(-1) - labels.float()).square()
    elif name in ('coral', 'coral_nll'):
        targets = (labels[:, None] > torch.arange(4, device=labels.device)).float()
        per_sample = F.binary_cross_entropy_with_logits(logits, targets, reduction='none').mean(dim=1)
        if name == 'coral_nll':
            a, b = logits[:, :-1], logits[:, 1:]
            log_mid = F.logsigmoid(a) + F.logsigmoid(-b) + (-torch.expm1((b-a).clamp_max(-1e-7))).log()
            log_p = torch.cat((F.logsigmoid(-logits[:, :1]), log_mid, F.logsigmoid(logits[:, -1:])), dim=1)
            per_sample = per_sample - .5 * log_p.gather(1, labels[:, None]).squeeze(1)
    else:
        raise ValueError(name)
    return (w * per_sample).sum() / w.sum().clamp_min(1e-12)


def predict(logits: torch.Tensor, name: str) -> torch.Tensor:
    if name in ('ce', 'ce_rps', 'focal_rps', 'balanced'):
        return logits.argmax(dim=1)
    if name == 'corn':
        return probabilities(logits, name).argmax(dim=1)
    if name == 'mse':
        # Fixed thresholds for this first baseline, no fold-validation calibration.
        return torch.bucketize(logits.squeeze(-1).float(), logits.new_tensor([.5, 1.5, 2.5, 3.5]).float(), right=True)
    if name in ('coral', 'coral_nll'):
        return (logits >= 0).sum(dim=1)
    raise ValueError(name)
