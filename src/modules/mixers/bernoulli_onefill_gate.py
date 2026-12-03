"""True binary-forward state gates; probabilities never scale mixer inputs."""
import math

import torch as th

from .soft_onefill_gate import SoftOneFillGateMixer


class BernoulliOneFillGateMixer(SoftOneFillGateMixer):
    """Independent mask per batch element, timestep and global-state field.

    Training uses a Binary-Concrete straight-through gradient (biased estimator).
    Targets and mixer evaluation draw hard masks with the same Bernoulli law.
    The actor's observations and decentralized action selection are unchanged.
    """

    def __init__(self, args):
        super().__init__(args)
        self.temperature = float(args.mixer_input_gate_temperature)
        if not math.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError('Bernoulli ST temperature must be positive and finite')

    def sample_mask(self, states, mode='train'):
        if mode not in {'train', 'target', 'eval'}:
            raise ValueError('Unknown Bernoulli one-fill mode')
        logits = self.gate_logits.expand_as(states)
        if mode != 'train':
            return th.bernoulli(logits.sigmoid().detach())
        u = th.rand_like(logits).clamp(1e-6, 1 - 1e-6)
        logistic = logits + u.log() - th.log1p(-u)
        hard = (logistic >= 0).to(logits)
        soft = (logistic / self.temperature).sigmoid()
        return hard + (soft - soft.detach())

    def gate_values(self, states, mode='train'):
        return self.sample_mask(states, mode)
