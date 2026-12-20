"""Field dropout on the online QMIX state, after any rollout sample-and-hold."""
import math

import torch as th
from torch import nn

from .qmix import QMixer


class StateDropoutMixer(QMixer):
    def __init__(self, args):
        super().__init__(args)
        self.mode = args.mixer_dropout_mode
        p = float(args.mixer_dropout_p)
        if self.mode not in {"fixed", "gated", "learned"} or not 0 < p < 1:
            raise ValueError("Invalid mixer dropout mode or drop probability")
        if self.condition_input != "state" or args.mixer_state_noise:
            raise ValueError("Dropout suite expects clean global state")
        self.p = p
        if self.mode == "gated":
            self.gate = nn.Parameter(th.ones(self.state_dim))
        elif self.mode == "learned":
            self.drop_logits = nn.Parameter(th.full((self.state_dim,), math.log(p / (1-p))))

    def transform(self, states, sample=False):
        if self.mode == "gated":
            states = self.gate * states + (1 - self.gate)
        if not sample or not self.training:
            return states
        # Independent uniform draw per replay sample, time and field.
        u = th.rand_like(states)
        if self.mode != "learned":
            return states * (u >= self.p) / (1 - self.p)
        # Hard Bernoulli forward, straight-through logistic relaxation (T=1).
        # Use logit(u) - logit(p_drop) so p=.8 drops the same draws as fixed.
        u = u.clamp(1e-6, 1 - 1e-6)
        score = u.log() - th.log1p(-u) - self.drop_logits
        soft = score.sigmoid()
        keep = (score >= 0).to(soft) + (soft - soft.detach())
        return states * keep / (-self.drop_logits).sigmoid()

    def forward(self, agent_qs, states, sample=False):
        return super().forward(agent_qs, self.transform(states, sample))

    @th.no_grad()
    def project(self):
        if self.mode == "gated":
            self.gate.clamp_(0, 1)
        elif self.mode == "learned":
            # Bound inverse keep scaling at 100.
            self.drop_logits.clamp_(-math.log(99), math.log(99))

    @th.no_grad()
    def stats(self):
        out = {"p_mean": self.p}
        if self.mode == "learned":
            p = self.drop_logits.sigmoid()
            out.update(p_mean=p.mean().item(), p_min=p.min().item(), p_max=p.max().item(),
                       p_std=p.std(unbiased=False).item())
        if self.mode == "gated":
            out["gate_mean"] = self.gate.mean().item()
        return out
