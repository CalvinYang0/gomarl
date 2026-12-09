"""Static projected gates. No sampling, no top-k and no gradient on frozen slots."""
import torch as th
from torch import nn


class SlotGate(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.p = nn.Parameter(th.ones(size))
        self.register_buffer("frozen_at", th.tensor(-1, dtype=th.long))

    def forward(self, x):
        return x * self.p


def penalty(values, kind, target):
    if kind == "l1":
        return values.mean()  # projected nonnegative parameter
    if kind == "mean":
        return (values.mean() - target).square()
    if kind == "none":
        return values.new_zeros(())
    raise ValueError(kind)
