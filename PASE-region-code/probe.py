"""Matched site forecasting probes with two parallel nonlinear paths."""
import math

import torch
from torch import nn

from experiments.pase_deviation.objective import deviation_loss
from experiments.position_state_gw16.objective import loss_terms

BASE = ('SITE', 'SHARED', 'SPLIT')
EXTRA = ('SHARED_DEV', 'SPLIT_DEV')
LOSS = dict(target_minimum=.001, minimum_region_coverage=.8, region_loss_weight=.2, mape_minimum=1.)


def head():
    return nn.Sequential(nn.SiLU(), nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 12))


class Probe(nn.Module):
    def __init__(self, arm, nodes, mean, std):
        super().__init__()
        if arm not in BASE + EXTRA:
            raise ValueError(arm)
        self.arm, self.mean, self.std = arm, mean, std
        self.site_id = nn.Parameter(torch.randn(nodes, 8)*.02)
        self.site = nn.Linear(12+12+4+8, 64)
        self.context = nn.Linear(24, 32, bias=False)
        nn.init.zeros_(self.context.weight)
        self.first, self.second = head(), head()

    def paths(self, x, time, peers):
        # x: raw history [B,12,N]. time: last observed time of day and weekday, cyclic.
        valid = x > 0
        z = torch.where(valid, (x-self.mean)/self.std, 0.)
        feature = torch.cat([z.transpose(1, 2), valid.float().transpose(1, 2),
                             time[:, None].expand(-1, x.size(2), -1),
                             self.site_id[None].expand(len(x), -1, -1)], -1)
        a, b = self.site(feature).chunk(2, dim=-1)
        if self.arm != 'SITE':
            r = self.context(peers)
            if self.arm.startswith('SHARED'):
                a, b = a+r/math.sqrt(2), b+r/math.sqrt(2)
            else:
                a = a+r
        return self.first(a), self.second(b)

    def forward(self, x, time, peers):
        a, b = self.paths(x, time, peers)
        end = x[:, -3:]
        anchor = end.sum(1)/(end > 0).sum(1).clamp_min(1)
        return (anchor[:, :, None]+(a+b)*(self.std/math.sqrt(2))).transpose(1, 2).unsqueeze(-1)


def objective(arm, prediction, x, y, geo):
    loss = loss_terms({'prediction':prediction}, y, geo, LOSS)['loss']
    if arm in EXTRA:
        dev, _ = deviation_loss(prediction, x[..., None], y, geo, 'blocks')
        loss = loss+.1*dev
    return loss
