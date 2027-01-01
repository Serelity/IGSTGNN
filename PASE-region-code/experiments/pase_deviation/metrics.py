"""Matched validation groups. Only score after the model has produced all predictions."""
import torch

from experiments.position_state_gw16.geometry import RegionGeometry
from .objective import direction_groups, peer_mean


@torch.no_grad()
def group_scores(history, target, prediction, assignment):
    geo = RegionGeometry(assignment).double()
    x = torch.as_tensor(history, dtype=torch.float64).unsqueeze(-1).round()
    y, p = [torch.as_tensor(v, dtype=torch.float64) for v in (target, prediction)]
    if x.shape != y.shape or p.shape != y.shape or not torch.isfinite(p).all():
        raise ValueError('Validation predictions and targets must be aligned and predictions finite')
    label, sites, n = direction_groups(x, y, geo)
    err = p - y
    contrast = err - peer_mean(err, sites, n, geo)

    # Historical direction only uses historical availability, as in the original audit.
    past = (torch.isfinite(x) & (x > 0)).all(1, keepdim=True)
    past_n = geo.lift(geo.S.T @ past.double())
    anchor = x[:, -3:].sum(1, keepdim=True)
    change = anchor - x[:, :3].sum(1, keepdim=True)
    previous = (change * peer_mean(change, past, past_n, geo)).sign()[:, 0]

    def changes(values):
        delta = values.unflatten(1, (4, 3)).sum(2) - anchor
        return delta, peer_mean(delta, sites, n, geo)

    actual, region = changes(y.round())
    estimate, regional_estimate = changes(p)
    rows = {}

    def report(group, select, block=None):
        k = 3 if block is None else block
        spans = slice(None) if block is None else slice(3*k, 3*k+3)
        size = int(select.sum())
        if not size:
            return
        a, b, d, r = (v[:, k][select] for v in (actual, region, estimate, regional_estimate))
        rows[group] = dict(
            site_windows=size,
            station_mae=float(err[:, spans].abs().mean(1)[select].mean()),
            deviation_mae=float(contrast[:, spans].abs().mean(1)[select].mean()),
            direction_hit=float((a*d > 0).double().mean()),
            predicted_opp_rate=float((d*r < 0).double().mean()),
            true_abs_gap=float((a-b).abs().mean()/3),
            predicted_abs_gap=float((d-r).abs().mean()/3))

    # These groups score all 12 steps, with directions and magnitudes at steps 10–12.
    for name, sign in (('same', 1), ('opp', -1)):
        mask = label[:, -1] == sign
        report(name, mask)
        report('same_to_'+name, mask & (previous > 0))
        report('opp_to_'+name, mask & (previous < 0))
        for k in range(4):
            report('block{}_{}'.format(k+1, name), label[:, k] == sign, k)
    return rows
