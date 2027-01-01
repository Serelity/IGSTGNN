"""Training-only deviation supervision in original flow units, [B,12,N,1]."""
import torch


def peer_mean(value, valid, count, geo):
    """Mean over the other complete sites, retaining gradients through those sites."""
    observed = torch.where(valid, value, 0.)
    total = geo.lift(geo.S.T.to(value.dtype) @ observed)
    return (total - observed) / (count - 1).clamp_min(1)


@torch.no_grad()
def direction_groups(history, target, geo):
    """Compare four 3-step changes to the same last-three historical reference."""
    # Traffic counts are integers. Keep roundoff from turning ties into changes.
    x, y = history.round(), target.round()
    valid = (torch.isfinite(x) & (x > 0) & torch.isfinite(y) & (y > 0)).all(1, keepdim=True)
    count = geo.lift(geo.S.T.to(x.dtype) @ valid.to(x.dtype))
    size = geo.counts[geo.assignment].view(1, 1, -1, 1)
    eligible = valid & (count >= 4) & (count >= .8 * size)
    delta = y.unflatten(1, (4, 3)).sum(2) - x[:, -3:].sum(1, keepdim=True)
    peers = peer_mean(delta, valid, count, geo)
    label = torch.where(eligible, (delta * peers).sign(), 0.)
    return label, eligible, count


def deviation_loss(prediction, history, target, geo, mode):
    """MAE of residual contrasts over selected site-steps, not a batch of group means."""
    label, eligible, count = direction_groups(history, target, geo)
    if mode == 'terminal':
        label = label[:, -1:].expand_as(label)
    elif mode != 'blocks':
        raise ValueError('Expected blocks or terminal supervision')
    active = (label < 0).repeat_interleave(3, dim=1)
    error = torch.where(eligible, prediction - target, 0.)
    deviation = error - peer_mean(error, eligible, count, geo)
    n = active.sum()
    # No selected site-step gives a differentiable zero, including on GPU.
    return torch.where(active, deviation.abs(), 0.).sum() / n.clamp_min(1), n
