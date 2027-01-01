"""Aligned validation scores and paired changes. All future-dependent groups are post hoc."""
import csv

import numpy as np
import torch

from experiments.pase_deviation.metrics import group_scores
from experiments.pase_deviation.objective import direction_groups, peer_mean
from experiments.position_state_gw16.geometry import RegionGeometry
from experiments.position_state_gw16.objective import PooledStatistics
from experiments.position_state_gw16.common import require, write_json
from probe import LOSS


def masks(x, y, geo):
    past = (x > 0).all(1, keepdim=True)
    n = geo.lift(geo.S.T @ past.double())
    size = geo.counts[geo.assignment].view(1, 1, -1, 1)
    coverage = past & (n >= 4) & (n >= .8*size)
    end = x[:, -3:].sum(1, keepdim=True)
    long = end-x[:, :3].sum(1, keepdim=True)
    short = end-x[:, -6:-3].sum(1, keepdim=True)

    def trend(delta):
        return delta*peer_mean(delta, past, n, geo)

    a, b = trend(long), trend(short)
    conflict = (a < 0) | (b < 0)
    aligned = (a > 0) & (b > 0)
    out = dict(history_agree=coverage & aligned, history_conflict=coverage & conflict,
               history_tie=coverage & ~conflict & ~aligned, history_insufficient=~coverage)

    direction, _, _ = direction_groups(x, y, geo)
    opp, same = direction[:, -1:] < 0, direction[:, -1:] > 0
    turn = opp & (a > 0)
    reversal = (y[:, -3:].sum(1, keepdim=True)-end)*long
    out.update(opp=opp, same=same, same_to_opp=turn, same_to_same=same & (a > 0),
               opp_to_opp=opp & (a < 0), opp_to_same=same & (a < 0),
               site_turn=turn & (reversal < 0), peer_turn=turn & (reversal > 0))
    return {k:v[:, 0, :, 0].numpy() for k,v in out.items()}


def save_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def report(root, data, predictions, best, seed):
    ids = data.val
    x, y = (z[torch.as_tensor(ids, device=z.device)].cpu().double()[..., None] for z in (data.x, data.y))
    geo = RegionGeometry(data.assignment).double()
    valid = (y[..., 0] > LOSS['target_minimum']).numpy()
    subsets = dict(all=np.ones(valid.shape[::2], dtype=bool), **masks(x, y, geo))
    scores, errors, metrics = {}, {}, []
    for arm, pred in predictions.items():
        p = torch.from_numpy(pred).double()
        stat = PooledStatistics(LOSS)
        stat.update({'prediction':p, 'reference':x[:, -1:].expand_as(p)}, y, geo)
        pooled = stat.result()
        require(abs(pooled['mae']-best[arm]['mae']) < 1e-5, 'Best checkpoint replay failed')
        groups = group_scores(x[..., 0].numpy(), y.numpy(), pred, data.assignment)
        scores[arm] = dict(best_epoch=best[arm]['epoch'], pooled=pooled, groups=groups)
        errors[arm] = np.where(valid, (p-y).abs().numpy()[..., 0], 0.).sum(1)
        metrics.append(dict(arm=arm, epoch=best[arm]['epoch'], mae=pooled['mae'],
                            region_mae=pooled['region_mae'], opp=groups['opp']['station_mae'],
                            same=groups['same']['station_mae'], same_to_opp=groups['same_to_opp']['station_mae'],
                            same_to_same=groups['same_to_same']['station_mae'],
                            opp_dev=groups['opp']['deviation_mae'], recall=groups['opp']['predicted_opp_rate'],
                            false_positive=groups['same']['predicted_opp_rate']))
    save_csv(root/'metrics.csv', metrics)
    write_json(root/'summary.json', dict(seed=seed, split='val', test_evaluated=False, arms=scores))
    np.savez_compressed(root/'paired_predictions.npz', sample_ids=ids, connected_group=data.groups[ids],
                        history=x[..., 0].float().numpy(), target=y[..., 0].float().numpy(),
                        station_ids=data.station, assignment=data.assignment,
                        **{k:v[..., 0] for k,v in predictions.items()})

    # Resample whole groups of overlapping windows. Keep numerator and valid point count paired.
    unique, ix = np.unique(data.groups[ids], return_inverse=True)
    size = len(unique)
    weights = np.random.default_rng(2025).multinomial(size, np.full(size, 1/size), size=2000).astype(float)
    pairs = [('SITE','SHARED'), ('SHARED','SPLIT'), ('SITE','SPLIT')]
    if 'SPLIT_DEV' in predictions:
        pairs += [('SHARED','SHARED_DEV'), ('SPLIT','SPLIT_DEV'), ('SHARED_DEV','SPLIT_DEV')]
    rows = []
    for group, select in subsets.items():
        count = valid.sum(1)*select
        active = count > 0
        totals = np.bincount(ix, weights=count.sum(1), minlength=size)
        if not totals.sum():
            continue
        den = weights @ totals
        for ref, new in pairs:
            diff = (errors[new]-errors[ref])*select
            delta = diff.sum()/totals.sum()
            sums = np.bincount(ix, weights=diff.sum(1), minlength=size)
            draws = (weights @ sums)[den>0]/den[den>0]
            lo, hi = np.quantile(draws, [.025, .975])
            base, alt = [(errors[k]*select).sum()/totals.sum() for k in (ref,new)]
            if group in scores[new]['groups']:
                require(abs(alt-scores[new]['groups'][group]['station_mae']) < 1e-7, 'Group MAE mismatch')
            rows.append(dict(reference=ref, candidate=new, group=group, site_windows=int(active.sum()),
                             valid_points=int(count.sum()), clusters=int((totals>0).sum()),
                             ref_mae=base, new_mae=alt, delta=delta, lo95=lo, hi95=hi,
                             win_share=float((diff[active] < 0).mean())))
            if group in ('all','history_agree','history_conflict','opp','same','same_to_opp'):
                print(f'{new} - {ref} {group} delta={delta:+.4f} group_interval=[{lo:+.4f},{hi:+.4f}]')
    save_csv(root/'comparison.csv', rows)
