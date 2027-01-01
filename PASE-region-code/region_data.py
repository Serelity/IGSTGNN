"""Frozen development split. The published array is decoded but only IDs 0..4745 are used."""
import csv
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from experiments.chronological.original_igstgnn_runtime import RELEASE, load_array, sha256
from experiments.position_state_gw16.common import read_json, require
from experiments.position_state_gw16.geometry import RegionGeometry

MANIFEST = Path(__file__).with_name('development.json')
MANIFEST_SHA = '7e0f9231e4c5cccc740ad37d3e51b1a880943586e37a3dafd558aae2eae96ff1'


def check_frames(rows, groups):
    """Verify that no two groups contain the same all-station flow frame."""
    seen = {}
    for group, row in zip(groups, rows):
        for key in ('x_data', 'y_data'):
            for frame in row[key]:
                flow = frame[:, 0].tobytes()
                require(seen.setdefault(flow, group) == group, 'Shared traffic frame crosses groups')
    return len(seen)


def load(directory, device):
    require(sha256(MANIFEST) == MANIFEST_SHA, 'Development split or region assignment changed')
    spec = read_json(MANIFEST)
    val = np.asarray(spec['val_ids'])
    train = np.setdiff1d(np.arange(4746), val)
    groups = np.asarray(spec['connected_group'])
    require((len(train), len(val), len(groups)) == (3909, 837, 4746)
            and len(set(groups)) == 1451 and set(groups[train]).isdisjoint(groups[val]),
            'Invalid development partition')
    hashes = {key: sha256(directory/key) for key in ('incident_all.npy','incident_stats.npz','sensors.csv')}
    require(all(hashes[k] == RELEASE[k] for k in hashes), 'Wrong Contra Costa release')
    with (directory/'sensors.csv').open(encoding='utf-8-sig', newline='') as f:
        station = np.array([int(row['station_id']) for row in csv.DictReader(f)])
    assignment = np.array(spec['assignment'])
    geo = RegionGeometry(assignment).to(device)
    require((len(station), geo.nodes, geo.regions) == (496, 496, 24), 'Station or region axis changed')
    raw = load_array(directory/'incident_all.npy')
    require(len(raw) == 5585, 'Unexpected release size')
    rows = raw[:4746]
    nframes = check_frames(rows, groups)
    with np.load(directory/'incident_stats.npz') as stats:
        def decode(key):
            v = np.stack([row[key][..., 0] for row in rows])*stats['std']+stats['mean']
            require(np.isfinite(v).all() and np.max(abs(v-v.round())) < .001, 'Flow decoding failed')
            return v.round()
        x, y = decode('x_data'), decode('y_data')
    clock = np.stack([r['x_data'][-1, 0, 1:] for r in rows])*np.float32(2*np.pi)
    time = np.concatenate([np.sin(clock), np.cos(clock)], axis=-1)
    # Release statistics are used for inversion only. Refit on valid training histories.
    observed = x[train]
    observed = observed[observed > 0]
    mean, std = float(observed.mean(dtype=np.float64)), float(observed.std(dtype=np.float64))
    info = dict(manifest_sha256=MANIFEST_SHA, hashes=hashes, train_ids=train.tolist(),
                val_ids=val.tolist(), groups=len(set(groups)), val_groups=len(set(groups[val])),
                distinct_flow_frames=nframes, shared_train_val_frames=0, test_evaluated=False,
                scaler_fit='positive_train_history', mean=mean, std=std)
    print(f'Contra Costa train={len(train)} val={len(val)} groups={info["groups"]} '
          f'val_groups={info["val_groups"]} overlap=0 mean={mean:.6f} std={std:.6f}')
    return SimpleNamespace(x=torch.as_tensor(x, device=device), y=torch.as_tensor(y, device=device),
                           time=torch.as_tensor(time, device=device), mean=mean, std=std, geo=geo,
                           train=train, val=val, groups=groups, station=station, assignment=assignment, info=info)


def peer_history(x, geo, mean, std):
    """Per-time mean and availability of other sites. No target or future mask."""
    valid = (x > 0).float()
    values = x*valid
    count = (valid @ geo.S) @ geo.S.T - valid
    total = (values @ geo.S) @ geo.S.T - values
    avg = torch.where(count > 0, (total/count.clamp_min(1)-mean)/std, 0.)
    coverage = count/(geo.counts[geo.assignment]-1).clamp_min(1)
    return torch.cat([avg, coverage], 1).transpose(1, 2).contiguous()
