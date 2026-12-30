"""Compare the two selected validation forecasts on identical axes and masks."""
import csv
import zipfile

import numpy as np
import torch

from experiments.original_baseline_gw16.evaluate import native_summary
from experiments.pase_compact_v3.evaluate import collect, replay_validation
from experiments.position_state_gw16.common import require, write_json
from .metrics import diagnostic
from .model import ARMS
from .train import LOG, train_arm


def validation_history(data):
    loader = data.loaders['val_loader']
    require(np.array_equal(loader.order, np.arange(loader.size)), 'Validation order changed')
    blocks = []
    for raw in loader.get_iterator():
        x = torch.from_numpy(raw['x_data'][..., 0])
        blocks.append((x*data.std + data.mean).numpy())
    return np.concatenate(blocks)


def run_pair(root, run_id, data, config, device, checks):
    paired = dict(history=validation_history(data), assignment=data.assignment)
    audits, rows = {}, []
    for arm in ARMS:
        model, best, history = train_arm(root, run_id, arm, data, config, device,
                                         checks[arm]['initial_sha256'])
        schedule = [(r['order_hash'], r['rng_hash'], r['learning_rate']) for r in history]
        if arm == 'FULL':
            reference = schedule
        else:
            require(schedule == reference, 'Unpaired sample order, RNG stream or learning rates')
        arrays, pooled, audit = collect(model, data, config, 'val', device, LOG)
        del model
        replay = replay_validation(pooled, history[best]['validation'])
        native = native_summary(arrays['prediction'], arrays['target'])
        for key in ('sample_ids', 'station_ids', 'target'):
            value = arrays[key][..., 0] if key == 'target' else arrays[key]
            require(np.array_equal(paired.setdefault(key, value), value), 'Different '+key)
        paired[arm] = arrays['prediction'][..., 0]
        diag = diagnostic(paired['history'], paired['target'], paired[arm], data.assignment)
        audits[arm] = dict(best_epoch=best, pooled=pooled, native=native,
                           diagnostic=diag, replay=replay, inference=audit,
                           parameters=checks[arm]['parameters'],
                           train_seconds=sum(r['train_time']['seconds'] for r in history))
        rows.append(dict(arm=arm, full_val_mae=native['horizon_macro']['mae'],
                         pooled_val_mae=pooled['mae'], **{k: v for k, v in diag.items()
                                                        if k.endswith(('_mae', '_mse'))}))
        LOG.info('%s BEST epoch=%d val_native_MAE=%.7f region_MAE=%.7f local_MAE=%.7f',
                 arm, best, rows[-1]['full_val_mae'], diag['region_mae'], diag['local_mae'])
    delta = {key: rows[1][key]-rows[0][key] for key in rows[0] if key != 'arm'}
    rows.append(dict(arm='PLAIN_minus_FULL', **delta))
    with (root/'comparison.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    write_json(root/'summary.json', dict(run_id=run_id, split='val', test_evaluated=False,
                                        paired_schedule_verified=True, arms=audits,
                                        plain_minus_full=delta))
    np.savez(root/'paired_predictions.npz', **paired)


def export(root):
    path = root/'pase_pair_cc_export.zip'
    tmp = path.with_suffix('.tmp')
    with zipfile.ZipFile(tmp, 'w', compression=zipfile.ZIP_DEFLATED) as z:
        for name in ('identity.json', 'summary.json', 'comparison.csv',
                     'FULL_history.json', 'PLAIN_history.json', 'paired_predictions.npz'):
            z.write(root/name, name)
    with zipfile.ZipFile(tmp) as z:
        require(z.testzip() is None, 'Export integrity error')
    tmp.replace(path)
    return path
