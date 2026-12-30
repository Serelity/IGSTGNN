"""Fixed-budget paired CC training, with one atomic checkpoint per arm."""
import logging

import numpy as np
import torch

from experiments.chronological.original_igstgnn_runtime import rng_fingerprint
from experiments.pase_compact_v3.state import epoch_order, state_digest
from experiments.position_state_gw16.common import (
    atomic_save, load_state, require, restore_rng, rng_state, tensor_tree_hash, write_json,
)
from experiments.position_state_gw16.train import run_phase, seed_all
from .model import SEED, make_model

LOG = logging.getLogger('pair')


def train_arm(root, run_id, arm, data, config, device, initial_hash):
    model = make_model(data, config, arm, device)
    require(tensor_tree_hash(model.state_dict()) == initial_hash, 'Initialization changed')
    train, val = data.loaders['train_loader'], data.loaders['val_loader']
    optimizer = torch.optim.Adam(model.parameters(), lr=config['learning_rate'],
                                 weight_decay=config['weight_decay'], eps=config['adam_eps'])
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=config['lr_milestones'], gamma=config['lr_gamma'])
    path = root/(arm+'.pt')
    history, best, best_weights = [], None, None
    if path.exists():
        saved = load_state(path)
        require(saved['run_id'] == run_id and saved['arm'] == arm
                and saved['state_payload_sha256'] == state_digest(saved),
                'Checkpoint belongs to another experiment or is damaged')
        history, best = saved['history'], saved['best']
        require(len(history) == saved['epoch']+1 and best == min(
            range(len(history)), key=lambda i: history[i]['validation']['mae']),
            'Invalid BEST selection')
        best_weights = saved['best_weights']
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        scheduler.load_state_dict(saved['scheduler'])
        restore_rng(saved['rng'])
        LOG.info('%s restored epoch %d', arm, saved['epoch'])

    for epoch in range(len(history), config['max_epochs']+1):
        order = epoch_order(SEED, epoch, train.size) if epoch else np.arange(train.size, dtype=np.int64)
        train.set_order(order)
        lr = optimizer.param_groups[0]['lr']
        training, train_time = None, {'seconds': 0.}
        if epoch:
            training, train_time = run_phase(model, train, data, config, device, optimizer)
        validation, val_time = run_phase(model, val, data, config, device)
        if epoch:
            scheduler.step()
        else:
            seed_all(SEED+104729)  # Match compact stage-zero evaluation and dropout.
        history.append(dict(epoch=epoch, learning_rate=lr, order_hash=tensor_tree_hash(order),
                            rng_hash=rng_fingerprint(), training=training, validation=validation,
                            train_time=train_time, val_time=val_time))
        if best is None or validation['mae'] < history[best]['validation']['mae']:
            best = epoch
            best_weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        state = dict(run_id=run_id, arm=arm, epoch=epoch, history=history,
                     model=model.state_dict(), best=best, best_weights=best_weights,
                     optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                     rng=rng_state())
        state['state_payload_sha256'] = state_digest(state)
        atomic_save(path, state)
        LOG.info('%s epoch=%d/%d val_MAE=%.7f best=%d train_s=%.2f',
                 arm, epoch, config['max_epochs'], validation['mae'], best, train_time['seconds'])

    require(len(history) == config['max_epochs']+1, 'Unexpected training budget')
    write_json(root/(arm+'_history.json'), history)
    model.load_state_dict(best_weights)
    return model, best, history
