"""Paired compact FULL and ordinary two-branch control."""
import torch

from experiments.pase_compact_v3.model import build_model
from experiments.position_state_gw16.train import seed_all
from experiments.position_state_gw16.common import require, tensor_tree_hash
from experiments.position_state_gw16.geometry import RegionGeometry
from experiments.position_state_gw16.objective import loss_terms
from experiments.state_exchange_multidata.data import device_batch

ARMS = ('FULL', 'PLAIN')
SEED = 2025


class PlainGeometry(RegionGeometry):
    """Keep the partition, pool and lift. Let the node branch carry full states.

    Making Q the identity affects the initial node state, tanh coefficients,
    downward message, direct source, recurrent node state and node readout.
    No parameter is redrawn. Loss and scoring both use final node predictions.
    """
    def center(self, x):
        return x


def make_model(data, config, arm, device):
    require(arm in ARMS, 'Unknown paired arm')
    seed_all(SEED)
    model = build_model(data, config, 'FULL', 'cpu')
    if arm == 'PLAIN':
        model.geometry = PlainGeometry(data.assignment)
        model.head.options = dict(model.head.options, interior_center=False)
    model.arm = model.paper_arm = arm
    model.paper_protocol = dict(arm=arm, protocol='compact_pair_cc_v1',
                                from_scratch=True, centered=arm == 'FULL')
    return model.to(device)


def check_pair(data, config, device):
    """One forward and backward on two training examples, no optimizer step."""
    loader = data.loaders['train_loader']
    raw = loader._build_batch(loader.original_samples[:2])
    x, y, event = device_batch(raw, data, device)
    checks = {}
    for arm in ARMS:
        model = make_model(data, config, arm, device)
        model.train()  # cuDNN GRU backward requires training mode.
        out = model(x, event)
        loss = loss_terms(out, y, model.geometry, config)['loss']
        loss.backward()
        params = list(model.parameters())
        require(all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in params),
                arm+' has an unused parameter or a nonfinite gradient')
        for layer in (model.head.pool_map, model.head.lift_map):
            require(bool(layer.weight.grad.abs().max() > 0), arm+' has an inactive exchange')
        pooled = float(model.geometry.pool(out['beta'].detach()).abs().max())
        require((pooled < 1e-5) == (arm == 'FULL'), 'Unexpected node-readout constraint')
        checks[arm] = dict(initial_sha256=tensor_tree_hash(model.state_dict()),
                           parameters=sum(p.numel() for p in params),
                           max_abs_mean_beta=pooled)
    require(checks['FULL']['initial_sha256'] == checks['PLAIN']['initial_sha256'],
            'Initial tensors are different')
    require(all(c['parameters'] == 73357 for c in checks.values()), 'Unexpected CC capacity')
    return checks
