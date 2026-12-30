"""Small synthetic checks. No published samples or GPU needed."""
import logging
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import zipfile

import numpy as np
import torch

from experiments.pase_compact_v3.model import build_model
from experiments.pase_compact_v3.protocol import configuration
from experiments.pase_pair_cc.evaluate import export, run_pair
from experiments.pase_pair_cc import run
from experiments.pase_pair_cc.model import ARMS, SEED, make_model
from experiments.pase_pair_cc.run import register
from experiments.pase_pair_cc.train import train_arm
from experiments.position_state_gw16.common import (
    atomic_save, load_state, read_json, runtime, tensor_tree_hash,
)
from experiments.state_exchange_multidata.data import EventPublishedLoader
from tests.test_position_state_gw16_model import fixture


class PairTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(59)
        self.data, self.config, self.x, self.event = fixture()

    def test_same_tensors_full_unchanged_plain_unconstrained(self):
        torch.manual_seed(SEED)
        original = build_model(self.data, self.config, 'FULL', 'cpu').eval()
        full, plain = [make_model(self.data, self.config, a, 'cpu').eval() for a in ARMS]
        self.assertEqual(tensor_tree_hash(full.state_dict()), tensor_tree_hash(plain.state_dict()))
        with torch.no_grad():
            f, p = full(self.x, self.event), plain(self.x, self.event)
            self.assertTrue(torch.equal(original(self.x, self.event)['prediction'], f['prediction']))
            self.assertLess(float(full.geometry.pool(f['beta']).abs().max()), 1e-6)
            self.assertGreater(float(plain.geometry.pool(p['beta']).abs().max()), 1e-5)
            self.assertFalse(torch.equal(f['prediction'], p['prediction']))
            self.assertTrue(torch.equal(plain.geometry.center(self.x), self.x))

    def test_ordinary_first_step_uses_complete_nodes_and_raw_weights(self):
        c = dict(self.config, horizon=1)
        m = make_model(self.data, c, 'PLAIN', 'cpu').eval()
        g, head = m.geometry, m.head
        h = torch.randn(2, 6, 32)
        origin = torch.randn_like(h)
        vector, support = torch.randn(2, 32), torch.ones(2, 6, dtype=torch.bool)
        graphs = (m.forward_graph, m.backward_graph, m.regional_graph, m.regional_backward)
        a, b, _ = head(h, origin, vector, support, m.position(), g, graphs, c, 'PLAIN')
        cond, source = head.condition_source(origin, vector, support, 0)
        coarse = g.pool(h)
        cv, lv = head.coarse_norm(coarse), head.local_norm(h)
        w = head.exchange.network(torch.cat([cond, g.lift(cv), lv], -1)).tanh()
        up = head.pool_map(g.pool(w[..., :1]*h))
        down = head.lift_map(w[..., 1:]*g.lift(coarse))
        dc = head.coarse_update(torch.cat([head.coarse_graph(cv, *graphs[2:]), g.pool(cond)], -1))
        dn = head.local_update(torch.cat([head.local_graph(lv, *graphs[:2]), cond], -1))
        sc, sn = head.step_logits.sigmoid()
        torch.testing.assert_close(a[:, 0], head.coarse_readout(sc*(dc+up+g.pool(source))))
        torch.testing.assert_close(b[:, 0], head.local_readout(sn*(dn+down+source)))

    def test_resume_selection_replay_and_export(self):
        data = self.data
        data.assignment[:] = 0
        data.graphs = (*data.graphs[:2], np.ones((1, 1), np.float32))
        data.identity = {'dataset': 'Contra_Costa', 'loader_batching': {}}
        data.station_ids = list(range(6))
        data.event_counts = dict(type=6, description=29)
        c = dict(configuration(), nodes=6, batch_size=2, max_epochs=2, lr_milestones=[1])
        samples = [dict(x_data=x.numpy(), y_data=x.numpy()[::-1].copy(),
                        incident_features={'Type': 0}, incident_distances=np.ones((6, 3)))
                   for x in self.x]
        data.loaders = {k: EventPublishedLoader(samples, 2, logging.getLogger(), data.event_counts)
                        for k in ('train_loader', 'val_loader')}
        checks = {a: dict(initial_sha256=tensor_tree_hash(make_model(data, c, a, 'cpu').state_dict()),
                          parameters=0) for a in ARMS}
        env = runtime('cpu', 1, SEED)
        with TemporaryDirectory() as tmp, TemporaryDirectory() as ref:
            root = Path(tmp)
            key = register(root, data, c, checks, env)
            args = (key, 'FULL', data, c, 'cpu', checks['FULL']['initial_sha256'])
            train_arm(Path(ref), *args)

            def interrupted(path, state):
                atomic_save(path, state)
                if state['epoch'] == 1:
                    raise InterruptedError

            with patch('experiments.pase_pair_cc.train.atomic_save', interrupted):
                with self.assertRaises(InterruptedError):
                    train_arm(root, *args)
            self.assertEqual(key, register(root, data, c, checks, env))
            with self.assertRaises(ValueError):
                register(root, data, dict(c, dropout=.5), checks, env)

            def cpu_pair(directory, run_id, loaded, config, device, init):
                self.assertEqual(device, 'cuda:0')
                run_pair(directory, run_id, loaded, config, 'cpu', init)

            with (patch.object(run, 'ROOT', root),
                  patch('sys.argv', ['run', 'run', '--data-dir', tmp]),
                  patch.object(run, 'torch'),
                  patch.object(run, 'runtime', return_value=env),
                  patch.object(run, 'configuration', return_value=c),
                  patch.object(run, 'load_data', return_value=data),
                  patch.object(run, 'check_pair', return_value=checks),
                  patch.object(run, 'run_pair', cpu_pair)):
                run.main()
            self.assertIn('PASE_PAIR_CC_COMPLETE', (root/'record.log').read_text())
            final = load_state(root/'FULL.pt')
            expected = load_state(Path(ref)/'FULL.pt')
            for name in ('model', 'best_weights', 'optimizer', 'scheduler', 'rng'):
                self.assertEqual(tensor_tree_hash(final[name]), tensor_tree_hash(expected[name]))
            self.assertEqual(final['best'], int(np.argmin(
                [r['validation']['mae'] for r in final['history']])))
            with patch('experiments.pase_pair_cc.train.run_phase', side_effect=AssertionError):
                run_pair(root, key, data, c, 'cpu', checks)
            with zipfile.ZipFile(export(root)) as z:
                self.assertIn('paired_predictions.npz', z.namelist())
                self.assertFalse(any(p.endswith('.pt') for p in z.namelist()))
            summary = read_json(root/'summary.json')
            self.assertFalse(summary['test_evaluated'])
            self.assertTrue(summary['paired_schedule_verified'])
            self.assertEqual(summary['plain_minus_full']['local_mae'],
                             summary['arms']['PLAIN']['diagnostic']['local_mae'] -
                             summary['arms']['FULL']['diagnostic']['local_mae'])
