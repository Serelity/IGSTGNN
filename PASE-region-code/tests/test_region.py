"""Synthetic checks. No archive, network or GPU required."""
import os
os.environ.setdefault('MKL_THREADING_LAYER', 'SEQUENTIAL')
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from experiments.position_state_gw16.geometry import RegionGeometry
from probe import BASE, EXTRA, Probe, objective
from region_data import peer_history
from report import masks
from run import fit


class RegionChecks(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(2025)
        torch.set_num_threads(1)
        self.geo = RegionGeometry([0,0,0,0,1])
        self.x = torch.randint(1, 100, (12,12,5)).float()
        self.t = torch.randn(12,4)
        self.r = peer_history(self.x, self.geo, 50., 20.)

    def test_reference(self):
        x = self.x.clone()
        x[0,0] = torch.tensor([40.,0.,60.,80.,22.])
        x[1,1] = 0
        r = peer_history(x, self.geo, 50., 20.)
        self.assertAlmostEqual(r[0,0,0].item(), 1.)
        self.assertAlmostEqual(r[0,0,12].item(), 2/3)
        self.assertFalse(r[:,4].any())
        self.assertFalse(r[1,:,[1,13]].any())
        x[:,:,0] = 0
        self.assertTrue(torch.equal(r[:,0], peer_history(x,self.geo,50.,20.)[:,0]))

    def test_paths_and_targets(self):
        changed = self.x.clone()
        changed[:,:,1] += 100
        r1 = peer_history(changed, self.geo, 50., 20.)
        for arm in BASE+EXTRA:
            m = Probe(arm, 5, 50., 20.)
            # Activate the initially zero projection. Independence at initialization alone is vacuous.
            with torch.no_grad():
                m.context.weight.fill_(.01)
            a,b = m.paths(self.x, self.t, self.r)
            u,v = m.paths(changed, self.t, r1)
            self.assertEqual(torch.equal(a[:,0],u[:,0]), arm=='SITE')
            self.assertEqual(torch.equal(b[:,0],v[:,0]), not arm.startswith('SHARED'))
            self.assertTrue(torch.equal(a[:,4],u[:,4]) and torch.equal(b[:,4],v[:,4]))
            p = m(self.x,self.t,self.r)
            target = self.x.flip(1)[...,None]
            self.assertTrue(torch.isfinite(objective(arm,p,self.x,target,self.geo)))
            target.zero_()
            self.assertTrue(torch.equal(p, m(self.x,self.t,self.r)))

    def test_turn_and_history(self):
        x = torch.full((1,12,5,1), 10., dtype=torch.float64)
        x[:, -3:] = 20.
        y = torch.full_like(x, 30.)
        y[:,:,0] = 5.
        geo = self.geo.double()
        before = masks(x,y,geo)
        self.assertTrue(before['site_turn'][0,0])
        self.assertTrue(before['history_agree'][0,0])
        self.assertTrue(before['history_insufficient'][0,4])
        y[:,:,0], y[:,:,1:] = 30., 5.
        after = masks(x,y,geo)
        self.assertTrue(after['peer_turn'][0,0])
        for k in before:
            if k.startswith('history_'):
                np.testing.assert_array_equal(before[k], after[k])

    def test_resume(self):
        d = SimpleNamespace(x=self.x, time=self.t, peers=self.r, y=self.x.flip(1),
                            geo=self.geo, train=np.arange(9), val=np.arange(9,12), mean=50., std=20.)
        with TemporaryDirectory() as a, TemporaryDirectory() as b:
            args = (d,'SPLIT_DEV',2025,'synthetic')
            fit(Path(a), *args, epochs=1)
            history, _, p = fit(Path(a), *args, epochs=3)
            other, _, q = fit(Path(b), *args, epochs=3)
            np.testing.assert_array_equal(p,q)
            self.assertEqual([r['mae'] for r in history], [r['mae'] for r in other])


if __name__ == '__main__':
    unittest.main()
