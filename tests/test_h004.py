import unittest
import h004 as b
import numpy as np


class SustainedTests(unittest.TestCase):
    def test_recycling(self):
        live = set(range(100))
        stream = list(b.edits(100, 110, 5000, 4107))
        for _, old, new in stream:
            self.assertIn(old, live)
            self.assertNotIn(new, live)
            live.remove(old)
            live.add(new)
        self.assertEqual(len(live), 100)
        self.assertEqual(stream[10][2], stream[0][1])

    def test_packed_equality(self):
        rng = np.random.default_rng(8)
        x = b.h.unit(rng.normal(size=(1100, 32)))
        y = rng.integers(10, size=len(x))
        live = np.arange(1024)
        tree = b.h.Index(x, y, 1024, 'spherical')
        tree.replace(3,1024)
        live[3] = 1024
        for cuts in ([None]*5, [10.]*5, [-10.]*5, [None, 10., None, None, None]):
            for q in x[1024:1034]:
                ids, vote, work = b.fallback(tree,q,cuts,x[live],y[live],live)
                orig, v, n = b.a.adaptive(tree,q,cuts)
                np.testing.assert_array_equal(ids,orig)
                np.testing.assert_allclose(vote,v,atol=1e-10)
                self.assertGreaterEqual(work,n)

    def test_windows_and_cost(self):
        info = dict(dataset='test', n=2, seed=1, setup_ms=dict(dense=0,original=5,packed=10))
        rows = [dict(method=m,mixed_ms=1,update_ms=.1,read_ms=.9,accuracy=1,
                     recall=1,scored_ratio=1) for m in b.METHODS for _ in range(501)]
        totals = list(b.summarize(info,rows))
        blocks = list(b.windows(info,rows))
        self.assertEqual(len(blocks),6)
        self.assertEqual(blocks[-1]['cumulative_ms'],511)
        self.assertEqual(totals[-1]['speedup'],501/511)

    def test_mnist_holdout(self):
        raw = (np.ones((1100,40)),np.ones((10000,40)),np.arange(1100),np.arange(10000))
        raw[0][:] = np.random.default_rng(42).normal(size=raw[0].shape)
        used = set()
        for seed in b.a.SEEDS:
            rng = np.random.default_rng(seed)
            rng.permutation(1100)
            used.update(rng.permutation(10000)[:100])
            _, cal, ev = b.a.split('mnist',1100,10000,seed)
            used.update(cal)
            used.update(ev)
        for seed in b.a.SEEDS:
            *_, labels = b.prepare(raw,'mnist',seed,[512],5000)
            self.assertEqual(len(set(labels)),5000)
            self.assertFalse(used.intersection(labels))
