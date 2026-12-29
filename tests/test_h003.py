import unittest
import h003 as a
import numpy as np


class AdaptiveTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7)
        self.x = a.h.unit(rng.normal(size=(1100, 12)))
        self.y = np.arange(1100) % 10
        self.tree = a.h.Index(self.x, self.y, 1024, 'spherical')

    def test_disjoint(self):
        for name, n, q in [('digits',1497,300), ('mnist',60000,10000)]:
            pools = [a.split(name,n,q,s) for s in a.SEEDS]
            cal = set(pools[0][1])
            for i,c,t in pools:
                self.assertEqual(set(c),cal)
                self.assertFalse(cal.intersection(t))
                self.assertEqual(len(set(t)),100)
                self.assertEqual(len(set(i)),max(a.PLAN[name])+100)

    def test_no_rescoring_and_fallback(self):
        q = self.x[-1]
        prev = []
        for k, gap, ids, scores in a.trace(self.tree, q):
            np.testing.assert_array_equal(ids[:len(prev)], prev)
            self.assertEqual(len(ids),len(set(ids)))
            prev = ids
        self.assertEqual(len(prev),1024)
        ids, v, count = a.adaptive(self.tree,q,[None]*len(a.STEPS))
        gold, w, _ = a.h.evaluate(self.x[:1024],self.y[:1024],np.arange(1024),q)
        np.testing.assert_array_equal(ids,gold)
        np.testing.assert_allclose(v,w)
        self.assertEqual(count,1024)
        self.assertLess(a.adaptive(self.tree,q,[-5.]*len(a.STEPS))[2],1024)

    def test_tombstones(self):
        index = a.BufferedKD(self.x,self.y,1024)
        index.replace(0,1024)
        index.replace(1024,1025)
        self.assertEqual(index.added,{1025})
        self.assertEqual(index.dead,1)
        ids = index.search(self.x[0])[0]
        self.assertNotIn(0,ids)
        self.assertNotIn(1024,ids)
        self.assertIn(1025,index.search(self.x[1025])[0])

    def test_stage(self):
        rows, meta = a.stage('test',1,1024,self.x,self.y,self.x[-60:-10],
                             self.x[-10:],self.y[-10:])
        self.assertEqual(len(rows),50)
        self.assertEqual(len(a.summarize(rows)),5)
        self.assertEqual(len(meta['cutoffs']),len(a.STEPS))
