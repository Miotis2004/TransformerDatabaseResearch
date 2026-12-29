import unittest
import h002 as h
import numpy as np


class IndexTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.x = h.unit(rng.normal(size=(1300, 12)))
        self.y = np.arange(len(self.x)) % 10

    def test_updates_and_bounds(self):
        for method in ('median','spherical'):
            tree = h.Index(self.x,self.y,1024,method)
            for old in range(50):
                tree.replace(old,1024+old)
            ids = np.concatenate(tree.groups)
            np.testing.assert_array_equal(np.sort(ids),np.arange(50,1074))
            for q in self.x[1100:1110]:
                for kind in ('box','sphere'):
                    for group,limit in zip(tree.groups,tree.upper(q,kind)):
                        self.assertTrue(np.all(h.scores(self.x[group],q)<=limit))

    def test_ties_and_empty_leaf(self):
        self.x[:] = self.x[0]
        tree = h.Index(self.x,self.y,512,'spherical')
        for i in range(64):
            tree.replace(i,512+i)
        self.assertEqual(tree.count.min(),0)
        ids, _, _ = tree.search(self.x[0],'both','box')
        np.testing.assert_array_equal(ids,np.arange(64,74))

    def test_paired_stream(self):
        rows = h.stream(self.x,self.y,self.x[-8:],self.y[-8:],1024,42,'test')
        self.assertEqual(len(rows),240)
        self.assertEqual(len(h.summarize(rows)),30)
        for row in rows:
            if row['policy'].startswith('p'):
                self.assertGreaterEqual(row['scanned'],float(row['policy'][1:])/100)

    def test_pruning(self):
        x = np.ones((1024,1))
        x[:512] = -1
        tree = h.Index(x,self.y,len(x),'median')
        for kind in ('sphere','box'):
            for mode in ('vote','top','both'):
                ids, _, count = tree.search(x[0],mode,kind)
                self.assertLess(count,len(x))
                np.testing.assert_array_equal(ids,np.arange(10))

    def test_zero(self):
        with self.assertRaises(ValueError):
            h.unit(np.zeros((1,2)))


if __name__ == '__main__':
    unittest.main()
