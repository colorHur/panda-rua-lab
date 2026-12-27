import unittest
import numpy as np
from monitor import extract,first
from risk import assess,stats,disjoint,fit,select

def sample(n=90):
    return dict(proprio=np.tile([0,0,.99,1,0,0,0,.015,-.015],(n,1)),
                vision=np.tile([0.,0,.99,0,.25,.1,.95],(n,1)),
                estimate=np.tile([0.,0,.99,0],(n,1)),
                action=np.tile([0.,0,0,0,0,0,1],(n,1)))

class Contract(unittest.TestCase):
    def test_future(self):
        v=sample()
        before=extract(v)
        for a in v.values(): a[20:]=.155
        after=extract(v)
        for a,b in zip(before,after):
            np.testing.assert_array_equal(a[:20],b[:20])
    def test_no_truth(self):
        v=sample()
        before=extract(v)
        v.update(command=np.ones((90,7)),stop='timeout',scheduled=np.ones(90))
        for a,b in zip(before,extract(v)): np.testing.assert_array_equal(a,b)
    def test_missing(self):
        v=sample()
        v['vision'][4:80,:4]=np.nan
        mask,rule,x=extract(v)
        self.assertTrue(np.isfinite(x).all())
        self.assertEqual(first(mask,.5,1),6)
        self.assertEqual(first(rule,1.,1),63)
        self.assertFalse(mask[80])
    def test_hold(self):
        self.assertEqual(first([1,0,1,1],.5,2),3)
        self.assertIsNone(first([1,0,1],.5,2))
    def test_cutoff(self):
        r=dict(fail=True,onset=10,n=20)
        self.assertEqual(assess(r,16),'tp')
        self.assertEqual(assess(r,17),'late')
        self.assertEqual(assess(r,9),'early')
        self.assertEqual(assess(r,None),'silent')
        self.assertEqual(assess(dict(r,onset=None),12),'unmarked')
    def test_denominators(self):
        rec=[dict(fail=y,alarm=t,n=20,onset=10,lead=20-t if t else None)
             for y,t in [(True,11),(True,None),(True,19),(False,10),(False,None)]]
        s=stats(rec)
        self.assertEqual((s['tp'],s['fp'],s['fn'],s['late']),(1,1,2,1))
        self.assertEqual(s['median_lead_s'],.45)
    def test_reject_test_training(self):
        with self.assertRaises(AssertionError): fit([{'fold':'test'}])
        with self.assertRaises(AssertionError): select([{'fold':'test'}],'rule')
    def test_reject_identical_histories(self):
        rows=[dict(group=i,seed=i,initial=i,prefix=i,x=np.zeros((12,2)),fold=k)
              for i,k in enumerate(['train','test'])]
        with self.assertRaises(AssertionError): disjoint(rows)
    def test_reject_same_group(self):
        rows=[dict(group=1,seed=i,initial=i,prefix=i,x=np.full((12,2),i),fold=k)
              for i,k in enumerate(['train','val'])]
        with self.assertRaises(AssertionError): disjoint(rows)
if __name__=='__main__': unittest.main(verbosity=2)
