import unittest
import sys
from pathlib import Path
# In the private workspace each sibling keeps shareable sources in public/.
# In a flattened checkout, clearance and rtc resolve their direct siblings.
base = Path(__file__).resolve()
if base.parent.name == 'public':
    for sibling in ('recovery-rtc', 'recovery-rua', 'recovery-regrasp'):
        sys.path.append(str(base.parents[2] / sibling / 'public'))
import numpy as np
from clearance import Clearance, assess, OPEN, BLOCK, MOVE
from reference import Reference

class TestGuard(unittest.TestCase):
    def setUp(self):
        self.p=np.array([.01,.1,.99,1.,0,0,0,.04,-.04]);self.pin=np.array([.23,.10,.95])
        self.part=np.array([.085,.090,.83,0.])
    def test_counterexample(self):
        for mode,expected in [('legacy',OPEN),('stop',BLOCK),('fixed',MOVE),('route',MOVE)]:
            self.assertEqual(assess(self.part,OPEN,False,mode),expected)
    def test_bounds(self):
        for v in [[.085,.06,.83,0],[.085,.11,.83,.21],[np.nan,.09,.83,0]]:
            self.assertEqual(assess(np.array(v),OPEN,False,'route'),BLOCK)
    def test_one_push(self):
        self.assertEqual(assess(self.part,OPEN,True,'route'),BLOCK)
        self.assertEqual(assess(np.array([.138,.091,.83,0.]),OPEN,True,'route'),OPEN)
    def test_missing_receipt(self):
        self.assertEqual(assess(None,'empty clamp',False,'route'),'empty clamp')
    def test_prefetch_and_formal_agree(self):
        r=Clearance(self.p,self.pin,lambda s: ('SHIFT',150,{}));r.switch('locate')
        for _ in range(5):r.step(self.p,self.part)
        self.assertTrue(r.pushed);self.assertIsNone(r.memory.pose)
        self.assertEqual([e['tool'] for e in r.events if e['event']=='dispatch'],['SHIFT'])
        self.assertEqual(sum(e['event']=='issue' for e in r.events),1)
    def test_old_tool_cannot_override_guard(self):
        r=Clearance(self.p,self.pin,lambda s: ('GRAB',150,{}));r.switch('locate')
        for _ in range(5):r.step(self.p,self.part)
        self.assertEqual(r.reason,'tool precondition')
    def test_deadline_uses_revised_rule(self):
        r=Clearance(self.p,self.pin,lambda s: ('GRAB',201,{}));r.switch('locate')
        for _ in range(5):r.step(self.p,self.part)
        self.assertTrue(r.pushed);self.assertTrue(any(e['event']=='timeout' for e in r.events))
    def test_stale_reply(self):
        r=Clearance(self.p,self.pin,lambda s: ('SHIFT',150,{}));r.switch('locate')
        r.step(self.p,self.part)
        for _ in range(5):r.step(self.p,np.array([.14,.09,.83,0.]))
        self.assertTrue(any(e['event']=='stale' for e in r.events));self.assertFalse(r.pushed)
    def test_reference_causal(self):
        ref=Reference(self.pin);pin=self.pin+[.008,0,0];x=self.part.copy()
        for _ in range(2):self.assertEqual(ref.step(x,pin)[1],0)
        y,delta=ref.step(x,pin);self.assertAlmostEqual(delta,.008);self.assertAlmostEqual(y[0],.077)
        np.testing.assert_array_equal(x,self.part)
        for _ in range(40):ref.step(None,None)
        self.assertEqual(ref.step(x,None)[1],0)
    def test_reference_rejects_small_or_large(self):
        for dx in (-.02,-.002,.003,.03):
            ref=Reference(self.pin)
            for _ in range(6):self.assertEqual(ref.step(self.part,self.pin+[dx,0,0])[1],0)
if __name__=='__main__':unittest.main(verbosity=2)
