"""Controller contract tests, with synthetic inputs only."""
import unittest
import numpy as np
from recover import Recover, routing
from guarded import Guarded, width_evidence

class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.p=np.array([.01,.1,.99,1.,0,0,0,.015,-.015])
        self.pin=np.array([.23,.10,.95])
        self.part=np.array([.05,.10,.83,0.])
        self.v=np.r_[self.part,self.pin]
        self.a=np.r_[np.zeros(6),1.]
        self.r=Recover(self.p,self.pin)

    def test_no_previous_carry(self):
        self.assertEqual(routing(self.p,self.v,self.a,self.pin,False),(False,False))
        self.assertTrue(routing(self.p,self.v,self.a,self.pin,True)[1])

    def test_suppress_near_pin_or_release(self):
        self.assertFalse(routing(self.p,self.v,-self.a,self.pin,True)[1])
        self.v[:2]=self.pin[:2]
        self.assertFalse(routing(self.p,self.v,self.a,self.pin,True)[1])

    def test_no_missing_pose_trigger(self):
        self.v[0]=np.nan
        self.assertFalse(routing(self.p,self.v,self.a,self.pin,True)[1])

    def test_short_bias_keeps_grip(self):
        for z in [.95,.95,.99]:
            self.part[2]=z
            self.assertEqual(self.r.step(self.p,self.part)[-1],1)
        self.assertEqual(self.r.phase,'resume')

    def test_reacquisition(self):
        self.r.step(self.p,self.part)
        self.assertEqual(self.r.phase,'retreat')
        p=self.p.copy()
        p[:3]=self.r.retreat
        for _ in range(8): self.r.step(p,None)
        self.assertEqual(self.r.phase,'locate')
        for _ in range(3): self.r.step(p,self.part)
        self.r.step(p,None)
        for _ in range(3): self.r.step(p,self.part)
        self.assertIsNone(self.r.fix)
        self.r.step(p,self.part)
        self.assertEqual(self.r.phase,'approach')
        np.testing.assert_array_equal(self.r.fix,self.part)

    def test_guard_veto(self):
        self.r.switch('locate')
        self.part[0]=.103
        for _ in range(4): self.r.step(self.p,self.part)
        self.assertEqual(self.r.reason,'guard exclusion')

    def test_no_blind_descent(self):
        self.r.switch('locate')
        for _ in range(36): self.r.step(self.p,None)
        self.assertEqual(self.r.phase,'abort')

    def test_single_bad_frame_does_not_release(self):
        self.r.switch('insert')
        self.part[:]=[.23,.10,.915,0]
        for _ in range(2):self.r.step(self.p,self.part)
        self.r.step(self.p,None)
        self.r.step(self.p,self.part)
        self.assertEqual(self.r.phase,'insert')

    def test_width_corroboration(self):
        for mm,flag in [(23,True),(26,False),(30,False),(33,False),(40,True)]:
            self.p[7:]=[mm/1000,0]
            self.assertEqual(width_evidence(self.p),flag)

    def test_push_once_and_clear_old_fix(self):
        rec=Guarded(self.p,self.pin)
        rec.switch('locate')
        self.part[0]=.103
        for _ in range(4): rec.step(self.p,self.part)
        self.assertEqual(rec.phase,'over')
        for phase,dx,z in [('over',0,.935),('descend',0,.831),('push',.059,.831),('raise',.059,.984)]:
            self.assertEqual(rec.phase,phase)
            self.p[:3]=rec.entry+[dx,0,0]
            self.p[2]=z
            rec.step(self.p,None)
        self.assertIsNone(rec.fix)
        self.assertEqual(rec.buffer,[])
        rec.switch('locate')
        for _ in range(4):rec.step(self.p,self.part)
        self.assertEqual(rec.reason,'guard exclusion')

    def test_unsafe_push_vetoed(self):
        for y,yaw in [(.085,0),(.1,.23)]:
            rec=Guarded(self.p,self.pin)
            rec.switch('locate')
            for _ in range(4): rec.step(self.p,np.array([.103,y,.83,yaw]))
            self.assertEqual(rec.reason,'guard exclusion')

if __name__=='__main__': unittest.main(verbosity=2)
