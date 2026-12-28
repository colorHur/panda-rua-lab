"""Synthetic inputs only. No model or simulator needed."""
import unittest
import numpy as np
from skills import Skills,Anchor
from online_rua import Dispatch
from planner import payload,Language

class Tests(unittest.TestCase):
    def setUp(self):
        self.p=np.array([.01,.1,.99,1.,0,0,0,.04,-.04])
        self.pin=np.array([.23,.10,.95])
        self.part=np.array([.05,.10,.83,0.])
    def create(self,tool,ms=0):
        rec=Skills(self.p,self.pin,lambda prompt:(tool,ms,{}))
        rec.switch('locate')
        for _ in range(4):rec.step(self.p,self.part)
        return rec

    def test_anchor_version(self):
        a=Anchor();a.update(self.part);self.part[0]+=.006
        self.assertFalse(a.valid(1,self.part))
        a.update(self.part)
        self.assertFalse(a.valid(1,self.part))
        self.assertTrue(a.valid(2,self.part))
        a.update(None)
        self.assertFalse(a.valid(3,self.part))

    def test_bad_tool_never_moves(self):
        r=self.create('arbitrary code')
        np.testing.assert_array_equal(r.step(self.p,self.part),np.r_[np.zeros(6),-1])
        self.assertEqual(r.reason,'tool precondition')

    def test_blocked_grasp(self):
        self.part[0]=.103
        r=self.create('GRAB');r.step(self.p,self.part)
        self.assertEqual(r.reason,'tool precondition')

    def test_stop_is_a_real_option(self):
        r=self.create('STOP');r.step(self.p,self.part)
        self.assertEqual(r.reason,'planner stop')

    def test_latency_rounds_up(self):
        r=self.create('GRAB',101)
        for _ in range(3):
            r.step(self.p,self.part)
            self.assertEqual(r.phase,'decide')
        r.step(self.p,self.part)
        self.assertEqual(r.phase,'approach')
        self.assertEqual(len([e for e in r.events if e['event']=='call']),1)

    def test_stale_during_wait(self):
        r=self.create('GRAB',50);r.step(self.p,self.part)
        self.part[0]+=.01;r.step(self.p,self.part)
        self.assertEqual(r.phase,'locate')
        self.assertIsNone(r.memory.pose)
        self.assertFalse(any(e['event']=='dispatch' for e in r.events))

    def test_shift_erases_anchor(self):
        self.part[0]=.103
        r=self.create('SHIFT');r.step(self.p,self.part)
        self.assertTrue(r.pushed);self.assertIsNone(r.memory.pose)
        self.assertEqual(r.phase,'over')

    def test_second_look(self):
        r=self.create('RETRY');r.step(self.p,self.part)
        self.assertEqual(r.phase,'locate')
        for _ in range(5):r.step(self.p,self.part)
        self.assertEqual(r.reason,'tool precondition')

    def test_empty_clamp_replan_once(self):
        r=self.create('RETRY')
        r.switch('clamp');r.age=10;r.prior='GRAB'
        r.step(self.p,None)
        self.assertIsNone(r.memory.pose)
        r.step(self.p,None)
        self.assertEqual(r.retries,1)
        r.switch('locate')
        for _ in range(4):r.step(self.p,self.part)
        self.assertEqual(r.memory.version,3)
        r.planner=lambda _:('GRAB',0,{})
        r.step(self.p,self.part)
        r.switch('clamp');r.age=10;r.step(self.p,None)
        self.assertEqual(r.reason,'empty clamp')

    def test_normal_no_query(self):
        s=Dispatch(lambda prompt:self.fail(prompt))
        a=np.r_[np.zeros(6),1.]
        u,phase,reason=s.step(self.p,np.r_[self.part,self.pin],self.part,a)
        self.assertEqual((phase,reason),('policy',''))
        np.testing.assert_array_equal(u,a)

    def test_unavailable_server(self):
        def broken(obs):raise TimeoutError()
        r=self.create('GRAB');r.planner=broken;r.step(self.p,self.part)
        self.assertEqual(r.reason,'planner error')

    def test_grammar_and_parser(self):
        self.assertIn('SHIFT',payload('probe')['grammar'])
        self.assertEqual(Language(lambda req:dict(content=' RETRY',timings={} ))('probe')[0],'RETRY')

if __name__=='__main__':unittest.main(verbosity=2)
