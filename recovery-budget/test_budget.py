"""Synthetic tests for dispatch and audit. No robot data, model files or server needed."""
import contextlib
import io
import json
from pathlib import Path
import sys
import unittest

base=Path(__file__).resolve()
if base.parent.name=='public':
    for sibling in ('recovery-clearance','recovery-rtc','recovery-rua','recovery-regrasp'):
        sys.path.append(str(base.parents[2]/sibling/'public'))
import numpy as np
import torch
from report import grouped_interval, report
from agent import Branch, receipt, OPEN, BLOCK, MOVE, BUDGETS, HOLD
from value import Value, batch, loss, quote, train
from rua import policies, ask

class TestBudget(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.pose=np.array([.085,.092,.83,0.])
        self.p=np.array([.01,.1,.99,1.,0,0,0,.04,-.04])
        self.pin=np.array([.23,.10,.95])
        self.net=Value()

    def test_receipt(self):
        obs=receipt(self.pose,OPEN)
        self.assertEqual(obs['allowed'],['GRAB','SHIFT'])
        self.assertEqual(obs['prefer'],'SHIFT')
        self.assertEqual(receipt(self.pose,MOVE)['allowed'],['SHIFT'])
        self.assertEqual(receipt([.155,.090,.83,0.],BLOCK)['allowed'],[])
        for bad in (None,[np.nan,.092,.83,0.]):
            with self.assertRaises(ValueError):receipt(bad,OPEN)

    def test_wait_and_stale(self):
        b=Branch(self.p,self.pin,lambda obs,t:'SHIFT')
        b.memory.update(self.pose)
        b.plan(OPEN)
        for _ in range(3):np.testing.assert_array_equal(b.step(self.p,self.pose),HOLD)
        b.step(self.p,None)
        self.assertFalse(b.pushed)
        self.assertEqual(b.phase,'locate')
        self.assertTrue(any(x['event']=='invalidate' for x in b.events))

    def test_unavailable_tool(self):
        b=Branch(self.p,self.pin,lambda obs,t:'GRAB')
        b.memory.update(self.pose)
        b.plan(MOVE)
        with self.assertRaises(ValueError):b.step(self.p,self.pose)

    def test_no_options_no_call(self):
        for x,expected in [(.155,'STOP'),(.085,'SHIFT')]:
            obs=receipt([x,.092,.83,0.],BLOCK)
            result=policies(self.net,obs,120,lambda args:self.fail('redundant call'))
            for row in result.values():
                for mode in ('timed','value','rua','raw'):self.assertEqual(row[mode],expected)
                self.assertFalse(row['calls'])

    def test_boundary_and_prompt(self):
        requests=[]
        def stub(args):
            requests.append(args)
            return {'content':' SHIFT' if 'ESTIMATE' in args['prompt'] else 'GRAB'}
        obs=receipt(self.pose,OPEN)
        for t,expected in [(155,'SHIFT'),(156,'GRAB')]:
            row=policies(self.net,obs,t,stub)['400']
            self.assertEqual(row['timed'],expected)
            self.assertEqual((row['raw'],row['rua']),('GRAB','SHIFT'))
            self.assertEqual(row['value'],max(row['estimate'],key=lambda a:row['estimate'][a]['score']))
        self.assertEqual(len(requests),4*len(BUDGETS))
        self.assertTrue(all(a['temperature']==0 for a in requests))
        with self.assertRaises(ValueError):ask(lambda args:{'content':'MOVE'},'invalid')

    def test_monotone_probabilities(self):
        rows=[quote(self.net,self.pose,['GRAB'],b)['GRAB'] for b in (80,145,240,272)]
        for e in ('success','contact'):
            p=[r[e] for r in rows]
            self.assertTrue(all(0<=v<=1 for v in p))
            self.assertEqual(p,sorted(p))
        with self.assertRaises(ValueError):quote(self.net,self.pose,[],20)
        with self.assertRaises(ValueError):quote(self.net,self.pose,['GRAB'],0)

    def test_grouping_and_horizons(self):
        row=dict(group=1,pose=self.pose,action='GRAB',event=0,duration=82,limit=83)
        with self.assertRaises(ValueError):train([row],[row])
        _,_,w=batch([row,row,dict(row,group=2)])
        torch.testing.assert_close(w,torch.tensor([.25,.25,.5]))
        x,y,w=batch([row])
        # The grid contains only step 80 for this row. At 80 no event has occurred.
        p=self.net(x,torch.tensor([80]))[0]
        torch.testing.assert_close(loss(self.net,(x,y,w))[1],p.square().sum())

    def test_counts_and_source_interval(self):
        self.assertEqual(grouped_interval({'1':12}),[25.,25.])
        self.assertEqual(grouped_interval({'-1':1,'1':1}),[-25.,25.])
        a=json.loads(base.with_name('evidence.json').read_text())
        with contextlib.redirect_stdout(io.StringIO()):
            report(a)
            a['results']['360']['value']['rescued']+=1
            with self.assertRaises(AssertionError):report(a)

if __name__=='__main__':unittest.main(verbosity=2)
