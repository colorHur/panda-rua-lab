"""Streaming adapter for the frozen adjacent recovery-risk implementation."""
from pathlib import Path
import sys
import numpy as np
from recover import Recover, routing
from guarded import Guarded, width_evidence
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'recovery-risk'))
from monitor import Monitor
from risk import scores

class Controller:
    """One instance per episode. Feed the nominal policy at every step, even during takeover."""
    def __init__(self, method, weights, thresholds):
        self.guarded = method in ('rule_plus','ensemble_plus')
        if self.guarded:
            method = method.split('_')[0]
        if method not in ('none','rule','ensemble'):
            raise ValueError(method)
        self.method = method
        self.weights = weights
        self.threshold = None
        if method != 'none':
            self.threshold, hold = thresholds[method]
            if hold != 1:
                raise ValueError('Only single-frame operating points were evaluated')
        self.monitor = Monitor()
        self.pin = None
        self.carried = False
        self.recovery = None

    def step(self, prop, vision, estimate, proposal):
        if self.pin is None:
            self.pin = vision[4:7].copy()
            if not np.isfinite(self.pin).all():
                raise ValueError('Initial target detection required')
        gate, rule, features = self.monitor.step(prop,vision,estimate,proposal)
        self.carried, eligible = routing(prop,vision,proposal,self.pin,self.carried)
        if self.method != 'none' and eligible and self.recovery is None:
            values = scores(np.array([gate]),np.array([rule]),features[None],self.weights)
            if values[self.method][0] >= self.threshold and (not self.guarded or width_evidence(prop)):
                self.recovery = (Guarded if self.guarded else Recover)(prop,self.pin)
        rec = self.recovery
        phase = 'policy' if rec is None else rec.phase
        if phase in ('policy','resume'):
            return proposal.copy(), phase, ''
        part = vision[:4] if np.isfinite(vision[0]) else None
        command = rec.step(prop,part)
        return command, phase, rec.reason
