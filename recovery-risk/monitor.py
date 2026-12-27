"""Streaming candidate detector. No simulator state, intervention metadata or clock."""
import math
import numpy as np

class Monitor:
    def __init__(self):
        self.pin = None
        self.carry = False
        self.acquired = False
        self.gap = 0
        self.streaks = np.zeros(4)
        self.history = []

    def step(self, p, vision, estimate, action):
        if self.pin is None:
            self.pin = vision[4:6].copy()
            assert np.isfinite(self.pin).all()
        seen = np.isfinite(vision[0])
        closed = action[6] > .1
        xy = np.linalg.norm(estimate[:2]-self.pin)*1000
        dx, dy = (p[:2]-estimate[:2])*1000
        lateral = abs(dy*math.cos(estimate[3])-dx*math.sin(estimate[3]))
        width = abs(p[7]-p[8])*1000
        lag = (p[2]-estimate[2])*1000
        if seen and closed and estimate[2] > .93:
            if xy > 30:
                self.carry = True
            if xy <= 8:
                self.acquired = True
        if seen:
            self.gap = 0
        elif self.gap or (self.carry and closed and xy > 30 and p[2] > .93):
            self.gap += 1

        grasp = closed and seen and p[2] < .855 and xy > 100
        drop = self.carry and closed and xy > 30 and p[2] > .92
        align = self.acquired and closed and seen and estimate[2] > .86
        signals = np.array([self.gap, lateral if grasp else 0,
                            max(0,lag) if drop and seen else 0, xy if align else 0])
        active = signals >= [3,8,20,8]
        self.streaks = (self.streaks+1)*active
        severity = signals/np.array([60.,15.,30.,14.])
        rule = float(max(severity))
        now = np.r_[severity, self.streaks/10, (width-30)/20, lag/40,
                    action[1:3],float(seen),float(closed)]
        now = np.clip(now,-4,4)
        self.history.append(now)
        self.history = self.history[-5:]
        x = np.r_[now, now-self.history[0],np.mean(self.history,axis=0)]
        return bool(active.any()), rule, x

def stream(v):
    m=Monitor()
    for p,vis,est,a in zip(v['proprio'],v['vision'],v['estimate'],v['action'],strict=True):
        yield m.step(p,vis,est,a)

def extract(v):
    mask,rule,x=zip(*stream(v))
    return np.asarray(mask),np.asarray(rule),np.stack(x)

def first(scores, threshold, persistence):
    count=0
    for i,score in enumerate(scores):
        count=count+1 if score>=threshold else 0
        if count>=persistence:
            return i
    return None
