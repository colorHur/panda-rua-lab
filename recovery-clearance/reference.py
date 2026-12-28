"""Causal reference for one calibrated station with a stationary peg."""
from collections import deque
import numpy as np

class Reference:
    def __init__(self, pin):
        self.x = float(pin[0])
        if not np.isfinite(self.x):
            raise ValueError('initial peg required')
        self.samples = deque(maxlen=5)
        self.t = 0

    def step(self, part, pin):
        self.t += 1
        if pin is not None and np.isfinite(pin[0]):
            self.samples.append((self.t, float(pin[0])-self.x))
        while self.samples and self.t-self.samples[0][0] > 40:
            self.samples.popleft()
        delta = 0.
        if len(self.samples) >= 3:
            estimate = float(np.median([x for _,x in self.samples]))
            if .005 < abs(estimate) <= .012:
                delta = estimate
        if part is None:
            return None, delta
        corrected = part.copy()
        corrected[0] -= delta
        return corrected, delta
