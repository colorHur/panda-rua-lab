"""Cartesian control, lift checks and velocity-compensated tray handoff."""

import numpy as np
from scipy.spatial.transform import Rotation

TX = 0.123
PARK = np.array([-0.207, 0.0, 1.035])


def clip_norm(v, cap):
    return v * min(1.0, cap / max(np.linalg.norm(v), 1e-12))


def command(p, goal, yaw, grip, speed=0.64):
    delta = clip_norm(19 * (goal - p[:3]), speed)
    omega = np.zeros(3)
    if yaw is not None:
        target = Rotation.from_euler("xyz", [np.pi, 0, yaw])
        omega = clip_norm(1.85 * (target * Rotation.from_quat(p[3:7]).inv()).as_rotvec(), 0.21)
    return np.r_[delta, omega, float(grip)]


class Exit(Exception):
    """Servo stop at a phase timeout."""


class Aligned:
    def __init__(self, cell, policy, receive):
        self.c = cell
        self.reason = "complete"
        self.seen = False

    def step(self, target, grip, phase, cap=0.95):
        dest = target() if callable(target) else target
        self.c.tick(dest, grip, phase, cap)
        return np.linalg.norm(self.c.p[:3] - dest)

    def go(self, target, grip, phase, cap=0.95, tol=0.006):
        for _ in range(64):
            if self.step(target, grip, phase, cap) < tol:
                return
        self.reason = phase + "_timeout"
        raise Exit

    def dwell(self, n, target, grip, phase):
        for _ in range(n):
            self.step(target, grip, phase)

    def lead(self, z):
        y, v = self.c.encoder()
        return np.array([TX, y + 0.12 * v, z])

    def pick(self, src):
        self.go(np.r_[src, 0.949], -1, "approach")
        low = np.r_[src, 0.826]
        self.go(low, -1, "lower", 0.57, 0.003)
        self.dwell(12, low, 1, "grasp")
        self.go(np.r_[src, 0.949], 1, "lift", 0.8)

    def dispatch(self):
        self.go(lambda: self.lead(0.949), 1, "carry", 0.82)
        self.finish_descent()

    def finish_descent(self):
        for _ in range(64):
            self.step(lambda: self.lead(0.847), 1, "place", 0.55)
            now = self.c.encoder()[0]
            if np.linalg.norm(self.c.p[:3] - [TX, now, 0.847]) < 0.0035:
                break
        else:
            self.reason = "place_timeout"
            raise Exit
        self.dwell(10, lambda: self.lead(0.847), -1, "release")
        self.go(lambda: self.lead(0.949), -1, "retreat")
        self.go(np.array([0.003, 0.0, 1.034]), -1, "clear_deck")
