"""Visual servo teacher. Only stereo estimates, EEF proprioception and internal history enter decisions."""

import numpy as np
from scipy.spatial.transform import Rotation as Rot


def orient(prop, yaw):
    des = Rot.from_euler("xyz", [np.pi, 0, yaw])
    return (des * Rot.from_quat(prop[3:7]).inv()).as_rotvec()


def bounded(x, cap):
    return x * min(1.0, cap / max(np.linalg.norm(x), 1e-10))


PHASES = (
    "view",
    "approach",
    "lower",
    "clamp",
    "lift",
    "align",
    "insert",
    "retry",
    "release",
    "withdraw",
    "clear",
)


class Guide:
    def __init__(self):
        self.phase = "view"
        self.age = self.streak = self.retries = self.lost = 0
        self.pin = None
        self.release = None
        self.best = np.inf
        self.clock = 0
        self.reason = ""

    def switch(self, phase):
        self.phase = phase
        self.age = self.streak = 0
        self.best = np.inf

    def act(self, prop, part, pin):
        self.clock += 1
        self.age += 1
        pos = prop[:3].astype(float)
        gap = float(abs(prop[7] - prop[8]))
        phase = self.phase
        grip = (
            -1.0
            if phase in ("view", "approach", "lower", "release", "withdraw", "clear")
            else 1.0
        )
        delta = np.zeros(3)
        angle = np.zeros(3)
        if phase == "view":
            if part is not None and pin is not None and self.age >= 5:
                self.pin = pin.copy()
                self.yaw = part[3]
                self.target = part[:3] - 0.065 * np.array(
                    [np.cos(self.yaw), np.sin(self.yaw), 0]
                )
                self.target[2] = 0.831
                self.switch("approach")
        elif phase in ("approach", "lower", "clamp", "lift"):
            goal = self.target.copy()
            angle = orient(prop, self.yaw)
            if phase == "approach":
                goal[2] = 0.893
                if np.linalg.norm(pos - goal) < 0.004 and np.linalg.norm(angle) < 0.035:
                    self.switch("lower")
            elif phase == "lower":
                if np.linalg.norm(pos - goal) < 0.0028:
                    self.switch("clamp")
            elif phase == "clamp":
                if self.age >= 11:
                    if gap < 0.012:
                        self.reason = "empty grip"
                    self.switch("lift")
            elif phase == "lift":
                goal[2] = 1.004
                if pos[2] > 0.991 and part is not None:
                    if part[2] < 0.962:
                        self.reason = "part not lifted"
                    self.switch("align")
            delta = goal - pos
        elif phase in ("align", "insert", "retry"):
            if part is None:
                self.lost += 1
                self.streak = 0
                if self.lost > 6:
                    self.reason = "vision lost"
                return np.r_[np.zeros(6), grip]
            self.lost = 0
            # Observed rim direction is independent of wrist yaw after slip.
            xy = self.pin[:2] - part[:2]
            width = np.linalg.norm(xy)
            dz = part[2] - self.pin[2]
            yaw = Rot.from_quat(prop[3:7]).as_euler("xyz")[2] - part[3]
            angle = orient(prop, yaw)
            delta[:2] = xy
            if phase == "align":
                delta[2] = 0.047 - dz
                self.streak = (
                    self.streak + 1
                    if width < 0.0032 and abs(part[3]) < 0.055 and dz > 0.027
                    else 0
                )
                if self.streak >= 5:
                    self.switch("insert")
            elif phase == "insert":
                delta[2] = -0.047 - dz
                if width > 0.005:
                    delta[2] = 0.0
                self.streak = (
                    self.streak + 1
                    if width < 0.0052 and abs(part[3]) < 0.095 and dz < -0.025
                    else 0
                )
                if self.streak >= 3:
                    self.release = pos.copy()
                    self.switch("release")
                elif self.age >= 62 or (width > 0.01 and dz < 0.025):
                    self.retries += 1
                    if self.retries > 2:
                        self.reason = "retry limit"
                    self.switch("retry")
            else:
                delta[2] = 0.048 - dz
                if dz > 0.031:
                    self.switch("align")
        elif phase == "release":
            delta = self.release - pos
            if self.age >= 8 and gap > 0.061:
                self.switch("withdraw")
        elif phase == "withdraw":
            delta = np.r_[self.release[:2], 1.03] - pos
            if pos[2] > 0.995:
                self.switch("clear")
        else:
            delta = np.zeros(3)
        return self.command(phase, delta, angle)

    def command(self, phase, delta, angle):
        cap = {"insert": 0.24, "retry": 0.30, "lower": 0.29}.get(phase, 0.56)
        v = bounded(delta * 17, cap)
        if phase == "insert":
            v = np.r_[
                bounded(delta[:2] * 17, 0.16), np.clip(delta[2] * 17, -0.24, 0.24)
            ]
        grip = (
            -1.0
            if phase in ("view", "approach", "lower", "release", "withdraw", "clear")
            else 1.0
        )
        return np.r_[v, bounded(angle * 1.75, 0.20), grip]
