"""Panda fixture experiment. Only the executor has access to the workcell."""

import sys
from pathlib import Path
from xml.etree import ElementTree as ET
import numpy as np

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent / "recovery-horizon"
sys.path.insert(0, str(BASE / "public" if (BASE / "public").is_dir() else BASE))
from bridge_e import Station, Workcell, env_id, judge, sha, vec
from servo_e import Aligned, Exit, command, PARK
from optical_e import read
from scheduler_e import Scheduler

__all__ = ["Cell", "Workcell", "env_id", "judge", "sha", "Exit", "PARK", "read", "Scheduler"]


class Cell(Station):
    def __init__(self, rack, fences):
        super().__init__(rack)
        tree = ET.fromstring(self.xml)
        world = tree.find("worldbody")
        for n, (left, right, low, high) in enumerate(fences):
            ET.SubElement(
                world,
                "geom",
                type="box",
                name=f"guard{n}",
                pos=vec([(left + right) / 2, (low + high) / 2, 0.8175]),
                size=vec([(right - left) / 2, (high - low) / 2, 0.0175]),
                rgba=".94 .48 .13 1",
                group="1",
                contype="1",
                conaffinity="1",
            )
        self.xml = ET.tostring(tree, encoding="unicode")
        self.nf = len(fences)

    def reset(self, cfg):
        self.yaw = 0.0
        self.requests = []
        self.angles = []
        self.latched = False
        self.guard_log = []
        self.pad_log = []
        super().reset(cfg)
        self.bar = {self.sim.model.geom_name2id(f"guard{i}") for i in range(self.nf)}

    def sample(self, *a, **kw):
        codes = 0
        touching = 0
        for contact in self.sim.data.contact:
            i, j = int(contact.geom1), int(contact.geom2)
            if j in self.arm:
                i, j = j, i
            if i in self.arm and j in self.bar:
                codes = 1
            if i in self.arm and self.part_ids.get(j) == self.active:
                touching = 1
        self.guard_log.append(codes)
        self.pad_log.append(touching)
        return super().sample(*a, **kw)

    def send(self, u, phase):
        self.requests.append(u.copy())
        self.angles.append(float(self.yaw))
        if self.latched and u[-1] > 0:
            u = u.copy()
            u[-1] = -1.0
        super().send(u, phase)

    def tick(self, xyz, grip, phase, speed=0.83):
        self.send(command(self.p, np.asarray(xyz), self.yaw, grip, speed), phase)

    def arrays(self):
        return dict(
            **super().arrays(),
            requested=np.array(self.requests),
            yaw=np.array(self.angles),
            guard=np.array(self.guard_log, dtype="u1").reshape(-1, 25),
            pads=np.array(self.pad_log, dtype="u1").reshape(-1, 25),
        )

    def park(self):
        self.yaw = 0.0
        ctl = Aligned(self, "safe", None)
        ctl.go(PARK, -1, "park")
        ctl.dwell(4, PARK, -1, "still")

    def push(self, xy):
        ctl = Aligned(self, "safe", None)
        self.yaw = 0.0
        behind = np.r_[np.array(xy) - [0.036, 0], 0.95]
        ctl.go(behind, 1, "push_over")
        ctl.dwell(5, behind, 1, "push_close")
        ctl.go(np.r_[behind[:2], 0.821], 1, "push_lower", 0.46, 0.003)
        end = np.r_[np.array(xy) + [0.024, 0], 0.821]
        ctl.go(end, 1, "push", 0.25, 0.003)
        ctl.go(np.r_[end[:2], 0.951], 1, "push_lift", 0.72)
        self.park()

    def grab(self, xy, turn):
        ctl = Aligned(self, "safe", None)
        if turn:
            self.yaw = -np.pi / 2 if xy[1] > 0 else np.pi / 2
            ctl.go(np.r_[xy, 0.949], -1, "orient")
            ctl.dwell(18, np.r_[xy, 0.949], -1, "align")
        ctl.pick(np.array(xy))
        width = abs(self.p[7] - self.p[8])
        self.last_lift = width
        if 0.025 < width < 0.054:
            ctl.dispatch()
            return True
        self.park()
        return False
