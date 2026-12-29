"""Finite-horizon RUA skill planner. NumPy only, no simulation imports or IDs."""

import math
from dataclasses import dataclass, replace
from functools import lru_cache
import numpy as np
from memory_f import ACTIONS, options, zone

ZONES = ("free", "rail", "corner")
PICK = ("GRASP", "TURN")
COST = 0.002
ASK_COST = 0.12
SAFE = 0.08
MAX_DEPTH = 7


@dataclass(frozen=True)
class State:
    x: float
    y: float
    tray: float
    v: float
    zone: int
    verified: bool
    alarm: bool
    tested: bool
    pushed: bool
    tries: int
    hint: bool
    missing: bool
    remaining: int
    step: int

    @classmethod
    def read(cls, o):
        options(o)  # exact field whitelist
        if not np.isfinite([*o["xy"], *o["tray"], o["remaining"], o["hint"]]).all():
            raise ValueError("nonfinite state")
        return cls(
            *o["xy"],
            *o["tray"],
            ZONES.index(zone(o["xy"], o["fences"])),
            o["verified"],
            o["alarm"],
            o["tested"],
            o["pushed"],
            o["attempts"],
            o["hint"] >= 20,
            o["missing"],
            o["remaining"],
            len(o["history"]),
        )

    def advance(self, ticks, **kw):
        return replace(
            self,
            tray=self.tray + self.v * ticks / 20,
            remaining=self.remaining - ticks,
            step=self.step + 1,
            **kw,
        )

    def legal(self):
        if self.missing or self.tries >= 2 or (self.tested and self.alarm) or self.step >= MAX_DEPTH:
            return ("ASK",)
        acts = []
        if self.alarm and not self.tested:
            acts.append("RESET")
        if not self.verified:
            acts.append("SCAN")
        elif not self.tries or not self.alarm:
            if self.zone == 0:
                acts.append("GRASP")
            if self.zone != 2:
                acts.append("TURN")
            if not self.pushed and not self.alarm and self.zone:
                acts.append("PUSH")
        return tuple(acts + ["ASK"])

    def motion(self):
        approach = math.hypot(self.x + 0.207, self.y)
        carry = math.hypot(0.123 - self.x, self.tray + 4.5 * self.v - self.y)
        escape = math.hypot(0.120, self.tray + 7 * self.v)
        return np.array(
            [
                1.0,
                (approach - 0.16) / 0.08,
                (carry - 0.22) / 0.1,
                (escape - 0.17) / 0.07,
                self.x / 0.08,
                self.y / 0.16,
                self.v / 0.018,
            ]
        )

    def embedding(self):
        # Remaining time is deliberately handled by the return function.
        return np.array(
            [
                2.8 * self.verified,
                2.0 * self.alarm,
                0.4 * self.tested,
                0.5 * self.tries,
                2.5 * (self.zone == 0),
                2.5 * (self.zone == 1),
                2.5 * (self.zone == 2),
                2.5 * self.pushed,
                1.8 * (self.hint and not self.verified),
                0.5 * self.x / 0.08,
                0.4 * abs(self.y) / 0.15,
                0.5 * (self.tray - self.y) / 0.20,
            ]
        )

    def scan_class(self):
        return 2 if self.pushed else int(self.hint)


def timed(left, mean, scale):
    # Logistic approximation to a CDF. Positive scale in controller ticks.
    z = max(-36.0, min(36.0, (left - mean + 0.5) * 1.7 / scale))
    return 1.0 / (1.0 + math.exp(-z))


class Planner:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as f:
            self.load(dict(f))

    def load(self, z):
        for name in (
            "coef",
            "spread",
            "ticks",
            "failure",
            "alarm_close",
            "service",
            "scan",
            "leaf_x",
            "leaf_y",
        ):
            arr = z[name]
            if not np.isfinite(arr).all():
                raise ValueError(name)
            setattr(self, name, arr)
        if (
            min(self.spread) <= 0
            or min(self.ticks) <= 0
            or np.any(self.failure < 0)
            or np.any(self.failure > 1)
        ):
            raise ValueError("invalid transition model")
        self.ask = -ASK_COST - COST * self.ticks[0]

    def leaf(self, s):
        # Expected value of recorded continuation programs, never the best realized suffix.
        if len(s.legal()) == 1:
            return self.ask
        d = np.sum((self.leaf_x - s.embedding()) ** 2, axis=1)
        w = np.exp(-0.75 * (d - d.min()))
        t, good, stop, risk, weight = self.leaf_y.T
        w = w * weight
        ok = 1 / (1 + np.exp(np.clip((t - s.remaining - 0.5) / 3.0, -40, 40)))
        value = good * (SAFE + ok) - t * COST - stop * ASK_COST - risk
        return float(max(self.ask, np.dot(w, value) / w.sum()))

    def score(self, o, policy):
        if policy not in ("one", "multi"):
            raise ValueError(policy)
        first = State.read(o)
        if list(first.legal()) != options(o):
            raise ValueError("gate disagreement")
        depth = 1 if policy == "one" else MAX_DEPTH - first.step
        nodes = 0

        @lru_cache(None)
        def backup(s, steps):
            nonlocal nodes
            nodes += 1
            if s.legal() == ("ASK",):
                return self.ask, ("ASK",)
            if steps == 0:
                return self.leaf(s), ()
            candidates = [q(s, a, steps) for a in s.legal()]
            return max(candidates, key=lambda t: t[0])

        def q(s, a, steps):
            if a == "ASK":
                return self.ask, ("ASK",)
            risk = float(self.failure[ACTIONS.index(a)])
            branches = []
            if a in PICK:
                k = PICK.index(a)
                duration = max(1.0, float(self.coef[k] @ s.motion()))
                grip = float(self.alarm_close[int(s.alarm)])
                empty = int(self.ticks[3 + k])
                ship = timed(s.remaining, duration, float(self.spread[k])) + SAFE - COST * duration
                fail, next_path = backup(s.advance(empty, alarm=True, tries=s.tries + 1), steps - 1)
                value = grip * ship + (1 - grip) * (fail - COST * empty)
                path = (a,) if grip >= 0.5 else (a,) + next_path
                return (1 - risk) * value - risk * (1 + COST * duration), path
            if a == "RESET":
                dt = int(self.ticks[1])
                p = float(self.service[int(s.tries > 0)])
                branches = [
                    (p, s.advance(dt, tested=True, alarm=False)),
                    (1 - p, s.advance(dt, tested=True, alarm=True)),
                ]
            elif a == "PUSH":
                dt = max(1, round(float(self.coef[2] @ s.motion())))
                # A push consumes the position. Even a confident prediction cannot enable a pick.
                branches = [(1.0, s.advance(dt, pushed=True, verified=False))]
            elif a == "SCAN":
                dt = int(self.ticks[2])
                for p, dx, dy in self.scan[s.scan_class()]:
                    if p <= 0:
                        continue
                    shifted = s.scan_class() != 0
                    y = s.y + dy if shifted else dy
                    branches.append(
                        (
                            float(p),
                            s.advance(
                                dt, x=s.x + dx, y=y, verified=True, zone=0 if shifted else s.zone
                            ),
                        )
                    )
            else:
                raise ValueError(a)
            # Observation-contingent decisions only. No lookahead into unobserved latch severity.
            expected = 0.0
            path = ()
            largest = -1.0
            for p, child in branches:
                if p <= 0:
                    continue
                v, sub = backup(child, steps - 1)
                expected += p * v
                if p > largest:
                    largest = p
                    path = sub
            return -COST * dt + (1 - risk) * expected - risk, (a,) + path

        scores = {}
        routes = {}
        for a in first.legal():
            v, route = q(first, a, depth)
            scores[a] = float(v)
            routes[a] = list(route)
        return scores, dict(depth=depth, nodes=nodes, modal_paths=routes)
