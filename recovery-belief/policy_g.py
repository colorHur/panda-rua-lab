"""Online belief-space search over diagnostic and recovery skills."""

from functools import lru_cache
import numpy as np
from shared_g import D
from plan_f import Planner, State, PICK, timed
from probe_g import allowed, sanitize, PULSE_TICKS
from belief_g import posterior, after_empty, update

# More weight on deadline completion than in 7F. The blind arm uses exactly the same objective.
COST = 0.001
EMPTY = 0.16
HANDOFF = 0.18
SHIP = 0.08
LATE = 0.36
READY = (1.0, 0.0, 0.0)
STUCK = (0.0, 0.0, 1.0)


class Policy:
    def __init__(self):
        self.legacy = Planner(D / "legacy/model.npz")
        with np.load(D / "fit1/model.npz", allow_pickle=False) as z:
            self.install(z["prior"], z["table"])

    def install(self, prior, table):
        if (
            prior.shape != (3,)
            or table.shape != (2, 3, 3)
            or not np.array_equal(table[:, 1], table[:, 2])
        ):
            raise ValueError("invalid observation model")
        for a in (prior, table):
            if not (np.isfinite(a).all() and np.min(a) > 0 and np.allclose(a.sum(-1), 1.0)):
                raise ValueError("incorrect probability mass")
        self.prior = tuple(prior.tolist())
        self.table = table.tolist()

    def infer(self, s, signals):
        if not s.alarm:
            return READY
        if s.tested:
            return STUCK
        b = posterior(self.prior, self.table, signals)
        return after_empty(b, float(self.legacy.alarm_close[0])) if s.tries else b

    def score(self, o, signals, policy):
        o = sanitize(o, signals)
        if policy == "multi":
            if signals:
                raise ValueError("unexpected pulse in 7F")
            return self.legacy.score(o, "multi")
        if policy not in ("active", "blind") or (policy == "blind" and signals):
            raise ValueError("unsupported policy or history")
        active = policy == "active"
        legacy = self.legacy
        first = State.read(o)
        belief = self.infer(first, signals)
        close = float(legacy.alarm_close[0])
        ask = -HANDOFF - COST * int(legacy.ticks[0])
        nodes = 0

        def legal(s, n):
            actions = list(s.legal())
            if active and "RESET" in actions and not s.tries and n < 2 and not s.pushed:
                actions.insert(-1, "PULSE")
            return actions

        @lru_cache(None)
        def value(s, b, n):
            nonlocal nodes
            nodes += 1
            actions = legal(s, n)
            if len(actions) == 1:
                return ask
            return max(q(s, b, n, a) for a in actions)

        def q(s, b, n, a):
            if a == "ASK":
                return ask
            if a == "PULSE":
                # Maximize *after* a possible observation, not after a hidden mode is revealed.
                ns = s.advance(PULSE_TICKS)
                table = self.table[n]
                mean = 0.0
                for y in range(3):
                    p = sum(b[k] * table[k][y] for k in range(3))
                    mean += p * value(ns, update(b, table, y), n + 1)
                return mean - COST * PULSE_TICKS
            if a in PICK:
                j = PICK.index(a)
                dt = max(1.0, float(legacy.coef[j] @ s.motion()))
                ok = timed(s.remaining, dt, float(legacy.spread[j]))
                t = int(legacy.ticks[3 + j])
                p = b[0] * close
                fail = s.advance(t, alarm=True, tries=s.tries + 1)
                # Empty sets the hardware alarm even if the obstruction is not permanent.
                cont = value(fail, after_empty(b, close), n)
                return p * (SHIP + ok - LATE * (1 - ok) - COST * dt) + (1 - p) * (
                    cont - COST * t - EMPTY
                )
            if a == "RESET":
                t = int(legacy.ticks[1])
                good = s.advance(t, tested=True, alarm=False)
                # A failed service is an interlock. The only admissible successor is ASK.
                return -COST * t + (1 - b[2]) * value(good, READY, n) + b[2] * ask
            if a == "PUSH":
                t = max(1, round(float(legacy.coef[2] @ s.motion())))
                child = s.advance(t, pushed=True, verified=False)
                return -COST * t + value(child, b, n)
            if a == "SCAN":
                t = int(legacy.ticks[2])
                mean = 0.0
                for p, dx, dy in legacy.scan[s.scan_class()]:
                    if not p:
                        continue
                    shifted = s.scan_class() != 0
                    child = s.advance(
                        t,
                        x=s.x + float(dx),
                        y=float(dy) + (s.y if shifted else 0.0),
                        verified=True,
                        zone=0 if shifted else s.zone,
                    )
                    mean += float(p) * value(child, b, n)
                return -COST * t + mean
            raise ValueError("unknown action")

        n = len(signals)
        actions = legal(first, n)
        if actions != allowed(o, signals, policy):
            raise ValueError("mask mismatch")
        scores = {a: float(q(first, belief, n, a)) for a in actions}
        info = {}
        if "PULSE" in actions:
            other = max(v for k, v in scores.items() if k != "PULSE")
            # Counterfactual: spend exactly as long and use up a pulse, discard its evidence.
            blank = value(first.advance(PULSE_TICKS), belief, n + 1) - COST * PULSE_TICKS
            info = dict(
                best_without_current_pulse=other,
                unread=float(blank),
                information_gain=float(scores["PULSE"] - blank),
                net=float(scores["PULSE"] - other),
            )
        return scores, dict(belief=list(belief), nodes=nodes, voi=info)
