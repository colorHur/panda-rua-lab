"""Robust variable-offset observation model with the 7G reward, skill mask and RTC."""

from functools import lru_cache
import numpy as np
from shared_h import D
from policy_g import Policy, HANDOFF, COST, SHIP, EMPTY, LATE, READY, STUCK
from plan_f import State, PICK, timed
from probe_g import sanitize, allowed, PULSE_TICKS
from belief_g import after_empty, update
from sensor_h import conditionals, load_fit


@lru_cache(maxsize=1)
def baseline():
    return Policy()


def controller(arm, cal):
    if arm in ("raw", "mean"):
        return baseline()
    if arm != "robust":
        raise ValueError("unknown arm")
    return Joint(cal, baseline().legacy)


class Joint:
    def __init__(self, cal, legacy):
        fit = load_fit()
        self.legacy = legacy
        self.prior = tuple(fit["prior"].tolist())
        first, conditional = conditionals(
            np.asarray(cal["weights"]), cal["estimate"], fit["mu"], fit["spread"]
        )
        self.first = first.tolist()
        self.second = conditional.tolist()
        # If the first pulse is used without reading, marginalize its possible outcomes.
        self.unread_second = np.einsum("ky,ykz->kz", first, conditional).tolist()

    def emission(self, history):
        if not history:
            return self.first
        if len(history) != 1:
            raise ValueError("pulse limit")
        return self.unread_second if history[0] is None else self.second[history[0]]

    def infer(self, s, signals):
        if not s.alarm:
            return READY
        if s.tested:
            return STUCK
        b = self.prior
        for j, y in enumerate(signals):
            b = update(b, self.emission(signals[:j]), y)
        return after_empty(b, float(self.legacy.alarm_close[0])) if s.tries else b

    def score(self, o, signals, policy):
        o = sanitize(o, signals)
        if policy != "active":
            raise ValueError("expected active planning")
        legacy = self.legacy
        first = State.read(o)
        belief = self.infer(first, signals)
        close = float(legacy.alarm_close[0])
        ask = -HANDOFF - COST * int(legacy.ticks[0])
        nodes = 0

        def legal(s, receipts):
            actions = list(s.legal())
            if (
                "RESET" in actions
                and not s.tries
                and len(receipts) < 2
                and not s.pushed
            ):
                actions.insert(-1, "PULSE")
            return actions

        @lru_cache(None)
        def value(s, b, receipts):
            nonlocal nodes
            nodes += 1
            actions = legal(s, receipts)
            if len(actions) == 1:
                return ask
            return max(q(s, b, receipts, a) for a in actions)

        def q(s, b, receipts, a):
            if a == "ASK":
                return ask
            if a == "PULSE":
                # Maximize *after* a possible observation, not after a hidden mode is revealed.
                ns = s.advance(PULSE_TICKS)
                table = self.emission(receipts)
                mean = 0.0
                for y in range(3):
                    p = sum(b[k] * table[k][y] for k in range(3))
                    mean += p * value(ns, update(b, table, y), receipts + (y,))
                return mean - COST * PULSE_TICKS
            if a in PICK:
                j = PICK.index(a)
                dt = max(1.0, float(legacy.coef[j] @ s.motion()))
                ok = timed(s.remaining, dt, float(legacy.spread[j]))
                t = int(legacy.ticks[3 + j])
                p = b[0] * close
                fail = s.advance(t, alarm=True, tries=s.tries + 1)
                # Empty sets the hardware alarm even if the obstruction is not permanent.
                cont = value(fail, after_empty(b, close), receipts)
                return p * (SHIP + ok - LATE * (1 - ok) - COST * dt) + (1 - p) * (
                    cont - COST * t - EMPTY
                )
            if a == "RESET":
                t = int(legacy.ticks[1])
                good = s.advance(t, tested=True, alarm=False)
                # A failed service is an interlock. The only admissible successor is ASK.
                return (
                    -COST * t + (1 - b[2]) * value(good, READY, receipts) + b[2] * ask
                )
            if a == "PUSH":
                t = max(1, round(float(legacy.coef[2] @ s.motion())))
                child = s.advance(t, pushed=True, verified=False)
                return -COST * t + value(child, b, receipts)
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
                    mean += float(p) * value(child, b, receipts)
                return -COST * t + mean
            raise ValueError("unknown action")

        receipts = tuple(signals)
        actions = legal(first, receipts)
        if actions != allowed(o, signals, policy):
            raise ValueError("mask mismatch")
        scores = {a: float(q(first, belief, receipts, a)) for a in actions}
        info = {}
        if "PULSE" in actions:
            other = max(v for k, v in scores.items() if k != "PULSE")
            # Counterfactual: spend exactly as long and use up a pulse, discard its evidence.
            blank = (
                value(first.advance(PULSE_TICKS), belief, receipts + (None,))
                - COST * PULSE_TICKS
            )
            info = dict(
                best_without_current_pulse=other,
                unread=float(blank),
                information_gain=float(scores["PULSE"] - blank),
                net=float(scores["PULSE"] - other),
            )
        return scores, dict(belief=list(belief), nodes=nodes, voi=info)
