"""Active diagnostics. Only visible receipts and a redacted RUA memory enter this module."""

from copy import copy
import numpy as np
from shared_i import D
from gate_i import features, adoption, predict, estimate, load_gate
from policy_h import controller
from sensor_h import calibrate
from probe_g import sanitize, allowed
from memory_f import rule, zone

PRICE = 0.035


def category(value):
    return int(value >= 3) + int(value >= 9)


class Agent:
    def __init__(self, arm, refs):
        if arm not in ("h", "fixed", "adaptive"):
            raise ValueError("arm")
        self.arm = arm
        self.cal = calibrate("robust", refs)
        self.model = controller("robust", self.cal)
        if arm == "adaptive":
            load_gate()
        self.signals = []
        self.latest = None

    def snapshot(self):
        # No object shared with an outstanding worker is changed in place.
        return copy(self)

    def receive(self, raw, witness):
        n = len(self.signals)
        x = features(self.cal["estimate"], self.cal["sd"], raw, witness, n)
        self.latest = (raw, x)
        self.signals = [*self.signals, category(raw - self.cal["estimate"])]

    def revise(self, refs):
        if self.arm == "h" or self.latest is None:
            raise ValueError("no outstanding probe")
        raw, x = self.latest
        candidate = estimate(refs)
        score = (
            None
            if self.arm == "fixed"
            else predict(
                "adopt", adoption(x, refs, candidate["estimate"], candidate["sd"])
            )
        )
        applied = score is None or score > 0.0
        if applied:
            updated = controller("robust", candidate)
            if len(self.signals) == 2:
                # The first receipt belongs to the old calibration epoch. Do not rewrite it.
                updated.first = self.model.first
                updated.second = [updated.unread_second] * 3
            self.model = updated
            self.cal = candidate
            self.signals = [*self.signals[:-1], category(raw - self.cal["estimate"])]
        self.latest = None
        return dict(
            refs=list(refs),
            candidate=candidate["estimate"],
            candidate_sd=candidate["sd"],
            score=score,
            applied=applied,
            estimate=self.cal["estimate"],
            bin=self.signals[-1],
        )

    def proposal(self, obs):
        public = sanitize(obs, self.signals)
        actions = allowed(public, self.signals, "active")
        if len(actions) == 1:
            return rule(public), actions, {}, {}
        values, detail = self.model.score(public, self.signals, "active")
        if set(values) != set(actions):
            raise ValueError("mask mismatch")
        reply = max(values, key=values.get)
        # One opportunity per just-completed pulse. RECHECK consumes a tool slot and time.
        if self.arm != "h" and public["history"][-1:] == ["PULSE"]:
            actions.insert(-1, "RECHECK")
            if not self.latest:
                raise ValueError("missing probe")
            gain = None if self.arm == "fixed" else predict("measure", self.latest[1])
            floor = (
                154
                if not public["verified"]
                else {"free": 144, "rail": 165, "corner": 273}[
                    zone(public["xy"], public["fences"])
                ]
            )
            slack = public["remaining"] - floor
            cost = PRICE + 0.12 * max(0.0, min(1.0, (30 - slack) / 30))
            take = self.arm == "fixed" or (slack >= 12 and gain > cost)
            detail["gate"] = dict(
                gain=gain, cost=cost, slack=slack, take=take, base=reply
            )
            if take:
                reply = "RECHECK"
        return reply, actions, values, detail
