"""Metered micro-closure and observable action mask. No label lookup."""

import numpy as np
import shared_g as shared_g  # Load the frozen controller modules.
from memory_f import options, rule, zone, KEYS

CLOSE = 3
OPEN = 5
PULSE_TICKS = 1 + CLOSE + OPEN


def measurement(before, after, seed, n):
    noise = np.random.default_rng([7409, seed, n]).normal(0.0, 4.0)
    delta = float(1000 * (before - after) + noise)
    return dict(before=before, after=after, delta=delta, bin=int(delta >= 3) + int(delta >= 9))


def sanitize(o, signals):
    if set(o) != KEYS or not isinstance(signals, list) or len(signals) > 2:
        raise ValueError("unexpected sensor fields")
    if any(type(v) is not int or v not in (0, 1, 2) for v in signals):
        raise ValueError("invalid pulse")
    if o["history"].count("PULSE") != len(signals):
        raise ValueError("pulse history")
    # Finger width after reopening must not bypass the noisy sensor channel.
    return dict(o, hand=[])


def allowed(o, signals, policy):
    a = options(o)
    if (
        policy in ("active", "reflex", "forced")
        and "RESET" in a
        and not o["attempts"]
        and len(signals) < 2
        and not o["pushed"]
    ):
        a.insert(-1, "PULSE")
    return a


def program(o):
    return ("PULSE", "PULSE", "RESET", "ASK")[len(o["history"])]


def reflex(o, signals):
    a = allowed(o, signals, "reflex")
    if "PULSE" in a and not signals:
        return "PULSE" if o["remaining"] >= 154 else "ASK"
    if signals and signals[-1] == 2 and "RESET" in a:
        z = zone(o["xy"], o["fences"])
        if not o["verified"]:
            return "SCAN"
        if z != "corner":
            t = "GRASP" if z == "free" else "TURN"
            if t in a:
                return t if o["remaining"] >= (144 if z == "free" else 165) else "ASK"
    return rule(o)
