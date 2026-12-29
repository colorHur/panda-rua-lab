"""The old critic is evaluated only at the same regrasp gate as the new model."""

import numpy as np
from legacy_e import OldPlanner

from controls_e import allowed
from design_e import D
from horizon import Planner, State


def causal(o):
    if "REGRASP" not in allowed(o):
        raise ValueError("confirmed target and empty lift required")
    return State(*o["pick"], *o["tray"], o["attempts"], o["remaining"])


class Models:
    def __init__(self, path):
        self.old = OldPlanner(D / "reference/model.npz")
        with np.load(path, allow_pickle=False) as z:
            self.model = Planner(dict(z))

    def score(self, obs, policy):
        s = causal(obs)
        if policy == "strong":
            return {"REGRASP": 1.0, "ASK": 0.0}, {}
        if policy == "guard":
            return {"REGRASP": float(s.remaining - 138), "ASK": 0.0}, {}
        if policy == "legacy":
            # Lift only the old mask's cap. attempts was absent from the old features.
            return self.old.score(dict(obs, attempts=1)), {}
        return self.model.score(s, policy)
