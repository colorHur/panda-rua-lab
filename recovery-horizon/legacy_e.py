"""Reproduce only the frozen reference's regrasp head, from 12 regenerated 7D branches.

No 7E observation is used for this fit. The 7D regularizer was fixed on its own
validation split. This is not training the entire previous tool-selection policy.
"""

import json

import numpy as np

from controls_e import allowed, goal, next_view
from design_e import TRAIN, D

GRID = np.arange(72, 249, 4)


def old_task(i):
    # 7D j=3 had no wrist obstruction. Advance its original RNG in the same order.
    rng = np.random.default_rng([971551, 0, i])
    x = -0.054 + rng.uniform(-0.012, 0.012, 4)
    y = np.array([0.15, 0.05, -0.05, -0.15]) + rng.uniform(-0.006, 0.006, 4)
    seed = 971003 + i * 20
    rng = np.random.default_rng([967712, seed])
    speed = float(rng.uniform(0.015, 0.021)) * int(rng.choice([-1, 1]))
    target = str(rng.choice(["R", "G"]))
    start = float(-np.sign(speed) * rng.uniform(0.158, 0.18))
    rng.integers(1, 7)
    rng.integers(7, 29)
    rng.integers(1, 30)
    case = ["steady", "hidden", "shift"][i % 3]
    return dict(
        i=i,
        j=3,
        split="train",
        layout=TRAIN[i],
        rack=np.c_[x, y].round(6).tolist(),
        seed=seed,
        target=target,
        speed=speed,
        start=start,
        closed=True,
        case=case,
        event=bool(rng.random() < (0.70 if case == "hidden" else 0.25)),
        budget=260,
        duration=0,
        scope="local" if rng.random() < 0.4 else "global",
        jam=1 + int(i % 5 == 2),
        depth=0,
    )


def context(o):
    allowed(o)  # also enforces the strict property whitelist
    if o["stage"] == "start":
        raise ValueError("the first framing is shared")
    pts = np.asarray(o["points"])
    hand = np.asarray(o["hand"])
    nxt = next_view(o)
    distance = np.linalg.norm(goal(o, nxt) - hand) if nxt else 0.0
    center = np.asarray(o["pick"]) if o["pick"] is not None else pts.mean(axis=0)
    tray, v = o["tray"]
    bias = float(o["event"] and o["shift"] < 14)
    local = "FAR" if bias else "NEAR"
    mismatch = float(o["view"] in ("NEAR", "FAR") and o["view"] != local)
    x = np.array(
        [
            1.0,
            float(o["view"] == "WIDE"),
            float(o["shift"] >= 14),
            bias,
            float(o["stage"] == "miss"),
            min(o["first_age"], 30) / 15.0,
            min(o["tries"] - 1, 3) / 3.0,
            distance / 0.23,
            np.linalg.norm(pts[0] - pts[-1]) / 0.25 - 0.7,
            abs(center[1]) / 0.15,
            (np.linalg.norm(center - [0.123, tray + v * 5.0]) - 0.22) / 0.10,
            mismatch,
            (hand[2] - 0.95) * 10,
            abs(hand[1]) * 7,
            float(nxt is None),
        ]
    )
    if not np.isfinite(x).all():
        raise ValueError("nonfinite spatial state")
    return x


def probability(z):
    return 1 / (1 + np.exp(-np.clip(z, -45, 45)))


def logistic(X, y, alpha):
    # Equal weight per physical intervention. CDF thresholds are not extra samples.
    n = X.shape[1]
    P = np.diag([0.001] + [alpha] * (n - 2) + [alpha * 0.10])
    w = np.zeros(n)
    for _ in range(60):
        p = probability(X @ w)
        g = (X.T @ (p - y)) / len(GRID) + P @ w
        H = (X.T * (p * (1 - p))) @ X / len(GRID) + P
        if np.max(np.abs(g)) < 1.0e-10:
            break
        d = np.linalg.solve(H, g)
        w -= d / max(1.0, np.max(abs(X @ d)) / 4)
    if np.max(np.abs(g)) > 1e-7 or w[-1] <= 0:
        raise ValueError("CDF fit failed")
    return w


def fit_reference(rows):
    if len(rows) != 12 or len({r["seed"] for r in rows}) != 12:
        raise ValueError("expected the 12 distinct reference tasks")
    inputs, outcome, duration, cost = [], [], [], []
    for i, r in enumerate(rows):
        if any(r[k] != v for k, v in old_task(i).items()):
            raise ValueError("wrong reference split or configuration")
        e = next(e for e in r["events"] if e["obs"]["stage"] == "empty")
        if e["chosen"] != "REGRASP" or any(t["ticks"] != 1 or t["fallback"] for t in r["events"]):
            raise ValueError("unexpected reference branch")
        inputs.append(context(e["obs"]))
        left = r["ticks"] - e["start"]
        unsafe = any(r[k] for k in ("wrong", "wrong_pick", "drop", "contact"))
        good = r["delivered"] and not unsafe
        duration.append(left)
        outcome.append(good)
        cost.append(0.08 * good - 0.002 * left - 0.12 * (r["action"] == "REQUEST") - float(unsafe))
    x = np.array(inputs)
    targets = np.asarray(outcome)[:, None] & (np.asarray(duration)[:, None] <= GRID)
    expanded = np.c_[np.repeat(x, len(GRID), axis=0), np.tile((GRID - 160) / 30.0, len(x))]
    penalty = np.eye(x.shape[1]) * 0.03
    penalty[0, 0] = 0.001
    return dict(
        cdf=logistic(expanded, targets.ravel().astype(float), 0.03),
        cost=np.linalg.solve(x.T @ x + penalty, x.T @ np.asarray(cost)),
    )


class OldPlanner:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as model:
            self.cdf = model["cdf"]
            self.cost = model["cost"]

    def score(self, obs):
        x = context(obs)
        logit = x @ self.cdf[:-1] + (obs["remaining"] - 160) / 30.0 * self.cdf[-1]
        return {
            "REGRASP": float(probability(logit) + np.clip(x @ self.cost, -1.6, 0.0)),
            "ASK": -0.12 - 0.002,
        }  # 7D handoff always consumed one tick


def regenerate():
    from bridge_e import Bench
    from engine_e import episode

    dest = D / "reference"
    dest.mkdir()
    rows = []
    for i in range(12):
        cfg = old_task(i)
        c = Bench(cfg["rack"])
        try:
            # Match the one-retry cap used for generating the original labels.
            b = "R" if cfg["jam"] == 1 else "RA"
            episode(c, cfg, "forced", dest / str(i), branch=b, mode="static")
        finally:
            c.close()
        rows.append(json.loads((dest / str(i) / "result.json").read_text()))
    np.savez(dest / "model.npz", **fit_reference(rows))


if __name__ == "__main__":
    regenerate()
