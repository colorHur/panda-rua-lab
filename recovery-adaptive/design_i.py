"""Paired exogenous schedules. No module here is imported by the policy."""

from pathlib import Path
import numpy as np
from shared_i import D
from design_f import TRAIN, VAL, TEST, fixtures, save

ARMS = ("h", "fixed", "adaptive")
NOVEL = ("YRGB", "RBYG")
assert not (set(NOVEL) & set(TRAIN + VAL + TEST))


def profile(seed, condition):
    """Instrument parameters in physical time, independent of tool dispatches."""
    g = np.random.default_rng([7510, seed])
    sign = int(g.choice([-1, 1]))
    start = (
        sign * float(g.uniform(5, 10))
        if condition in ("drift", "reverse", "stable")
        else 0.0
    )
    # A change can occur before the first probe or while diagnosis is in progress.
    at = int(g.integers(1, 5) if g.random() < 0.75 else g.integers(6, 20))
    if condition == "reverse":
        target = -sign * float(g.uniform(5, 11))
        duration = 1
    elif condition == "drift":
        duration = int(g.integers(4, 16))
        target = float(np.clip(start + g.choice([-1, 1]) * g.uniform(5, 13), -16, 16))
    else:
        target, duration = start, 1
    # Additional slow drift on a subset, without changing the direction of a reversal.
    tail = (
        float(g.uniform(-4, 4))
        if condition in ("drift", "reverse") and g.random() < 0.5
        else 0.0
    )
    return dict(
        zero=[start] * 4,
        at=at,
        duration=duration,
        target_bias=target,
        tail_at=at + duration + int(g.integers(3, 14)),
        tail=tail,
    )


def evaluation():
    plans = []
    for i in range(8):
        rng = np.random.default_rng([7511, i])
        xs = -0.085 + rng.permutation([1, 1, -1, -1]) * rng.uniform(0.011, 0.016, 4)
        ys = np.array([0.162, 0.054, -0.054, -0.162]) + rng.uniform(-0.002, 0.002, 4)
        rack = np.c_[xs, ys].round(6).tolist()
        faults = list(rng.permutation(["brief"] * 3 + ["reset"] * 3 + ["hard"] * 2))
        faults += list(rng.permutation(["brief", "reset"])) + ["none", "none"]
        conditions = (
            list(rng.permutation(["drift", "reverse"]))
            + list(rng.permutation(["drift", "reverse"] * 3))
            + ["stable", "clean", "normal", "stockout"]
        )
        for j, (kind, limit) in enumerate(
            [
                (0, 198),
                (1, 216),
                (0, 187),
                (1, 231),
                (2, 380),
                (0, 209),
                (1, 203),
                (0, 221),
                (0, 202),
                (1, 221),
                (0, 256),
                (1, 229),
            ]
        ):
            seed = 11500000 + 100 * i + j
            g = np.random.default_rng([7512, seed])
            case = "hidden" if j in (0, 1, 4, 6) else str(g.choice(["hidden", "shift"]))
            if j >= 10:
                case = ("steady", "stockout")[j - 10]
            v = float(g.choice([-1, 1]) * g.uniform(0.014, 0.018))
            condition = str(conditions[j])
            plans.append(
                dict(
                    i=i,
                    j=j,
                    layout=NOVEL[i % 2],
                    split="test",
                    seed=seed,
                    rack=rack,
                    kind=kind,
                    fences=fixtures(rack, kind),
                    speed=v,
                    start=float(-np.sign(v) * g.uniform(0.16, 0.187)),
                    target=str(g.choice(["R", "G"])),
                    budget=int(limit + g.integers(-7, 8)),
                    door=case != "steady",
                    case=case,
                    latch=str(faults[j]),
                    condition=condition,
                    **profile(seed, condition),
                )
            )
    return plans


def assignments(stage):
    if stage not in ("eval", "stress"):
        raise ValueError("unknown stage")
    out = {}
    for r in evaluation():
        i, j = r["i"], r["j"]
        if stage == "stress" and j >= 2:
            continue
        rows = [(a, d) for a in ARMS for d in ([0] if stage == "eval" else [90, 260])]
        np.random.default_rng([7513, r["seed"]]).shuffle(rows)
        for arm, delay in rows:
            path = Path(f"w{(i + 2 * j) % 4}/{i}-{j}-{arm}-{delay}")
            out[path] = dict(
                r, arm=arm, policy="active", branch=None, delay=delay, mode="dynamic"
            )
    return out


if __name__ == "__main__":
    save(D / "test_plan.json", evaluation())
