"""7G protocol. Experimental conditions are never passed to decision functions."""

import sys
import numpy as np
from shared_g import D
from design_f import TRAIN, VAL, TEST, fixtures, save

POLICIES = ("rule", "multi", "reflex", "blind", "active")
LEVELS = ("brief", "reset", "hard")


def rack(test, i):
    rng = np.random.default_rng([112018, i, int(test)])
    if test:
        x = -0.085 + rng.permutation([1, -1, 1, -1]) * rng.uniform(0.011, 0.016, 4)
        y = np.array([0.164, 0.054, -0.054, -0.164]) + rng.uniform(-0.002, 0.002, 4)
    else:
        x = rng.uniform(-0.093, -0.077, 4)
        y = np.array([0.155, 0.052, -0.052, -0.155]) + rng.uniform(-0.001, 0.001, 4)
    return np.c_[x, y].round(6).tolist()


def schedule(test):
    rows = []
    for i, layout in enumerate(TEST if test else TRAIN + VAL):
        split = "test" if test else ("train" if i < len(TRAIN) else "val")
        xyz = rack(test, i)
        # Same hidden mode frequencies in every block. No budget assigned by fault severity.
        g = np.random.default_rng([102077, i, int(test)])
        faults = g.permutation(["brief"] * 3 + ["reset"] * 3 + ["hard"] * 2)
        for j in range(10 if test else 8):
            seed = {"train": 9310000, "val": 9320000, "test": 9330000}[split] + 100 * i + j
            rng = np.random.default_rng([910071, seed])
            kind, limit = [
                (0, 194),
                (1, 210),
                (0, 215),
                (1, 230),
                (2, 350),
                (2, 378),
                (1, 201),
                (0, 190),
                (0, 255),
                (1, 220),
            ][j]
            case = "hidden" if j in (0, 1, 4, 5, 7) else str(rng.choice(["hidden", "shift"]))
            if j >= 8:
                case = ["steady", "stockout"][j - 8]
            v = float(rng.choice([-1, 1]) * rng.uniform(0.014, 0.018))
            rows.append(
                dict(
                    i=i,
                    j=j,
                    layout=layout,
                    split=split,
                    seed=seed,
                    rack=xyz,
                    kind=kind,
                    fences=fixtures(xyz, kind),
                    speed=v,
                    start=float(-np.sign(v) * rng.uniform(0.16, 0.188)),
                    target=str(rng.choice(["R", "G"])),
                    budget=int(limit + rng.integers(-8, 9)) if test else 440,
                    door=case != "steady",
                    case=case,
                    latch=str(faults[j]) if j < 8 else "none",
                )
            )
    return rows


def bank():
    return schedule(False)


def evaluation():
    return schedule(True)


def arms(r, stage):
    if stage == "bank":
        return [("forced", "sample", 0)]
    if stage == "eval":
        a = [(p, None, 0) for p in POLICIES]
    elif stage == "stress":
        a = [("active", None, d) for d in (90, 260)] if r["j"] < 2 else []
    else:
        raise ValueError(stage)
    np.random.default_rng([911100, r["seed"]]).shuffle(a)
    return a


def key(r, stage, p, b, delay):
    return f"{r['i']}-{r['j']}-{b or p}" + (f"-{delay}" if stage == "stress" else "")


if __name__ == "__main__":
    if sys.argv[1] == "bank":
        save(D / "bank_plan.json", bank())
    elif sys.argv[1] == "eval":
        if not (D / "fit1/model.npz").exists():
            raise ValueError("fit first")
        save(D / "test_plan.json", evaluation())
