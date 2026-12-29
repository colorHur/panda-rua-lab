"""Exclusive source groups. Geometry, faults and disturbance RNG stay outside the policy."""

import sys
from pathlib import Path
import json
import numpy as np

D = Path(__file__).resolve().parent
TRAIN = "BRGY BRYG BYGR GBYR GRBY GYRB RGBY RYBG RYGB YBGR YGBR YRBG".split()
VAL = "RGYB RBGY YGRB YBRG".split()
TEST = "GRYB GBRY GYBR BGRY BGYR BYRG".split()
POLICIES = ("rule", "one", "multi")
BRANCHES = ("stop", "care", "alternate")


def rack(split, i):
    rng = np.random.default_rng([772781, i, int(split == "test")])
    sign = np.array([1, -1, 1, -1]) * (-1 if i % 2 else 1)
    if split == "test":
        xs = -0.085 + sign * rng.uniform(0.012, 0.016, 4)
        ys = np.array([0.167, 0.055, -0.055, -0.167])
    else:
        xs = rng.uniform(-0.093, -0.077, 4)
        ys = np.array([0.156, 0.052, -0.052, -0.156])
    return np.c_[xs, ys + rng.uniform(-0.001, 0.001, 4)].round(6).tolist()


def fixtures(rack, kind):
    out = []
    for x, y in rack:
        if kind:
            out.append([x - 0.028, x + 0.018, y + 0.034, y + 0.041])
        if kind == 2:
            out.append([x - 0.068, x - 0.059, y - 0.027, y + 0.027])
    return np.array(out).round(6).tolist()


def source(split, i, j, layout, kind, case, latch, budget):
    seed = {"dev": 8209000, "train": 8210000, "val": 8220000, "test": 8230000}[split] + 100 * i + j
    g = np.random.default_rng([849170, seed])
    xyz = rack(split, i)
    speed = int(g.choice([-1, 1])) * float(g.uniform(0.014, 0.018))
    return dict(
        split=split,
        i=i,
        j=j,
        layout=layout,
        rack=xyz,
        fences=fixtures(xyz, kind),
        kind=kind,
        seed=seed,
        target=str(g.choice(["R", "G"])),
        speed=speed,
        start=float(-np.sign(speed) * g.uniform(0.16, 0.188)),
        budget=int(budget),
        case=case,
        latch=latch,
        door=bool(case != "steady" or (j != 6 and g.random() < 0.25)),
    )


def bank():
    rows = []
    for i, layout in enumerate(TRAIN + VAL):
        for j in range(5):
            kind = [0, 1, 2, 1, 2][j]
            case = ["steady", "hidden", "shift"][(i // 3 + j) % 3] if j != 2 else "hidden"
            latch = [
                ["brief", "reset", "none"],
                ["brief", "reset", "none"],
                ["reset", "none", "brief"],
                ["reset", "brief", "hard"],
                ["hard", "reset", "none"],
            ][j][(i + j // 2) % 3]
            rows.append(source("train" if i < 12 else "val", i, j, layout, kind, case, latch, 420))
    return rows


def evaluation():
    rows = []
    for i, layout in enumerate(TEST):
        g = np.random.default_rng([833131, i])
        # Randomized conditional strata, held fixed across all policy and scheduler arms.
        for j, (kind, base) in enumerate(
            [(2, 345), (1, 217), (0, 192), (1, 250), (2, 324), (2, 369), (0, 245), (1, 235)]
        ):
            case = (
                str(g.choice(["hidden", "steady"]))
                if j in (0, 4)
                else str(g.choice(["hidden", "shift"]))
            )
            if j == 5:
                case = "hidden"
            latch = str(g.choice(["brief", "reset", "reset", "hard"])) if j < 6 else "none"
            if j == 6:
                case = "steady"
            if j == 7:
                case = "stockout"
            rows.append(
                source("test", i, j, layout, kind, case, latch, base + int(g.integers(-11, 12)))
            )
    return rows


def arms(r, stage):
    if stage == "bank":
        a = [("forced", b, 0) for b in BRANCHES]
    elif stage == "stress":
        a = [("multi", None, d) for d in (90, 260)] if r["j"] < 2 else []
    else:
        a = [(p, None, 0) for p in POLICIES]
    np.random.default_rng([861111, r["seed"]]).shuffle(a)
    return a


def key(r, stage, p, b, delay):
    return f"{r['i']}-{r['j']}-{b or p}" + (f"-{delay}" if stage == "stress" else "")


def save(fn, data):
    with Path(fn).open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    if sys.argv[1] == "bank":
        save(D / "bank_plan.json", bank())
    elif sys.argv[1] == "eval":
        assert (D / "fit1/model.npz").exists()
        save(D / "test_plan.json", evaluation())
