"""Prospective 7E RUA regrasp experiment. Only the simulator receives the fault fields."""

import json
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent
TRAIN = "BRGY BRYG BYGR GBYR GRBY GYRB RGBY RYBG RYGB YBGR YGBR YRBG".split()
VAL = "RGYB RBGY YGRB YBRG".split()
TEST = "GRYB GBRY GYBR BGRY BGYR BYRG".split()
POLICIES = ("strong", "guard", "legacy", "point", "one", "plan")


def rack(split, i):
    g = np.random.default_rng([181397, i, int(split == "test")])
    if split == "test":
        signs = np.array(
            [
                [1, -1, 1, -1],
                [-1, 1, -1, 1],
                [1, 1, -1, -1],
                [-1, -1, 1, 1],
                [1, -1, -1, 1],
                [-1, 1, 1, -1],
            ]
        )[i]
        x = -0.054 + signs * g.uniform(0.018, 0.026, 4)
        y = np.array([0.154, 0.047, -0.047, -0.154])
    else:
        x = -0.054 + g.uniform(-0.013, 0.013, 4)
        y = np.array([0.143, 0.048, -0.048, -0.143])
    return np.c_[x, y + g.uniform(-0.002, 0.002, 4)].round(6).tolist()


def base(split, i, j, layout):
    seed = {"train": 7214000, "val": 7224000, "test": 7234000}[split] + 100 * i + j
    g = np.random.default_rng([812710, seed])
    speed = float(g.uniform(0.015, 0.021)) * int(g.choice([-1, 1]))
    case = ["steady", "hidden", "shift"][(i + j) % 3]
    return dict(
        split=split,
        i=i,
        j=j,
        layout=layout,
        rack=rack(split, i),
        seed=seed,
        target=str(g.choice(["R", "G"])),
        speed=speed,
        start=float(-np.sign(speed) * g.uniform(0.158, 0.18)),
        closed=True,
        case=case,
        event=bool(g.random() < (0.70 if case == "hidden" else 0.25)),
        scope="local" if g.random() < 0.4 else "global",
        depth=0,
    ), g


def bank():
    rows = []
    for i, layout in enumerate(TRAIN + VAL):
        severity = np.random.default_rng([873811, i]).permutation([1, 1, 2, 2, 3])
        for j, jam in enumerate(severity):
            r, g = base("train" if i < 12 else "val", i, j, layout)
            r.update(budget=330, jam=int(jam), duration=int(g.integers(0, 10)))
            rows.append(r)
    return rows


def interventions(r):
    return ["A", "R"] + (["RA"] if r["jam"] >= 2 else [])


def evaluation():
    rows = []
    for i, layout in enumerate(TEST):
        # Crossed, independently permuted schedules. No response-dependent selection.
        g0 = np.random.default_rng([917732, i])
        jams = g0.permutation([1, 1, 1, 2, 2, 3])
        windows = g0.permutation([218, 232, 244, 277, 291, 310])
        occlusion = g0.permutation([0, 2, 4, 6, 8, 12])
        for j in range(9):
            r, g = base("test", i, j, layout)
            if j < 6:
                r.update(
                    jam=int(jams[j]),
                    budget=int(windows[j] + g.integers(-6, 7)),
                    duration=int(occlusion[j] + g.integers(0, 3)),
                )
            else:
                r.update(
                    jam=0,
                    budget=225,
                    closed=j != 8,
                    duration=int(g.integers(2, 29)) if j == 6 else 0,
                )
                if j >= 7:
                    r.update(case="stockout" if j == 7 else "steady", event=False)
            rows.append(r)
    return rows


def arms(r):
    a = [(pol, "dynamic", 0) for pol in POLICIES]
    np.random.default_rng([319755, r["i"], r["j"]]).shuffle(a)
    return a


def save(p, x):
    with p.open("x") as f:
        json.dump(x, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    import sys

    if sys.argv[1] == "bank":
        save(D / "bank_plan.json", bank())
    elif sys.argv[1] == "eval":
        assert (D / "fit1/model.npz").exists()
        save(D / "test_plan.json", evaluation())
