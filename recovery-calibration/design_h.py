"""Unseen physical fixtures, paired corruption challenges and frozen evaluation schedule."""

from pathlib import Path
import numpy as np

from shared_h import D
from design_f import TEST, fixtures, save


def evaluation():
    rows = []
    for i, layout in enumerate(TEST):
        g = np.random.default_rng([141998, i])
        x = -0.085 + g.permutation([-1, 1, -1, 1]) * g.uniform(0.010, 0.017, 4)
        y = np.array([0.163, 0.054, -0.054, -0.163]) + g.uniform(-0.002, 0.002, 4)
        rack = np.c_[x, y].round(6).tolist()
        # Independently permuted per rack, with a balanced 16 orders per corruption.
        fault = g.permutation(["brief"] * 3 + ["reset"] * 3 + ["hard"] * 2)
        types = g.permutation(
            [("minus", "plus", "spike")[(8 * i + j) % 3] for j in range(8)]
        )
        for j, (kind, limit) in enumerate(
            [
                (0, 195),
                (1, 213),
                (0, 189),
                (1, 227),
                (2, 378),
                (0, 225),
                (1, 206),
                (0, 185),
                (0, 255),
                (1, 220),
            ]
        ):
            seed = 10410000 + 100 * i + j
            rng = np.random.default_rng([13321, seed])
            mode = str(types[j]) if j < 8 else ("normal" if j == 8 else "stockout")
            latch = str(fault[j]) if j < 8 else "none"
            # Use separate streams for instrumentation, pose, pulse and reference noise.
            q = np.random.default_rng([62112, seed])
            b = {
                "minus": -8.0,
                "plus": 8.0,
                "spike": float(q.choice([-1, 1]) * q.uniform(4, 9)),
                "normal": 0.0,
                "stockout": 0.0,
            }[mode]
            zero = [b] * 4
            if mode == "spike":
                zero[int(q.integers(4))] += float(q.choice([-1, 1]) * 24)
            case = (
                ("hidden" if j != 5 else str(rng.choice(["shift", "hidden"])))
                if j < 8
                else ("steady" if j == 8 else "stockout")
            )
            v = float(rng.choice([-1, 1]) * rng.uniform(0.014, 0.018))
            rows.append(
                dict(
                    i=i,
                    j=j,
                    layout=layout,
                    split="test",
                    seed=seed,
                    rack=rack,
                    kind=kind,
                    fences=fixtures(rack, kind),
                    speed=v,
                    start=float(-np.sign(v) * rng.uniform(0.160, 0.187)),
                    target=str(rng.choice(["R", "G"])),
                    budget=int(limit + rng.integers(-6, 7)),
                    door=case != "steady",
                    case=case,
                    latch=latch,
                    condition=mode,
                    offsets=[b, b],
                    zero=zero,
                )
            )
    return rows


def assignments(stage):
    if stage not in ("eval", "stress"):
        raise ValueError(stage)
    out = {}
    for row in evaluation():
        i, j = row["i"], row["j"]
        w = (i + 2 * j) % 4
        if stage == "stress":
            todo = [(row, "robust", d) for d in (90, 260)] if j < 2 else []
        elif j >= 8:
            todo = [(row, a, 0) for a in ("raw", "robust")]
        else:
            clean = dict(row, condition="clean", offsets=[0.0, 0.0], zero=[0.0] * 4)
            todo = [(row, a, 0) for a in ("raw", "mean", "robust")] + [
                (clean, a, 0) for a in ("raw", "robust")
            ]
        np.random.default_rng([62113, row["seed"]]).shuffle(todo)
        for spec, arm, delay in todo:
            path = Path(f"w{w}/{i}-{j}-{spec['condition']}-{arm}-{delay}")
            if path in out:
                raise ValueError("collision")
            out[path] = dict(
                spec, arm=arm, delay=delay, mode="dynamic", branch=None, policy="active"
            )
    return out


if __name__ == "__main__":
    save(D / "test_plan.json", evaluation())
