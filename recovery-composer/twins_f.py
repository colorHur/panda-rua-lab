"""Additional paired ambiguity test. The latch switches only after identical diagnostic prefixes."""

import json
import os
import sys
import time
import numpy as np
from design_f import D, TEST, POLICIES, fixtures, save


def cases():
    rows = []
    for i, layout in enumerate(TEST):
        g = np.random.default_rng([962730, i])
        x = -0.085 + g.permutation([-1, -1, 1, 1]) * g.uniform(0.012, 0.017, 4)
        y = np.array([0.161, 0.053, -0.053, -0.161]) + g.uniform(-0.002, 0.002, 4)
        rack = np.c_[x, y].round(6).tolist()
        for j in range(2):
            seed = 8271000 + 10 * i + j
            rng = np.random.default_rng([844210, seed])
            speed = float(rng.choice([-1, 1]) * rng.uniform(0.014, 0.018))
            row = dict(
                split="test",
                i=i,
                j=j,
                layout=layout,
                rack=rack,
                fences=fixtures(rack, j),
                kind=j,
                seed=seed,
                target=str(rng.choice(["R", "G"])),
                speed=speed,
                start=float(-np.sign(speed) * rng.uniform(0.16, 0.188)),
                budget=[191, 204][j],
                case="hidden",
                door=True,
            )
            for latch in ("brief", "reset"):
                rows.append(dict(**row, latch=latch))
    return rows


def init():
    steps = json.loads((D / "fit1/train.json").read_text())["steps"]
    median = [
        np.median(
            [
                r["ticks"]
                for r in steps
                if r["action"] == a and r["outcome"] in ("ship", "located", "clear", "blocked")
            ]
        )
        for a in ("GRASP", "TURN", "SCAN", "RESET")
    ]
    if median != [159, 172, 13, 37]:
        raise ValueError("training durations differ from the registered schedule")
    save(D / "twins_plan.json", cases())


def simulate(w):
    from engine_f import episode
    from platform_f import Cell, env_id, sha
    from plan_f import Planner

    if hasattr(os, "sched_getaffinity"):
        cores = sorted(os.sched_getaffinity(0))
        if len(cores) >= 8:
            os.sched_setaffinity(0, cores[2 * w : 2 * w + 2])
    rows = json.loads((D / "twins_plan.json").read_text())
    if rows != cases():
        raise ValueError("twins design")
    model = Planner(D / "fit1/model.npz")
    out = D / f"twins1/w{w}"
    out.mkdir()
    begin = time.monotonic()
    for i, j in sorted({(r["i"], r["j"]) for r in rows if (r["i"] + 2 * r["j"]) % 4 == w}):
        subset = [(r, p) for r in rows if r["i"] == i and r["j"] == j for p in POLICIES]
        a = subset[0][0]
        np.random.default_rng([987941, a["seed"]]).shuffle(subset)
        c = Cell(a["rack"], a["fences"])
        try:
            save(
                out / f"{i}-{j}-env.json",
                dict(
                    **env_id(c), rack=a["rack"], fences=a["fences"], model=sha(D / "fit1/model.npz")
                ),
            )
            for r, p in subset:
                episode(c, r, p, out / f"{i}-{j}-{r['latch']}-{p}", model)
        finally:
            c.close()
    save(
        out / "done.json",
        dict(seconds=time.monotonic() - begin, rows=len(list(out.glob("*/result.json")))),
    )


if __name__ == "__main__":
    if sys.argv[1] == "init":
        init()
    else:
        simulate(int(sys.argv[1]))
