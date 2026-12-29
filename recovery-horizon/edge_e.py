"""Separate prospective test on new physical racks near two training-only median travel times."""

import json
import os
import sys
import time

import numpy as np

from design_e import TEST, D, arms, save


def edge_cases():
    cases = []
    severity = [
        np.random.default_rng([246199, j]).permutation([1, 1, 1, 2, 2, 3]) for j in range(2)
    ]
    for i, layout in enumerate(TEST):
        g = np.random.default_rng([731001, i])
        signs = g.permutation([1, 1, -1, -1])
        x = -0.054 + signs * g.uniform(0.016, 0.026, 4)
        y = np.array([0.151, 0.046, -0.046, -0.151]) + g.uniform(-0.002, 0.002, 4)
        rack = np.c_[x, y].round(6).tolist()
        for j in range(2):
            seed = 8100600 + 10 * i + j
            gen = np.random.default_rng([559810, seed])
            speed = float(gen.uniform(0.015, 0.021)) * int(gen.choice([-1, 1]))
            case = ["steady", "hidden", "shift"][(i + j) % 3]
            cases.append(
                dict(
                    split="test",
                    i=i,
                    j=j,
                    layout=layout,
                    rack=rack,
                    seed=seed,
                    target=str(gen.choice(["R", "G"])),
                    speed=speed,
                    start=float(-np.sign(speed) * gen.uniform(0.158, 0.18)),
                    case=case,
                    closed=True,
                    event=bool(gen.random() < (0.7 if case == "hidden" else 0.25)),
                    scope="local" if gen.random() < 0.4 else "global",
                    depth=0,
                    duration=int(gen.integers(0, 10)),
                    jam=int(severity[j][i]),
                    budget=[234, 282][j],
                )
            )
    return cases


def run(w, tag):
    from adapters_e import Models
    from bridge_e import Bench, env_id, sha
    from engine_e import episode

    if hasattr(os, "sched_getaffinity"):
        cpus = sorted(os.sched_getaffinity(0))
        if len(cpus) >= 8:
            os.sched_setaffinity(0, cpus[2 * w : 2 * w + 2])
    out = D / tag / f"w{w}"
    out.mkdir()
    start = time.monotonic()
    model = Models(D / "fit1/model.npz")
    rows = json.loads((D / "edge_plan.json").read_text())
    if rows != edge_cases():
        raise ValueError("changed schedule")
    for r in rows:
        i, j = r["i"], r["j"]
        if (i + 2 * j) % 4 != w:
            continue
        c = Bench(r["rack"])
        try:
            save(
                out / f"{i}-env.json",
                dict(**env_id(c), rack=r["rack"], model=sha(D / "fit1/model.npz")),
            )
            for policy, mode, delay in arms(r):
                episode(
                    c,
                    r,
                    policy,
                    out / f"{i}-{j}-{policy}-{mode}-{delay}",
                    model,
                    mode=mode,
                    delay=delay,
                )
        finally:
            c.close()
    save(
        out / "done.json",
        dict(seconds=time.monotonic() - start, rows=len(list(out.glob("*/result.json")))),
    )


if __name__ == "__main__":
    if sys.argv[1] == "init":
        tr = json.loads((D / "fit1/train.json").read_text())
        first = np.median([330 - r["state"]["remaining"] for r in tr if r["state"]["attempt"] == 1])
        transport = np.median([r["duration"] for r in tr if r["delivered"]])
        retry = np.median([r["duration"] for r in tr if not r["delivered"]])
        if (first, transport, retry) != (99, 135, 48):
            raise ValueError("training medians not reproduced")
        save(D / "edge_plan.json", edge_cases())
    else:
        run(int(sys.argv[1]), sys.argv[2])
