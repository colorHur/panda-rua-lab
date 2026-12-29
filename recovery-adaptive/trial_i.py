"""Run an independent closed loop for each assigned condition."""

import sys, os, time, json
from shared_i import D, G, H
from design_i import assignments, evaluation, save
from engine_i import episode
from platform_f import Cell, env_id, sha


def setup(w):
    if hasattr(os, "sched_getaffinity"):
        cpus = sorted(os.sched_getaffinity(0))
        if len(cpus) >= 8:
            os.sched_setaffinity(0, cpus[w * 2 : w * 2 + 2])


def identity(c, s):
    return dict(
        **env_id(c),
        rack=s["rack"],
        fences=s["fences"],
        fit=sha(H / "fit1/model.npz"),
        gate=sha(D / "fit1/model.npz"),
        model=sha(G / "fit1/model.npz"),
        legacy=sha(G / "legacy/model.npz"),
    )


def run(w, stage):
    setup(w)
    if json.loads((D / "test_plan.json").read_text()) != evaluation():
        raise ValueError("schedule mismatch")
    root = D / (stage + "1")
    worker = root / f"w{w}"
    worker.mkdir()
    start = time.monotonic()
    rows = {p: s for p, s in assignments(stage).items() if p.parent.name == worker.name}
    for i, k in sorted({(s["i"], s["kind"]) for s in rows.values()}):
        subset = [(p, s) for p, s in rows.items() if s["i"] == i and s["kind"] == k]
        cfg = subset[0][1]
        c = Cell(cfg["rack"], cfg["fences"])
        try:
            save(worker / f"{i}-{k}-env.json", identity(c, cfg))
            for path, spec in subset:
                episode(c, spec, root / path)
        finally:
            c.close()
    save(worker / "done.json", dict(seconds=time.monotonic() - start, rows=len(rows)))


if __name__ == "__main__":
    run(int(sys.argv[1]), sys.argv[2])
