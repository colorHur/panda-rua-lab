import os
import sys
import json
import time
from design_g import D, save, arms, key
from platform_f import Cell, env_id, sha
from engine_g import episode


def execute(w, tag, stage):
    if hasattr(os, "sched_getaffinity"):
        cpus = sorted(os.sched_getaffinity(0))
        if len(cpus) >= 8:
            os.sched_setaffinity(0, cpus[w * 2 : 2 * w + 2])
    root = D / tag / f"w{w}"
    root.mkdir()
    start = time.monotonic()
    train = stage == "bank"
    model = None
    if not train:
        from policy_g import Policy

        model = Policy()
    rows = json.loads((D / ("bank_plan.json" if train else "test_plan.json")).read_text())
    for i in sorted({r["i"] for r in rows}):
        here = [
            r
            for r in rows
            if r["i"] == i and (i if train else i + 2 * r["j"]) % 4 == w and arms(r, stage)
        ]
        for kind in sorted({r["kind"] for r in here}):
            subset = [r for r in here if r["kind"] == kind]
            c = Cell(subset[0]["rack"], subset[0]["fences"])
            try:
                save(
                    root / f"{i}-{kind}-env.json",
                    dict(
                        **env_id(c),
                        rack=subset[0]["rack"],
                        fences=subset[0]["fences"],
                        model=None if train else sha(D / "fit1/model.npz"),
                        legacy=None if train else sha(D / "legacy/model.npz"),
                    ),
                )
                for r in subset:
                    for p, b, d in arms(r, stage):
                        episode(c, r, p, root / key(r, stage, p, b, d), model, b, d)
            finally:
                c.close()
    save(
        root / "done.json",
        dict(seconds=time.monotonic() - start, rows=len(list(root.glob("*/result.json")))),
    )


if __name__ == "__main__":
    execute(int(sys.argv[1]), sys.argv[2], sys.argv[3])
