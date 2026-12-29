import json
import os
import sys
import time

from bridge_e import Bench, env_id, sha
from design_e import D, arms, interventions, save
from engine_e import episode


def run(w, tag, bank):
    if hasattr(os, "sched_getaffinity"):
        cpus = sorted(os.sched_getaffinity(0))
        if len(cpus) >= 8:
            os.sched_setaffinity(0, cpus[2 * w : 2 * w + 2])
    out = D / tag / f"w{w}"
    out.mkdir()
    start = time.monotonic()
    model = None
    if not bank:
        from adapters_e import Models

        model = Models(D / "fit1/model.npz")
    rows = json.loads((D / ("bank_plan.json" if bank else "test_plan.json")).read_text())
    for i in sorted({r["i"] for r in rows}):
        here = [r for r in rows if r["i"] == i and (i if bank else i + 2 * r["j"]) % 4 == w]
        if not here:
            continue
        c = Bench(here[0]["rack"])
        try:
            save(
                out / f"{i}-env.json",
                dict(
                    **env_id(c),
                    rack=here[0]["rack"],
                    model=None if bank else sha(D / "fit1/model.npz"),
                ),
            )
            for cfg in here:
                prefix = f"{i}-{cfg['j']}-"
                if bank:
                    for a in interventions(cfg):
                        episode(c, cfg, "forced", out / (prefix + a), branch=a, mode="static")
                else:
                    for policy, mode, delay in arms(cfg):
                        episode(
                            c,
                            cfg,
                            policy,
                            out / (prefix + f"{policy}-{mode}-{delay}"),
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
    run(int(sys.argv[1]), sys.argv[2], sys.argv[3] == "bank")
