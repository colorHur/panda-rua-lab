"""Post-evaluation interventions at actual discretionary handoffs. Never used in training."""

import json
import os
import sys
import time
from shared_g import D
from design_g import evaluation, save
from probe_g import allowed
from policy_g import Policy
from fit_g import sha

PARENTS = ("multi", "active")


def continue_tool(o, legal):
    if "RESET" in legal and o["remaining"] >= 220:
        return "RESET"
    return next(a for a in ("SCAN", "GRASP", "TURN", "RESET", "PUSH", "ASK") if a in legal)


class Intervene:
    def __init__(self, model, index):
        self.model = model
        self.index = index

    def score(self, o, signals, policy):
        if len(o["history"]) < self.index:
            return self.model.score(o, signals, policy)
        legal = allowed(o, signals, policy)
        action = continue_tool(o, legal)
        # These flags encode the forced decision, not learned action values.
        return {a: float(a == action) for a in legal}, dict(intervention="continue")


def selections(worker):
    rows = []
    for cfg in evaluation():
        i, j = cfg["i"], cfg["j"]
        if (i + 2 * j) % 4 != worker or j >= 8:
            continue
        for p in PARENTS:
            name = f"{i}-{j}-{p}"
            parent = D / f"eval1/w{worker}" / name / "result.json"
            r = json.loads(parent.read_text())
            if any(r[k] != v for k, v in cfg.items()) or r["policy"] != p or r["delay"] != 0:
                raise ValueError("parent assignment")
            e = r["events"][-1]
            if e["chosen"] == "ASK" and len(e["options"]) > 1:
                rows.append(
                    (
                        dict(
                            **cfg,
                            intervention="continue",
                            fork_index=len(r["events"]) - 1,
                            parent_hash=sha(parent),
                        ),
                        p,
                        name,
                    )
                )
    return rows


def run(w):
    from platform_f import Cell, env_id
    from engine_g import episode

    if hasattr(os, "sched_getaffinity"):
        cpus = sorted(os.sched_getaffinity(0))
        if len(cpus) >= 8:
            os.sched_setaffinity(0, cpus[2 * w : 2 * w + 2])
    root = D / f"forks1/w{w}"
    root.mkdir()
    t = time.monotonic()
    model = Policy()
    samples = selections(w)
    for i, k in sorted({(r["i"], r["kind"]) for r, _, _ in samples}):
        group = [a for a in samples if (a[0]["i"], a[0]["kind"]) == (i, k)]
        first = group[0][0]
        c = Cell(first["rack"], first["fences"])
        try:
            save(
                root / f"{i}-{k}-env.json",
                dict(
                    **env_id(c),
                    rack=first["rack"],
                    fences=first["fences"],
                    legacy=sha(D / "legacy/model.npz"),
                    model=sha(D / "fit1/model.npz"),
                ),
            )
            for r, p, name in group:
                episode(c, r, p, root / name, Intervene(model, r["fork_index"]))
        finally:
            c.close()
    save(root / "done.json", dict(seconds=time.monotonic() - t, rows=len(samples)))


if __name__ == "__main__":
    run(int(sys.argv[1]))
