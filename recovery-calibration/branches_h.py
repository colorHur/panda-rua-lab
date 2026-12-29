"""Explicit interventions on current handoffs and regression on known 7G sensor shifts."""

import json
import sys
import time
from pathlib import Path
from shared_h import D, G
from design_h import assignments, save
from drift_g import cases, split
from fit_g import sha


def fork_jobs(w):
    for path, cfg in assignments("eval").items():
        if (
            path.parent.name != f"w{w}"
            or cfg["j"] >= 8
            or cfg["condition"] == "clean"
            or cfg["arm"] == "mean"
        ):
            continue
        parent = D / "eval1" / path / "result.json"
        row = json.loads(parent.read_text())
        if any(row[k] != v for k, v in cfg.items()):
            raise ValueError("unexpected parent")
        e = row["events"][-1]
        if e["chosen"] == "ASK" and len(e["options"]) > 1:
            yield (
                path,
                dict(
                    cfg,
                    intervention="continue",
                    fork_index=len(row["events"]) - 1,
                    parent_hash=sha(parent),
                ),
            )


def prior_jobs(w):
    for _, entries in split(cases(), w):
        for cfg, source, _ in entries:
            for offset in (-8, 8):
                # The older drift experiment used the same balanced worker assignment.
                path = Path(".") / f"w{w}" / f"{source.name}-{offset:+d}"
                parent = G / "drift1" / path / "result.json"
                row = json.loads(parent.read_text())
                if any(row[k] != v for k, v in cfg.items()) or row["bias_mm"] != offset:
                    raise ValueError("historical identity changed")
                yield (
                    path,
                    dict(
                        cfg,
                        arm="robust",
                        policy="active",
                        mode="dynamic",
                        delay=0,
                        branch=None,
                        condition="minus" if offset < 0 else "plus",
                        zero=[float(offset)] * 4,
                        offsets=[float(offset)] * 2,
                        previous_hash=sha(parent),
                    ),
                )


def run(w, stage):
    from trial_h import setup, identity
    from platform_f import Cell
    from engine_h import episode
    from forks_g import Intervene
    from functools import partial

    setup(w)
    start = time.monotonic()
    root = D / (stage + "1")
    worker = root / f"w{w}"
    worker.mkdir()
    todo = list({"forks": fork_jobs, "prior": prior_jobs}[stage](w))
    for i, k in sorted({(s["i"], s["kind"]) for p, s in todo}):
        entries = [(p, s) for p, s in todo if s["i"] == i and s["kind"] == k]
        cfg = entries[0][1]
        c = Cell(cfg["rack"], cfg["fences"])
        try:
            save(worker / f"{i}-{k}-env.json", identity(c, cfg))
            for p, s in entries:
                intervention = (
                    partial(Intervene, index=s["fork_index"])
                    if stage == "forks"
                    else None
                )
                episode(c, s, root / p, intervene=intervention)
        finally:
            c.close()
    save(worker / "done.json", dict(rows=len(todo), seconds=time.monotonic() - start))


if __name__ == "__main__":
    run(int(sys.argv[1]), sys.argv[2])
