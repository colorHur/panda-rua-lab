"""Paired, post-evaluation sensor-bias falsification. No refitting or policy changes."""

import json
import os
import sys
import time
from unittest.mock import patch

from design_g import D, evaluation, save
from policy_g import Policy
from probe_g import measurement
from forks_g import Intervene
from fit_g import sha

BIAS = (-8, 8)


def shifted(before, after, seed, n, bias):
    # Only the sensor driver sees the offset. Physical finger motion is unchanged.
    raw = measurement(before, after, seed, n)
    delta = raw["delta"] + bias
    return dict(raw, delta=delta, bin=int(delta >= 3) + int(delta >= 9))


def optional(row):
    e = row["events"][-1]
    return e["chosen"] == "ASK" and len(e["options"]) > 1


def required(parent, shifted_row):
    return parent["success"] and optional(shifted_row)


def cases():
    groups = {}
    for cfg in evaluation():
        if cfg["j"] >= 8:
            continue
        i, j = cfg["i"], cfg["j"]
        name = f"{i}-{j}-active"
        path = D / f"eval1/w{(i + 2 * j) % 4}" / name
        r = json.loads((path / "result.json").read_text())
        if (
            any(r[k] != v for k, v in cfg.items())
            or r["policy"] != "active"
            or r["delay"]
        ):
            raise ValueError("incorrect primary order")
        if any(e["chosen"] == "PULSE" for e in r["events"]):
            groups.setdefault((i, cfg["kind"]), []).append((cfg, path, r))
    return groups


def split(groups, worker):
    # Balance by number of orders, sharing an environment only within the same scene.
    loads = [0] * 4
    for key in sorted(groups, key=lambda k: (-len(groups[k]), k)):
        w = loads.index(min(loads))
        loads[w] += len(groups[key])
        if w == worker:
            yield key, groups[key]


def run(w):
    import engine_g as engine
    from platform_f import Cell, env_id

    if hasattr(os, "sched_getaffinity"):
        cpus = sorted(os.sched_getaffinity(0))
        if len(cpus) >= 8:
            os.sched_setaffinity(0, cpus[2 * w : 2 * w + 2])
    root = D / f"drift1/w{w}"
    root.mkdir()
    t = time.monotonic()
    model = Policy()
    for (i, k), entries in split(cases(), w):
        cfg = entries[0][0]
        c = Cell(cfg["rack"], cfg["fences"])
        try:
            save(
                root / f"{i}-{k}-env.json",
                dict(
                    **env_id(c),
                    rack=cfg["rack"],
                    fences=cfg["fences"],
                    legacy=sha(D / "legacy/model.npz"),
                    model=sha(D / "fit1/model.npz"),
                ),
            )
            for cfg, path, parent in entries:
                for bias in BIAS:

                    def sensor(before, after, seed, n):
                        return shifted(before, after, seed, n, bias)

                    # One simulator per process. Scheduler workers never touch the driver.
                    with patch.object(engine, "measurement", sensor):
                        spec = dict(
                            **cfg, bias_mm=bias, source_hash=sha(path / "result.json")
                        )
                        dest = root / f"{path.name}-{bias:+d}"
                        engine.episode(c, spec, "active", dest, model)
                        row = json.loads((dest / "result.json").read_text())
                        if required(parent, row):
                            depth = len(row["events"]) - 1
                            child = dict(
                                **spec,
                                intervention="continue",
                                fork_index=depth,
                                parent_hash=sha(dest / "result.json"),
                            )
                            engine.episode(
                                c,
                                child,
                                "active",
                                root / (dest.name + "-continue"),
                                Intervene(model, depth),
                            )
        finally:
            c.close()
    save(
        root / "done.json",
        dict(seconds=time.monotonic() - t, rows=len(list(root.glob("*/result.json")))),
    )


if __name__ == "__main__":
    run(int(sys.argv[1]))
