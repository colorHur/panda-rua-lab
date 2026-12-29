"""Separate analysis of the follow-up time-window experiment."""

import json
import sys
from pathlib import Path

from design_e import POLICIES
from edge_e import edge_cases
from metrics_e import early_ask, pair, replay_clock, require, rtc, stats


def report(folder):
    data = {p: {} for p in POLICIES}
    for cfg in edge_cases():
        i, j = cfg["i"], cfg["j"]
        for pol in POLICIES:
            here = folder / f"w{(i + 2 * j) % 4}/{i}-{j}-{pol}-dynamic-0"
            r = json.loads((here / "result.json").read_text())
            require(
                all(r[k] == v for k, v in cfg.items()) and r["policy"] == pol,
                "wrong edge assignment",
            )
            replay_clock(r)
            r["_trace"] = here / "trace.npz"
            data[pol][i, j] = r
    require(len(list(folder.glob("w*/*/result.json"))) == 72, "unexpected conditions")
    result = {}
    for p, rows in data.items():
        values = list(rows.values())
        result[p] = dict(
            **stats(values),
            vs_strong=early_ask(rows, data["strong"], True),
            windows={str(t): stats([r for r in values if r["budget"] == t]) for t in [234, 282]},
        )
    paired = {"plan_minus_" + p: pair(data["plan"], data[p]) for p in POLICIES[:-1]}
    return dict(
        primary=result, paired=paired, rtc_all=rtc([r for a in data.values() for r in a.values()])
    )


if __name__ == "__main__":
    print(json.dumps(report(Path(sys.argv[1])), allow_nan=False, indent=2))
