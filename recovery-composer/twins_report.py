"""Summarize secondary paired tests without pooling them into the primary evaluation."""

import json
from collections import Counter
from design_f import D, POLICIES
from twins_f import cases
from report_f import stats, check_clock, pair, path_of, require


def report():
    data = {}
    for cfg in cases():
        i, j, b = cfg["i"], cfg["j"], cfg["latch"]
        for p in POLICIES:
            path = D / f"twins1/w{(i + 2 * j) % 4}/{i}-{j}-{b}-{p}/result.json"
            r = json.loads(path.read_text())
            require(all(r[k] == v for k, v in cfg.items()) and r["policy"] == p, "wrong task")
            check_clock(r)
            data[p, i, j, b] = r

    def select(p, which):
        return {
            (i, 2 * j + int(b == "reset")): r
            for (name, i, j, b), r in data.items()
            if name == p and (b == which or which == "both")
        }

    panels = {}
    for b in ["brief", "reset", "both"]:
        panel = {}
        for p in POLICIES:
            rows = list(select(p, b).values())
            paths = [path_of(r) for r in rows]
            prior = [next((a for a in path if a != "SCAN"), None) for path in paths]
            panel[p] = dict(
                **stats(rows),
                first_action=dict(Counter(path[0] for path in paths)),
                first_non_scan=dict(Counter(prior)),
                pre_reset_empty=sum(
                    a in ["GRASP", "TURN"]
                    and any(e["chosen"] == a and e["status"] == "continue" for e in r["events"])
                    for a, r in zip(prior, rows)
                ),
            )
        panels[b] = panel
    paired = {
        a + "_minus_" + b: pair(select(a, "both"), select(b, "both"))
        for a, b in [("multi", "one"), ("multi", "rule"), ("one", "rule")]
    }
    return dict(panels=panels, paired=paired)


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, allow_nan=False))
