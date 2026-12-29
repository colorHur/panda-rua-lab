"""Revalidate interventions against observed prefixes, and keep historical regressions separate."""

from collections import defaultdict
import json, sys
from unittest.mock import patch
from shared_h import D, G
import audit_g as g
import audit_h as h
import audit_forks as f
import report_g as r
from audit_g import same, read, check
from policy_h import controller
from branches_h import fork_jobs, prior_jobs
from design_h import assignments


def inspected(path, cfg, query=h.query):
    row = h.inspect(path, cfg, query_fn=query)
    x = g.load(path)
    r.evidence(row, x)
    for e in row["events"]:
        e["_commit"] = g.f.prefix(x, e["start"] + e["ticks"], e["obs"]["scanned"])
    return row


def intervened(row, raw, signals, event, model, cells):
    if len(raw["history"]) < row["fork_index"]:
        return h.query(row, raw, signals, event, model, cells)
    return f.query(row, raw, signals, event, model)


def verify_pair(parent, child):
    for field in (
        "arm",
        "condition",
        "offsets",
        "zero",
        "refs",
        "estimate",
        "sd",
        "track",
        "case",
        "latch",
    ):
        same(parent[field], child[field], field)
    cal = h.calibration(parent["arm"], parent["refs"])
    model = controller(parent["arm"], cal)
    cells = (
        h.joint(h.np.asarray(cal["weights"]), cal["estimate"], h.fit())
        if parent["arm"] == "robust"
        else None
    )

    def rescore(*args):
        return h.query(*args, cells)

    with patch.object(g, "query", rescore):
        f.match(parent, child, model)
    check(
        parent["events"][-1]["_commit"]
        == child["events"][child["fork_index"]]["_commit"],
        "changed hold",
    )


def inventory(stage, expected):
    root = D / (stage + "1")
    paths = g.inventory(root, expected, False)
    h.workers(root, paths, expected, False)
    return paths


def fork_audit():
    expected = dict(job for w in range(4) for job in fork_jobs(w))
    primary = assignments("eval")
    paths = inventory("forks", expected)
    records = {"raw": [], "robust": []}
    parents = defaultdict(dict)
    for rel, cfg in primary.items():
        if cfg["j"] < 8 and cfg["condition"] != "clean":
            parents[cfg["i"], cfg["j"]][cfg["arm"]] = inspected(D / "eval1" / rel, cfg)
    check(
        len(parents) == 48 and all(len(gp) == 3 for gp in parents.values()),
        "primary count",
    )
    expected_count = sum(
        f.optional(gp[arm]) for gp in parents.values() for arm in records
    )
    check(expected_count == len(paths), "intervention coverage")
    for path in paths:
        cfg = expected[path]
        arm = cfg["arm"]
        parent = parents[cfg["i"], cfg["j"]][arm]
        child = inspected(D / "forks1" / path, cfg, intervened)
        verify_pair(parent, child)
        records[arm].append((parent, child))
    by_arm = {}
    for arm, pairs in records.items():
        eligible = set()
        forced = set()
        matched = set()
        for parent, child in pairs:
            key = parent["i"], parent["j"]
            check(key not in eligible, "duplicate intervention")
            eligible.add(key)
            if child["success"]:
                forced.add(key)
            pivot = parent["events"][-1]
            depth = len(parent["events"]) - 1
            # A different bias correction gives different future sensor processing.
            # Only count identical raw evidence with a successful *immediate* terminal skill.
            for alt in parents[key].values():
                if not alt["success"] or len(alt["events"]) != depth + 1:
                    continue
                e = alt["events"][depth]
                if (
                    e["_pre"] == pivot["_pre"]
                    and e["_commit"] == pivot["_commit"]
                    and e["chosen"] in ("GRASP", "TURN")
                    and e["chosen"] in pivot["options"]
                ):
                    matched.add(key)
        by_arm[arm] = dict(
            requests=sum(gp[arm]["action"] == "REQUEST" for gp in parents.values()),
            **f.bounds(eligible, matched, forced),
            continuation=f.outcomes(pairs),
        )
    return dict(
        runs=len(paths),
        distinct_orders=len({(s["i"], s["j"]) for s in expected.values()}),
        physical_steps=sum(c["ticks"] for pairs in records.values() for p, c in pairs),
        by_arm=by_arm,
    )


def prior_audit():
    expected = dict(job for w in range(4) for job in prior_jobs(w))
    paths = inventory("prior", expected)
    check(len(paths) == 34, "prior regression size")
    pairs = defaultdict(list)
    known = []
    steps = 0
    for path in paths:
        cfg = expected[path]
        previous = G / "drift1" / path
        old = read(previous / "result.json")
        check(
            old["bias_mm"] == cfg["offsets"][0] and old["policy"] == "active",
            "old sensor mismatch",
        )
        r.evidence(old, g.load(previous))
        new = inspected(D / "prior1" / path, cfg)
        steps += new["ticks"]
        same(old["_initial"], new["_initial"], "historical initial state")
        same(
            old["events"][0]["_pre"],
            new["events"][0]["_pre"],
            "historical state mismatch",
        )
        pairs[old["bias_mm"]].append((old, new))
        extra = previous.with_name(previous.name + "-continue")
        if extra.is_dir():
            continuation = read(extra / "result.json")
            check(
                continuation["parent_hash"] == g.sha(previous / "result.json")
                and continuation["success"]
                and old["action"] == "REQUEST",
                "prior witness",
            )
            known.append(
                dict(
                    order=[cfg["i"], cfg["j"]],
                    budget=cfg["budget"],
                    ticks=new["ticks"] - new["decision"],
                    success=new["success"],
                    tools=[e["chosen"] for e in new["events"]],
                )
            )
    check(len(known) == 3, "missing historical counterexample")
    out = {}
    for offset, group in pairs.items():
        check(len(group) == 17, "unpaired historical stress")
        out[str(offset)] = dict(
            raw=r.compact([a for a, b in group]),
            robust=r.compact([b for a, b in group]),
            gained=sum(b["success"] and not a["success"] for a, b in group),
            lost=sum(a["success"] and not b["success"] for a, b in group),
        )
    return dict(runs=len(paths), physical_steps=steps, panels=out, known=known)


if __name__ == "__main__":
    data = {"prior": prior_audit, "forks": fork_audit}[sys.argv[1]]()
    print(json.dumps(data, indent=2, allow_nan=False))
