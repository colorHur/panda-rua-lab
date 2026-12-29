"""Reconstruct optical observations, command history, biased receipts and handoff forks."""

import json
from unittest.mock import patch

import audit_g as g
from audit_forks import inspected, match, optional
from design_g import D, evaluation
from drift_g import cases, split
from policy_g import Policy
from report_g import compact, diagnostic
from audit_g import check, same, read


def rebin(receipt, offset):
    v = receipt["delta"] + offset
    return dict(receipt, delta=v, bin=0 if v < 3 else (1 if v < 9 else 2))


def first_receipt(parent, other, offset):
    """Check all motion through first release, before using any perturbed evidence."""
    a = parent["events"]
    b = other["events"]
    i = next(j for j, e in enumerate(a) if e["chosen"] == "PULSE")
    check(len(b) > i + 1 and len(a) > i + 1, "missing pulse or following decision")
    for j in range(i + 1):
        for key in (
            "_pre",
            "_commit",
            "chosen",
            "values",
            "signals",
            "ticks",
            "start",
            "end",
            "fallback",
        ):
            same(a[j][key], b[j][key], "before reading biased sensor")
    same(b[i]["pulse"], rebin(a[i]["pulse"], offset), "first offset")
    same(a[i + 1]["_pre"][0], b[i + 1]["_pre"][0], "motion through pulse")
    same(a[i + 1]["obs"], b[i + 1]["obs"], "physical observation after pulse")


def summary(parents, rows, forks):
    check(len(rows) == len(parents) > 0, "paired sensor stress count")
    newly_lost = [r for p, r in zip(parents, rows) if p["success"] and not r["success"]]
    recovery = [r for r in newly_lost if optional(r)]
    check(len(recovery) == len(forks), "not all eligible decisions were intervened on")
    return dict(
        **compact(rows),
        wrong=sum(r["wrong"] for r in rows),
        newly_lost=len(newly_lost),
        gained=sum(r["success"] and not p["success"] for p, r in zip(parents, rows)),
        lost_to_request=sum(r["action"] == "REQUEST" for r in newly_lost),
        diagnostic=diagnostic(rows)["brier"],
        eligible_forks=len(forks),
        proven_premature=sum(r["success"] for r in forks),
        continuation=compact(forks) if forks else None,
    )


def audit():
    model = Policy()
    root = D / "drift1"
    groups = cases()
    sources = [r for r in evaluation() if r["j"] < 8]
    expected = set()
    for cfg in sources:
        i, j = cfg["i"], cfg["j"]
        p = D / f"eval1/w{(i + 2 * j) % 4}/{i}-{j}-active"
        r = read(p / "result.json")
        if any(e["chosen"] == "PULSE" for e in r["events"]):
            expected.add(p)
    check(
        expected == {p for data in groups.values() for _, p, _ in data},
        "selected by outcome",
    )
    base, rows, children = [], {-8: [], 8: []}, {-8: [], 8: []}
    paths = set()
    originals = g.pulse
    for w in range(4):
        folder = root / f"w{w}"
        for (i, k), entries in split(groups, w):
            for cfg, path, _ in entries:
                spec = dict(
                    **cfg, policy="active", branch=None, delay=0, mode="dynamic"
                )
                parent = inspected(path, spec, model)
                base.append(parent)
                same(
                    read(folder / f"{i}-{k}-env.json"),
                    read(path.parent / f"{i}-{k}-env.json"),
                    "scene",
                )
                for bias in (-8, 8):

                    def verified_pulse(m, seed, n):
                        return rebin(originals(m, seed, n), bias)

                    with patch.object(g, "pulse", verified_pulse):
                        dest = folder / f"{path.name}-{bias:+d}"
                        paths.add(dest)
                        facts = dict(
                            **spec,
                            bias_mm=bias,
                            source_hash=g.sha(path / "result.json"),
                        )
                        r = inspected(dest, facts, model)
                        first_receipt(parent, r, bias)
                        rows[bias].append(r)
                        if parent["success"] and optional(r):
                            new = folder / (dest.name + "-continue")
                            paths.add(new)
                            child = inspected(
                                new,
                                dict(
                                    **facts,
                                    intervention="continue",
                                    fork_index=len(r["events"]) - 1,
                                    parent_hash=g.sha(dest / "result.json"),
                                ),
                                model,
                                True,
                            )
                            match(r, child, model)
                            children[bias].append(child)
        check(
            read(folder / "done.json")["rows"]
            == sum(p.parent == folder for p in paths),
            "worker count",
        )
    check(len(base) == len(expected), "duplicate primary")
    for name in ("result.json", "trace.npz"):
        check(
            paths == {p.parent for p in root.glob("w*/*/" + name)}, "unexpected files"
        )
    all_runs = [r for d in (rows, children) for arr in d.values() for r in arr]
    return dict(
        runs=len(paths),
        physical_steps=sum(r["ticks"] for r in all_runs),
        fallback=sum(e["fallback"] for r in all_runs for e in r["events"]),
        selected=len(base),
        matched_first_receipts=sum(map(len, rows.values())),
        panels={
            str(b): summary(base, rows[b], children[b])
            if b
            else summary(base, base, [])
            for b in (0, -8, 8)
        },
    )


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2, allow_nan=False))
