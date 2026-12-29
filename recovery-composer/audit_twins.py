"""Offline check of the 7F twin-fault experiment. Emit counts only, never source fingerprints."""

import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
import math
from pathlib import Path
from statistics import median

import numpy as np

from audit_f import (
    assignments,
    check,
    coverage,
    digest,
    groups,
    inspect,
    pair,
    prefix,
    read,
    same,
    workers,
)
from design_f import D, TEST, bank, evaluation
from plan_f import Planner, State
from twins_f import cases

POLICIES = ("rule", "one", "multi")
FAULTS = ("brief", "reset")


def training_times():
    """Recompute the prospective time windows without touching any test outcomes."""
    training = read(D / "fit1/train.json")["steps"]
    check({r["group"] for r in training} == set(range(12)), "wrong timing source groups")
    measured = {}
    for skill, labels in (
        ("GRASP", ("ship",)),
        ("TURN", ("ship",)),
        ("SCAN", ("located",)),
        ("RESET", ("clear", "blocked")),
    ):
        sample = [r["ticks"] for r in training if r["action"] == skill and r["outcome"] in labels]
        measured[skill] = median(sample)
    check(measured == dict(GRASP=159, TURN=172, SCAN=13, RESET=37), "training durations changed")
    budgets = [
        int(measured[s] + measured["SCAN"] + math.ceil(measured["RESET"] / 2))
        for s in ("GRASP", "TURN")
    ]
    return measured, budgets


def design():
    train, primary, twin = (
        read(D / f) for f in ("bank_plan.json", "test_plan.json", "twins_plan.json")
    )
    same(train, bank(), "training schedule")
    same(primary, evaluation(), "primary schedule")
    same(twin, cases(), "twin schedule")
    groups(train, primary)
    medians, budgets = training_times()
    expected, sources, racks = {}, defaultdict(dict), {}
    for cfg in twin:
        i, j, fault = cfg["i"], cfg["j"], cfg["latch"]
        check(
            cfg["split"] == "test"
            and cfg["layout"] == TEST[i]
            and j == cfg["kind"]
            and cfg["budget"] == budgets[j]
            and cfg["case"] == "hidden"
            and cfg["door"] is True,
            "unexpected twin condition",
        )
        check(fault in FAULTS and fault not in sources[i, j], "missing or duplicate latch")
        sources[i, j][fault] = {k: v for k, v in cfg.items() if k != "latch"}
        rack = tuple(map(tuple, cfg["rack"]))
        check(racks.setdefault(i, rack) == rack, "rack changed across assigned problems")
        for policy in POLICIES:
            rel = Path(f"w{(i + 2 * j) % 4}/{i}-{j}-{fault}-{policy}")
            expected[rel] = dict(cfg, policy=policy, mode="dynamic", delay=0, branch=None)
    check(
        len(twin) == 24
        and len(expected) == 72
        and set(sources) == {(i, j) for i in range(6) for j in range(2)},
        "twin assignment matrix",
    )
    for variants in sources.values():
        check(set(variants) == set(FAULTS), "unpaired latch")
        same(variants["brief"], variants["reset"], "twins differ outside the hidden fault")
    check(len(set(racks.values())) == 6 and len({r["seed"] for r in twin}) == 12, "reused source")
    for name in ("rack", "seed"):
        previous = {json.dumps(r[name]) for r in train + primary}
        check(previous.isdisjoint(json.dumps(r[name]) for r in twin), "historical overlap in " + name)
    check(set(TEST).isdisjoint(r["layout"] for r in train), "training permutation reused")
    return expected, (train, primary), dict(medians=medians, budgets=budgets)


def inventory(folder, expected, partial):
    results = {p.parent.relative_to(folder) for p in folder.glob("w*/*/result.json")}
    traces = {p.parent.relative_to(folder) for p in folder.glob("w*/*/trace.npz")}
    check(
        results and results <= traces <= expected.keys(), "unexpected runs or missing sensor archive"
    )
    if not partial:
        check(results == traces == set(expected), "incomplete physical cohort")
    return sorted(results)


def collect(signatures, row, x):
    """Compare every decision, including identical-prefix training continuations."""
    signatures["initial"].add(digest(x["states"][0]))
    for e in row["events"]:
        o = e["obs"]
        state = State.read(o)
        signatures["prefix"].add(prefix(x, e["start"], o["scanned"]))
        signatures["observation"].add(json.dumps(o, sort_keys=True, allow_nan=False))
        signatures["model_state"].add(state)
        signatures["embedding"].add(state.embedding().tobytes())
        signatures["motion"].add(state.motion().tobytes())


def historical(plans, current):
    result = {}
    for plan, stage in zip(plans, ("bank", "eval")):
        folder = D / (stage + "1")
        expected = assignments(plan, stage)
        paths = inventory(folder, expected, False)
        signatures = defaultdict(set)
        for rel in paths:
            row = read(folder / rel / "result.json")
            for k, v in expected[rel].items():
                same(row[k], v, "historical assignment." + k)
            with np.load(folder / rel / "trace.npz", allow_pickle=False) as z:
                collect(signatures, row, dict(z))
        check(len(signatures["initial"]) == len(plan), "incomplete prior origins")
        overlap = {k: len(signatures[k] & v) for k, v in current.items()}
        check(not any(overlap.values()), "historical overlap in " + stage)
        result[stage] = dict(
            runs=len(paths), origins=len(signatures["initial"]), exact_overlap=overlap
        )
    return result


def first_difference(a, b):
    """t is the first different action. The state at t must still be identical."""
    n = min(len(a["actions"]), len(b["actions"]))
    differences = np.flatnonzero(np.any(a["actions"][:n] != b["actions"][:n], axis=1))
    t = int(differences[0]) if len(differences) else n
    for name in ("states", "proprio", "enc", "hits", "touches", "guard", "pads"):
        stop = t + int(name in ("states", "proprio", "enc"))
        check(
            np.array_equal(a[name][:stop], b[name][:stop]),
            "physical divergence before command in " + name,
        )
    return t


def compare(left, right):
    """Track paired receipts until waiting, tool choice, or actual gripper actuation separates paths."""
    r, a = left
    s, b = right
    first, second = r["events"], s["events"]
    same_policy = r["policy"] == s["policy"]
    t = first_difference(a, b)
    check(t >= r["decision"] == s["decision"], "divergent diagnostic actuation")
    counts = Counter(pairs=1, common_action_ticks=t)
    for i, (u, v) in enumerate(zip(first, second)):
        check(u["start"] == v["start"] <= t, "unmatched decision time")
        for key in ("obs", "options", "remaining", "reserve"):
            same(u[key], v[key], "pre-command receipt." + key)
        counts["matched_decisions"] += 1
        if same_policy:
            for key in ("reply", "values", "detail"):
                same(u[key], v[key], "identical policy input changed " + key)
            if i == 0:
                counts["matched_first_predictions"] += 1
                counts["matched_first_choices"] += int(u["chosen"] == v["chosen"])
                counts["first_timeout_pairs"] += int(u["timeout"] or v["timeout"])
        if u["chosen"] != v["chosen"]:
            if same_policy:
                check(u["timeout"] != v["timeout"], "policy changed tool without a genuine timeout")
                counts["first_timeout_exceptions" if not i else "later_timeout_exceptions"] += 1
            counts["different_tools"] += 1
            return counts
        if u["ticks"] != v["ticks"]:
            counts["different_waits"] += 1
            return counts
        start = u["start"]
        stop = min(t, u["end"], v["end"])
        for name in ("phases", "requested", "yaw"):
            check(
                np.array_equal(a[name][start:stop], b[name][start:stop]),
                "matched skill changed " + name,
            )
        if t < min(u["end"], v["end"]):
            # The same request can produce a different command only at the inhibited close.
            check({r["latch"], s["latch"]} == set(FAULTS), "commands diverged for identical faults")
            check(
                a["phases"][t] == b["phases"][t]
                and a["yaw"][t] == b["yaw"][t]
                and np.array_equal(a["requested"][t], b["requested"][t])
                and a["requested"][t, 6] == 1.0
                and np.array_equal(a["actions"][t, :6], b["actions"][t, :6]),
                "not a gripper-only fork",
            )
            for row, x in (left, right):
                check(
                    x["actions"][t, 6] == (1.0 if row["latch"] == "brief" else -1.0),
                    "wrong fault direction",
                )
            counts["gripper_forks"] += 1
            return counts
        for key in ("end", "status", "width", "found", "photo"):
            same(u[key], v[key], "physical receipt." + key)
        if u["photo"] is not None:
            check(
                np.array_equal(a["scans"][u["photo"]], b["scans"][v["photo"]]), "mismatched exposure"
            )
            counts["matched_scans"] += 1
        counts["matched_completed_skills"] += 1
    check(len(first) == len(second) and r["ticks"] == s["ticks"] == t, "unexplained truncation")
    for name in (
        "action",
        "reason",
        "delivered",
        "success",
        "wrong",
        "wrong_pick",
        "guard",
        "drop",
        "contact",
        "late",
        "absent",
    ):
        same(r[name], s[name], "terminal result." + name)
    counts["identical_through_end"] += 1
    return counts


def audit(folder, partial=False):
    expected, previous, timing = design()
    paths = inventory(folder, expected, partial)
    scenes = workers(folder, paths, expected, False, partial)
    model = Planner(D / "fit1/model.npz")
    by_source = defaultdict(list)
    for rel in paths:
        cfg = expected[rel]
        by_source[cfg["i"], cfg["j"]].append(rel)
    rows, signatures = [], defaultdict(set)
    all_pairs = Counter()
    by_policy = {name: Counter() for name in POLICIES}
    for source in sorted(by_source):
        records = []
        initial = None
        for rel in by_source[source]:
            try:
                row = inspect(folder / rel, model)
                for k, value in expected[rel].items():
                    same(row[k], value, "assignment." + k)
                d = row["_audit"]
                check(d["probe_alarm"], "fault not realized at the common diagnostic")
                stamp = (row["seed"], d["origin"], d["forks"][0], row["probe_width"])
                if initial is None:
                    initial = stamp
                check(
                    initial == stamp, "diagnostic states, commands, sensors or public inputs differ"
                )
                with np.load(folder / rel / "trace.npz", allow_pickle=False) as z:
                    x = dict(z)
                collect(signatures, row, x)
                records.append((row, x))
                rows.append(row)
            except Exception as exc:
                raise ValueError(f"{rel}: {exc}") from exc
        for left, right in combinations(records, 2):
            counts = compare(left, right)
            all_pairs.update(counts)
            if left[0]["policy"] == right[0]["policy"]:
                by_policy[left[0]["policy"]].update(counts)
    check(len(signatures["initial"]) == len(by_source), "reused origin across physical sources")
    within = {fault: pair([r for r in rows if r["latch"] == fault]) for fault in FAULTS}
    if not partial:
        check(
            all_pairs["pairs"] == 180
            and all(v["matched_first_predictions"] == 12 for v in by_policy.values()),
            "incomplete paired comparisons",
        )
    # Retain explicit zeros so a checked absence of exceptions differs from a skipped partial audit.
    for counts in by_policy.values():
        for key in (
            "pairs",
            "matched_first_predictions",
            "matched_first_choices",
            "first_timeout_pairs",
            "first_timeout_exceptions",
            "later_timeout_exceptions",
            "different_waits",
            "gripper_forks",
            "identical_through_end",
        ):
            counts.setdefault(key, 0)
    return dict(
        stage="twins",
        partial=partial,
        scenes=scenes,
        timing=timing,
        coverage=coverage(rows),
        independent_sources=len(by_source),
        fault_conditions=len({(r["i"], r["j"], r["latch"]) for r in rows}),
        matched_initial=len(rows) - len(by_source),
        within_fault=within,
        pair_checks=dict(all_pairs),
        policy_twins=by_policy,
        historical=None if partial else historical(previous, signatures),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=Path("twins1"))
    parser.add_argument(
        "--partial",
        action="store_true",
        help="inspect completed rows, skip full historical comparison",
    )
    args = parser.parse_args()
    print(json.dumps(audit(D / args.folder, args.partial), indent=2, allow_nan=False))
