"""Offline verification of the registered 7G continuation experiment. All output is aggregate."""

import argparse
from collections import Counter, defaultdict
import json
from statistics import median

import audit_g as g
from audit_g import D, f, check, same, read
from design_g import evaluation
from policy_g import Policy
from report_g import evidence

SUBJECTS = ("active", "multi")
PICKS = ("TURN", "GRASP")
RISKS = ("wrong", "wrong_pick", "drop", "contact", "guard")


def optional(row):
    """Include every discretionary handoff, irrespective of outcome, time and fault type."""
    e = row["events"][-1]
    return (
        row["j"] < 8
        and row["policy"] in SUBJECTS
        and row["action"] == "REQUEST"
        and e["chosen"] == "ASK"
        and len(e["options"]) > 1
    )


def continuation(o, options):
    if o["remaining"] >= 220 and "RESET" in options:
        return "RESET"
    for candidate in ("SCAN", "GRASP", "TURN", "RESET", "PUSH", "ASK"):
        if candidate in options:
            return candidate
    raise ValueError("no legal continuation")


def query(row, raw, signals, event, model):
    """Recompute the original scorer up to the fork. Afterwards verify forced flags, never learned Qs."""
    index = len(raw["history"])
    if index < row["fork_index"]:
        return g.query(row, raw, signals, event, model)
    g.validate_history(event, raw, signals)
    visible = dict(raw, hand=[])
    options = g.legal(visible, signals, row["policy"])
    same(event["options"], options, "continuation gate")
    if len(options) == 1:
        check(options == ["ASK"] and index > row["fork_index"], "intervention at a forced handoff")
        return g.query(row, raw, signals, event, model)
    reply = continuation(visible, options)
    check(reply not in ("ASK", "PULSE"), "unexecuted continuation")
    same(event["values"], {a: float(a == reply) for a in options}, "intervention markers")
    same(event["detail"], dict(intervention="continue"), "intervention mode")
    chosen = f.rule(visible) if event["fallback"] else reply
    check(
        event["reply"] == reply
        and event["chosen"] == chosen
        and chosen in options
        and chosen != "PULSE",
        "incorrect forced response or fallback",
    )
    return chosen


def inspected(path, expected, model, intervention=False):
    row = g.inspect(path, model, query_fn=query if intervention else g.query)
    for k, v in expected.items():
        same(row[k], v, "assignment." + k)
    check(("intervention" in row) == intervention, "incorrect treatment flag")
    x = g.load(path)
    evidence(row, x)
    # In addition to the pre-decision history, compare the hold up to the
    # instant an action is committed. The current skill is still excluded.
    for e in row["events"]:
        e["_commit"] = f.prefix(x, e["start"] + e["ticks"], e["obs"]["scanned"])
    return row


def match(parent, child, model):
    """Prove that only the continuation program changes at the original discretionary ASK."""
    check(optional(parent), "ineligible parent")
    index = len(parent["events"]) - 1
    check(child["fork_index"] == index and len(child["events"]) > index, "wrong intervention depth")
    check(
        parent["_initial"] == child["_initial"]
        and parent["_audit"]["origin"] == child["_audit"]["origin"],
        "initial state or probe mismatch",
    )
    for name in (
        "initial",
        "decision",
        "probe_width",
        "seed",
        "layout",
        "i",
        "j",
        "policy",
        "budget",
    ):
        same(child[name], parent[name], "parent identity." + name)
    for j in range(index + 1):
        a, b = parent["events"][j], child["events"][j]
        check(a["_pre"] == b["_pre"], "physical or decision prefix mismatch")
        for name in (
            "start",
            "obs",
            "signals",
            "remaining",
            "options",
            "reserve",
            "previous_timeout",
            "limit",
        ):
            same(a[name], b[name], "input at decision " + str(j) + "." + name)
        if j < index:
            for name in (
                "status",
                "end",
                "ticks",
                "chosen",
                "reply",
                "fallback",
                "width",
                "pulse",
                "found",
                "photo",
                "values",
                "detail",
                "_commit",
            ):
                same(a[name], b[name], "pre-intervention history." + name)
    ask, fork = parent["events"][index], child["events"][index]
    # This replay uses only the recovered input, with the original deadline result.
    # No second worker is claimed to have run in the intervention episode.
    unforced = g.query(parent, fork["obs"], fork["signals"], ask, model)
    check(
        unforced == "ASK" and fork["reply"] in ask["options"] and fork["reply"] != "ASK",
        "intervention did not replace the optional handoff",
    )
    check(
        fork["chosen"] in ask["options"] and (fork["chosen"] != "ASK" or fork["fallback"]),
        "illegal divergence or missing intervention",
    )
    if ask["ticks"] == fork["ticks"]:
        check(ask["_commit"] == fork["_commit"], "different hold before the new action")
    check(parent["ticks"] == ask["start"] + ask["ticks"], "original handoff has extra motion")
    check(
        all(e["chosen"] != "PULSE" for e in child["events"][index:]), "continued with a new pulse"
    )


def witnesses(parent, others):
    """First replacement tool must be executable in the subject's own mask."""
    check(optional(parent), "expected a discretionary handoff")
    at = len(parent["events"]) - 1
    ask = parent["events"][at]
    matched, executable, winners, excluded = set(), set(), set(), set()
    for r in others:
        if r["policy"] == parent["policy"]:
            continue
        check(
            (r["i"], r["j"], r["_initial"]) == (parent["i"], parent["j"], parent["_initial"]),
            "whole-order reference differs",
        )
        if len(r["events"]) <= at:
            continue
        event = r["events"][at]
        if event["_pre"] != ask["_pre"] or event["chosen"] == "ASK":
            continue
        p = r["policy"]
        matched.add(p)
        if event["chosen"] not in ask["options"]:
            if r["success"]:
                excluded.add(p)
            continue
        executable.add(p)
        if r["success"]:
            winners.add(p)
    return dict(
        matching=len(matched),
        available=len(executable),
        wins=len(winners),
        out_of_mask_wins=len(excluded),
    )


def ratio(n, d):
    return n / d if d else None


def bounds(eligible, primary, forced):
    """Set union on the original task, independent of the number of successful witnesses."""
    check(primary <= eligible and forced <= eligible, "proof outside original task set")
    proven = primary | forced
    return dict(
        optional_asks=len(eligible),
        primary_proven=len(primary),
        direct_success=len(forced),
        overlap=len(primary & forced),
        newly_proven=len(forced - primary),
        primary_only=len(primary - forced),
        proven_lower_bound=len(proven),
        not_proven=len(eligible - proven),
        lower_bound_fraction=ratio(len(proven), len(eligible)),
    )


def cost(values):
    return dict(
        n=len(values),
        total_ticks=sum(values),
        total_s=sum(values) / 20,
        mean_s=ratio(sum(values), 20 * len(values)),
        median_s=median(values) / 20 if values else None,
    )


def outcomes(records):
    """Count only post-intervention skills and compare occupancy against the actual ASK."""
    extras, won, missed, extra_wait, suffix_ticks = [], [], [], [], []
    actions, counts = Counter(), Counter()
    for parent, child in records:
        index = len(parent["events"]) - 1
        before = parent["events"][index]
        suffix = child["events"][index:]
        first = suffix[0]
        actions[first["chosen"]] += 1
        counts["matched_decision_prefix"] += 1
        counts["matched_commit_prefix"] += before["_commit"] == first["_commit"]
        counts["changed_initial_wait"] += before["ticks"] != first["ticks"]
        counts["original_timeout"] += before["timeout"]
        counts["first_timeout"] += first["timeout"]
        counts["first_still_ask"] += first["chosen"] == "ASK"
        counts["prior_pulses"] += len(before["signals"])
        counts["after_pulse"] += bool(before["signals"])
        counts["forced_calls"] += sum(len(e["options"]) > 1 for e in suffix)
        counts["fallback_calls"] += sum(e["fallback"] for e in suffix)
        counts["request"] += child["action"] == "REQUEST"
        counts["stop"] += child["action"] == "STOP"
        counts["late_delivery"] += child["late"] and child["delivered"]
        counts["unsafe"] += any(child[k] for k in RISKS)
        for k in ("success", "late", "delivered", *RISKS):
            counts[k] += child[k]
        empty = sum(e["chosen"] in PICKS and e["status"] == "continue" for e in suffix)
        counts["empty_tasks"] += empty > 0
        counts["empty_grasps"] += empty
        dt = child["ticks"] - parent["ticks"]
        extras.append(dt)
        (won if child["success"] else missed).append(dt)
        suffix_ticks.append(child["ticks"] - before["start"])
        extra_wait.append(sum(e["ticks"] for e in suffix) - before["ticks"])
    return dict(
        n=len(records),
        **counts,
        first_action=dict(actions),
        additional_time=cost(extras),
        additional_time_success=cost(won),
        additional_time_failure=cost(missed),
        additional_wait=cost(extra_wait),
        continuation_time=cost(suffix_ticks),
    )


def summary(primary, reruns):
    grouped = defaultdict(list)
    for r in primary:
        if r["j"] < 8:
            grouped[r["i"], r["j"]].append(r)
    policies = {}
    all_eligible, all_other, all_fork = set(), set(), set()
    for policy in SUBJECTS:
        subjects = {(r["i"], r["j"]): r for r in primary if r["policy"] == policy and r["j"] < 8}
        eligible = {key for key, r in subjects.items() if optional(r)}
        proofs = {key: witnesses(subjects[key], grouped[key]) for key in eligible}
        main_wins = {k for k, v in proofs.items() if v["wins"]}
        records = [
            (subjects[key], reruns[(*key, policy)])
            for key in sorted(eligible)
            if (*key, policy) in reruns
        ]
        successes = {(r["i"], r["j"]) for r, child in records if child["success"]}
        all_eligible.update(eligible)
        all_other.update(main_wins)
        all_fork.update(successes)
        requested = sum(r["action"] == "REQUEST" for r in subjects.values())
        policies[policy] = dict(
            primary_tasks=len(subjects),
            requests=requested,
            forced_asks=requested - len(eligible),
            pending=len(eligible) - len(records),
            matched_other=sum(bool(v["matching"]) for v in proofs.values()),
            legal_other=sum(bool(v["available"]) for v in proofs.values()),
            excluded_successes=sum(
                v["out_of_mask_wins"] > 0 and not v["wins"] for v in proofs.values()
            ),
            **bounds(eligible, main_wins, successes),
            continuation=outcomes(records),
        )
    return dict(by_policy=policies, unique_tasks=bounds(all_eligible, all_other, all_fork))


def audit(partial=False):
    plan = read(D / "test_plan.json")
    same(plan, evaluation(), "primary protocol")
    original = g.assignments(plan, "eval")
    main, forks = D / "eval1", D / "forks1"
    roots = g.inventory(main, original, partial)
    g.workers(main, roots, original, False, partial)
    model = Policy()
    parents, expected = {}, {}
    for path in roots:
        try:
            r = inspected(main / path, original[path], model)
            parents[path] = r
            if optional(r):
                expected[path] = dict(
                    original[path],
                    intervention="continue",
                    fork_index=len(r["events"]) - 1,
                    parent_hash=g.sha(main / path / "result.json"),
                )
        except Exception as exc:
            raise ValueError(f"primary {path}: {exc}") from exc
    pairing = f.pair(list(parents.values()))
    found = {p.parent.relative_to(forks) for p in forks.glob("w*/*/result.json")}
    paths = g.inventory(forks, expected, partial) if found or not partial else []
    scenes = g.workers(forks, paths, expected, False, partial) if paths else 0
    reruns = {}
    for path in paths:
        try:
            cfg = expected[path]
            env = path.parent / f"{cfg['i']}-{cfg['kind']}-env.json"
            same(read(main / env), read(forks / env), "original world or model changed")
            child = inspected(forks / path, cfg, model, True)
            match(parents[path], child, model)
            key = child["i"], child["j"], child["policy"]
            check(key not in reruns, "duplicate parent")
            reruns[key] = child
        except Exception as exc:
            raise ValueError(f"continuation {path}: {exc}") from exc
    return dict(
        stage="forks",
        partial=partial,
        primary_runs=len(roots),
        primary_pairing=pairing,
        selected=len(expected),
        checked=len(reruns),
        scenes=scenes,
        **summary(list(parents.values()), reruns),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--partial", action="store_true", help="skip unfinished parents and continuations"
    )
    print(json.dumps(audit(cli.parse_args().partial), indent=2, allow_nan=False))
