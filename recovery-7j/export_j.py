"""Reduce a verified local experiment directory to public counts.

This is the producer of evidence.json. report.py consumes that file without
access to the simulator, private runs or checkpoints. Never serialize a row.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def outcome(row):
    end = (row["success"], row["late"], row["action"] == "REQUEST")
    require(sum(end) == 1 and (not row["success"] or row["delivered"]), "unclassified outcome")
    return end.index(True)


def panel(root, name, arms, pairs):
    """Count one row per arm at each fault start, preserving paired changes."""
    main = name == "combined01"
    restore = name == "retry_live/live01"
    runs = root / name
    audit = read(root/"evidence/results01.json") if main else read(runs/"audit.json")
    expected = audit["primary" if main else "assigned" if restore else "fault"]
    require(set(expected) == set(arms), "arm names")
    groups = defaultdict(dict)
    files = sorted(runs.glob("w*/*/result.json" if main else "*/result.json"))
    require(len(files) == read(runs/"done.json")["episodes"], "unfinished batch")
    for file in files:
        r = read(file)
        # Stockout handoff is a correct response, not a successful delivery.
        if r["stratum"] in ("normal", "stockout"):
            continue
        group = groups[r["i"], r["j"]]
        key = r["adapter" if restore else "variant"]
        require(key not in group, "duplicate arm")
        group[key] = r
    for group in groups.values():
        require(set(group) == set(arms) and len({r["seed"] for r in group.values()}) == 1,
                "not a common start")
    results = {}
    for arm in arms:
        rows = [g[arm] for g in groups.values()]
        totals = Counter(map(outcome, rows))
        stats = expected[arm]
        require([totals[i] for i in range(3)] == [stats[k] for k in ("success", "late", "asks")]
                and len(rows) == stats["orders"], "mismatch against audit")
        keys = ["success", "late", "asks", "unsafe"]
        if main:
            keys += ["empty_orders", "checks", "protected", "clock_vetoes"]
        elif restore:
            keys += ["invalid", "illegal_issued", "fallbacks"]
        else:
            keys += ["illegal_first", "illegal_issued", "fallbacks", "successes_with_fallback"]
        item = {k:int(stats[k]) for k in keys}
        if name == "realtime01" and arm in ("fresh", "graph"):
            latency = stats["model_only_latency_ms"]
            item.update(p50_ms=round(latency["p50"], 3), p95_ms=round(latency["p95"], 3))
        if restore:
            tail = stats["after_miss"]
            item.update(resettable=tail["reset_orders"], rescued=tail["reset_recovered"],
                        jammed=tail["hard_orders"], safe_handoffs=tail["hard_clean_asks"])
        results[arm] = item
    transitions = []
    for before, after in pairs:
        matrix = [[0]*3 for _ in range(3)]
        for group in groups.values():
            matrix[outcome(group[before])][outcome(group[after])] += 1
        transitions.append(dict(before=before, after=after, counts=matrix))
    return dict(orders=len(groups), runs_including_controls=len(files), arms=results,
                transitions=transitions)


def collect(root):
    guard = panel(root, "combined01", ["h","fixed","guard_fixed","adaptive","guard_adaptive"],
                  [("fixed","guard_fixed"),("adaptive","guard_adaptive")])
    supervision = panel(root, "closed01", ["teacher","rule","frozen","sft"], [("frozen","sft")])
    speed = panel(root, "realtime01", ["teacher","rule","fresh","graph"], [("fresh","graph")])
    finish = panel(root, "budget02", ["teacher","graph","estimate","bound"], [("graph","estimate")])
    reward = panel(root, "live01", ["teacher","scan_start","sft_start","exact_start","sampled_start"],
                   [("sft_start","exact_start"),("sft_start","sampled_start")])
    recovery = panel(root, "retry_live/live01", ["base","A","B"], [("base","B"),("A","B")])

    splits = read(root/"dataset01/manifest.json")["splits"]
    demos = {k:{x:splits[k][x] for x in ("episodes","decisions")} for k in ("train","val","holdout")}
    batched = read(root/"offline01/holdout.json")["qvh-78031"]
    single = read(root/"evidence/offline_single01.json")["reports"]["qvh-78031"]["single"]
    require(batched["nontrivial"] == single["nontrivial"], "different scoring sets")
    imitation = dict(choices=single["nontrivial"], batch_correct=batched["nontrivial_correct"],
                     single_correct=single["nontrivial_correct"])
    branches = {}
    for subset in ("train","val","holdout"):
        audit = read(root/"bandit_env"/(subset+"01")/"audit.json")
        branches[subset] = dict(starts=audit["paired"]["conditions"], runs=audit["episodes"])
    coverage = read(root/"evidence/gap01.json")["summary"]
    prior = read(root/"miss02/audit.json")["paired"]
    stress = {k:{field:prior[k]["after_miss"][field] for field in
                 ("reset_orders","reset_recovered","hard_orders","hard_clean_asks")}
              for k in ("rule","guard_adaptive","sft")}
    samples = {}
    for part in ("train","val"):
        rows = (root/"remedy_data"/(part+"01")/"steps.jsonl").read_text().splitlines()
        counts = Counter(json.loads(r)["target"] for r in rows)
        require(set(counts) == {"RESET","ASK"}, "unexpected tool")
        samples[part] = dict(RESET=counts["RESET"], ASK=counts["ASK"])
    lookup = read(root/"retry_live/lookup01.json")["metrics"]
    selection = {k:{x:lookup[k][x] for x in ("covered","agree","invalid","success","late")}
                 for k in ("base","A","B","threshold")}
    check = read(root/"retry_live/live01/match.json")
    require(check["count"] == recovery["runs_including_controls"] and
            all(check["totals"][k] == check["count"] for k in
                ("matched_no_fallback","same_wait","same_action","same_terminal")), "unmatched replay")
    return dict(schema=1, outcomes=["success","late","asks"],
                panels=dict(guard=guard, supervision=supervision, speed=speed, finish=finish,
                            reward=reward, recovery=recovery),
                demos=demos, imitation=imitation, branches=branches, stress=stress,
                prior_misses=coverage["train_after_miss"], prior_asks=coverage["train_labels"]["ASK"],
                recovery_examples=samples, selection=selection, matched=check["count"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="verified local 7J workspace")
    args = parser.parse_args()
    print(json.dumps(collect(args.archive), indent=2, allow_nan=False))
