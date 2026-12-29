"""Offline checks for generated runs. Requires the robot dependencies but never steps the world."""

import hashlib
import json
import sys

import numpy as np

from adapters_e import Models
from bridge_e import judge, sha
from controls_e import allowed, rule, snapshot
from design_e import POLICIES, D, bank, evaluation, interventions
from edge_e import edge_cases
from engine_e import intervention
from fit_e import prefix, read


def check(condition, message):
    if not condition:
        raise ValueError(message)


def groups(rows):
    seen = {}
    for r in rows:
        for k in ("layout", "seed", "rack"):
            key = (k, json.dumps(r[k]))
            check(seen.setdefault(key, r["split"]) == r["split"], "split overlap in " + k)


def verify(stage):
    if stage not in ("bank", "eval", "edge"):
        raise ValueError("bank, eval or edge expected")
    is_bank = stage == "bank"
    plan = {"bank": bank, "eval": evaluation, "edge": edge_cases}[stage]()
    check(
        read(
            D
            / (
                {"bank": "bank_plan.json", "eval": "test_plan.json", "edge": "edge_plan.json"}[
                    stage
                ]
            )
        )
        == plan,
        "schedule",
    )
    groups(bank() if is_bank else bank() + plan)
    model = None if is_bank else Models(D / "fit1/model.npz")
    root = D / (stage + "1")
    paths = set()
    origins = {}
    taps = {}
    empty = 0
    if not is_bank:
        ledger = read(D / "fit1/sources.json")
        check(len(ledger) == 208, "missing training branches")
        for entry in ledger:
            i, j, b = entry["i"], entry["j"], entry["branch"]
            p = D / "bank1" / f"w{i % 4}/{i}-{j}-{b}"
            for k, name in (("result", "result.json"), ("trace", "trace.npz")):
                check(sha(p / name) == entry[k], "training archive changed")
            origins[entry["origin"]] = entry["seed"]
    if stage == "edge":
        old = evaluation()
        for key in ("rack", "seed"):
            check(
                {json.dumps(r[key]) for r in plan}.isdisjoint({json.dumps(r[key]) for r in old}),
                "primary overlap",
            )
        for p in (D / "eval1").glob("w*/*-strong-dynamic-0/trace.npz"):
            with np.load(p, allow_pickle=False) as f:
                origins[hashlib.sha256(f["states"][0].tobytes()).hexdigest()] = None
    for cfg in plan:
        i, j = cfg["i"], cfg["j"]
        for arm in interventions(cfg) if is_bank else POLICIES:
            w = (i if is_bank else i + 2 * j) % 4
            suffix = arm if is_bank else arm + "-dynamic-0"
            path = root / f"w{w}/{i}-{j}-{suffix}"
            paths.add(path)
            r = read(path / "result.json")
            check(all(cfg[k] == r[k] for k in cfg), "wrong condition")
            check(
                r["branch"] == (arm if is_bank else None)
                and r["policy"] == ("forced" if is_bank else arm),
                "arm",
            )
            with np.load(path / "trace.npz", allow_pickle=False) as f:
                x = dict(f)
            origin = hashlib.sha256(x["states"][0].tobytes()).hexdigest()
            check(
                origins.setdefault(origin, r["seed"]) == r["seed"],
                "initial state reused across conditions",
            )
            n = len(x["actions"])
            check(n == r["ticks"] and len(x["states"]) == len(x["proprio"]) == n + 1, "off-by-one")
            sent = x["requested"].copy()
            attempt = 0
            for t, phase in enumerate(x["phases"]):
                if phase == "grasp" and x["phases"][t - 1] != "grasp":
                    attempt += 1
                if phase in ("lift", "grasp") and attempt <= r["jam"]:
                    sent[t, -1] = -1.0
            check(np.array_equal(sent, x["actions"]), "actuator fault mismatch")
            identity = (
                origin,
                hashlib.sha256(x["states"][: r["decision"] + 1].tobytes()).hexdigest(),
            )
            check(taps.setdefault((i, j, 0), identity) == identity, "different paired input")
            for idx, e in enumerate(r["events"]):
                o = e["obs"]
                t = e["start"]
                obs = snapshot(
                    o["points"],
                    o["shift"],
                    cfg["event"],
                    x["proprio"][t],
                    x["enc"][t],
                    r["budget"] - (t - r["decision"]),
                    r["events"][:idx],
                    t,
                )
                check(obs == o and allowed(o) == e["options"], "noncausal or inconsistent memory")
                if o["stage"] == "empty":
                    empty += 1
                    check(not 0.025 < o["aperture"] < 0.054, "false empty receipt")
                    key = i, j, o["attempts"]
                    evidence = prefix(x, e), o
                    check(taps.setdefault(key, evidence) == evidence, "mismatched fork")
                forced = intervention(r["branch"], o)
                check(e["forced"] == forced, "intervention")
                if not is_bank and "REGRASP" in allowed(o):
                    scores, _ = model.score(o, arm)
                    check(scores == e["values"], "changed onboard score")
                    reply = max(scores, key=scores.get)
                else:
                    reply = forced or rule(o, True)
                check(
                    reply == e["reply"] and e["chosen"] == (rule(o) if e["fallback"] else reply),
                    "tool choice",
                )
            labels = judge(x, r["decision"], r["target"], r["action"])
            for k in ("wrong", "wrong_pick", "contact", "absent", "drop", "delivered"):
                check(labels[k] == r[k], "invalid outcome " + k)
    check(
        paths == {p.parent for p in root.glob("w*/*/result.json")}
        and paths == {p.parent for p in root.glob("w*/*/trace.npz")},
        "archive inventory",
    )
    check(len(origins) == {"bank": 80, "eval": 134, "edge": 146}[stage], "origin coverage")
    return dict(stage=stage, checked=len(paths), empty_receipts=empty)


if __name__ == "__main__":
    print(json.dumps(verify(sys.argv[1])))
