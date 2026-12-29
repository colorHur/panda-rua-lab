"""Diagnostic only. Replay frozen scores on the always-retry observation history.

A changed deadline could change RTC waiting time. This exercise deliberately
holds scheduling at one tick and checks every factual path before extrapolating.
No synthetic deadline is an extra physical rollout.
"""

import json
from statistics import mean

from adapters_e import Models
from design_e import POLICIES, D


def cut(model, obs, policy):
    if policy == "strong":
        return -(10**6)
    low, high = 0, 410
    while low < high:
        mid = (low + high) // 2
        values, _ = model.score(dict(obs, remaining=mid), policy)
        if values["REGRASP"] >= values["ASK"]:
            high = mid
        else:
            low = mid + 1
    return low


def test(root, model):
    rows = {}
    for f in root.glob("w*/*/result.json"):
        r = json.loads(f.read_text())
        if r["j"] < 6:
            rows[r["i"], r["j"], r["policy"]] = r
    if len(rows) != 36 * len(POLICIES):
        raise ValueError("incomplete matrix")
    groups = {k: [] for k in POLICIES}
    total = 0
    for i in range(6):
        for j in range(6):
            ref = rows[i, j, "strong"]
            events = [e for e in ref["events"] if "REGRASP" in e["options"]]
            if not events:
                continue
            if any(ref[k] for k in ("wrong", "wrong_pick", "drop", "contact")):
                raise ValueError("unsafe termination requires a separate model")
            total += 1
            t0 = events[0]["start"]
            end = ref["ticks"] - t0
            for pol in POLICIES:
                actual = rows[i, j, pol]
                if any(e["ticks"] != 1 or e["fallback"] for e in actual["events"]):
                    raise ValueError("nonstandard RTC path")
                limits = [(e["start"] - t0, cut(model, e["obs"], pol)) for e in events]

                def predict(budget):
                    for spent, minimum in limits:
                        if budget - spent < minimum:
                            return (
                                False,
                                True,
                                spent + 1,
                                bool(ref["delivered"] and end <= budget),
                            )
                    return (
                        bool(ref["delivered"] and end <= budget),
                        ref["action"] == "REQUEST",
                        end,
                        False,
                    )

                factual = predict(ref["budget"] - (t0 - ref["decision"]))
                if factual[:3] != (
                    actual["success"],
                    actual["action"] == "REQUEST",
                    actual["ticks"] - t0,
                ):
                    raise ValueError("cannot reproduce the observed deadline")
                groups[pol].append([predict(t) for t in range(120, 211)])
    result = {}
    for pol, batch in groups.items():
        curves = []
        for t, cases in enumerate(zip(*batch), 120):
            success, ask, used, avoidable = zip(*cases)
            curves.append(
                dict(
                    remaining=t,
                    on_time=sum(success),
                    requests=sum(ask),
                    seconds=mean(used) / 20,
                    avoidable=sum(avoidable),
                )
            )
        result[pol] = curves
    return dict(eligible_tasks=total, checked_factual=total * len(POLICIES), curves=result)


if __name__ == "__main__":
    print(json.dumps(test(D / "eval1", Models(D / "fit1/model.npz")), indent=2))
