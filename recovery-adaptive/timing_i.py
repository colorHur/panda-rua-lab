"""Retrospective analysis only. Has access to the scheduled bias and terminal labels."""

import json
from statistics import fmean
from shared_i import D
from driver_i import drift
from design_i import assignments


def assess(row, event, recheck):
    if (
        event["chosen"] != "PULSE"
        or event["end"] != recheck["start"]
        or recheck["chosen"] != "RECHECK"
    ):
        raise ValueError("not an adjacent paid observation")
    # End of closure, before the five opening ticks. The latest paid sample is later.
    t = event["end"] - 5 - row["decision"]
    u = recheck["end"] - row["decision"]
    b = drift(row, t)
    p = event["pulse"]
    rec = recheck["recheck"]
    if b != p["bias"] or t >= u:
        raise ValueError("misaligned target")
    change = row["condition"] == "reverse" and t < row["at"] <= u
    after = rec["estimate"]
    return dict(
        crossed=change,
        applied=rec["applied"],
        elapsed=u - t,
        drift=abs(drift(row, u) - b),
        previous=abs(p["estimate"] - b),
        revised=abs(after - b),
        latest=abs(after - drift(row, u)),
        changed=rec["bin"] != p["bin"],
    )


def aggregate(records):
    return dict(
        events=len(records),
        adopted=sum(x["applied"] for x in records),
        improved=sum(x["revised"] < x["previous"] for x in records),
        harmed=sum(x["revised"] > x["previous"] for x in records),
        changed_bins=sum(x["changed"] for x in records),
        **{
            "mean_" + k: fmean(x[k] for x in records) if records else None
            for k in ("elapsed", "drift", "previous", "revised", "latest")
        },
    )


def analyze():
    results = {}
    base = assignments("eval")
    for a in ("adaptive", "fixed"):
        rows = [
            json.loads((D / "eval1" / p / "result.json").read_text())
            for p, r in base.items()
            if r["j"] < 8 and r["arm"] == a
        ]
        if len(rows) != 64:
            raise ValueError("schedule")
        all_checks = [
            assess(r, r["events"][j - 1], e)
            for r in rows
            for j, e in enumerate(r["events"])
            if e["chosen"] == "RECHECK"
        ]
        late = [x for x in all_checks if x["crossed"]]
        results[a] = dict(
            all=aggregate(all_checks),
            reversal_inside=aggregate(late),
            other=aggregate([x for x in all_checks if not x["crossed"]]),
            two_pulse_orders=sum(
                sum(e["chosen"] == "PULSE" for e in r["events"]) == 2 for r in rows
            ),
            two_recheck_orders=sum(
                sum(e["chosen"] == "RECHECK" for e in r["events"]) == 2 for r in rows
            ),
        )
    return results


if __name__ == "__main__":
    print(json.dumps(analyze(), indent=2, allow_nan=False))
