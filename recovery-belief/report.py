"""Reconstruct main tables from published aggregates, no simulator or third-party modules."""

from pathlib import Path
import json
import sys

NAMES = dict(
    rule="Strong rule",
    multi="Frozen 7F",
    reflex="Fixed probe",
    blind="No probe",
    active="Active",
)


def check(test, why):
    if not test:
        raise ValueError(why)


def report(m):
    print("Policy         On time  Delivered   Wrong   Requests    Empty orders   Time")
    rows = m["panels"]["primary"]
    for p, label in NAMES.items():
        r = rows[p]
        n = r["n"]
        check(
            n == 48 and 0 <= r["success"] <= r["delivered"] <= n and r["wrong"] <= n,
            "invalid counts",
        )
        check(
            r["success"] + r["late_delivery"] <= r["delivered"]
            and r["delivered"] + r["request"] + r["stop"] <= n,
            "inconsistent outcome",
        )
        check(r["mean_s"] == r["ticks"] / n / 20, "incorrect timing units")
        print(
            f"{label:<14} {r['success']:>2}/{n}      {r['delivered']:>2}/{n}     {r['wrong']:>2}/{n}      "
            f"{r['request']:>2}/{n}        {r['empty_tasks']:>2}/{n}       {r['mean_s']:.3f}s"
        )
    for other in ("rule", "multi", "blind", "reflex"):
        pair = m["paired"]["active_minus_" + other]
        for k, scale in [
            ("success", 100.0),
            ("ticks", 0.05),
            ("request", 100.0),
            ("empty_tasks", 100.0),
        ]:
            check(
                abs(
                    pair[k]["delta"] - (rows["active"][k] - rows[other][k]) * scale / 48
                )
                < 1e-9,
                "bad contrast: " + k,
            )
    for group in ("normal", "stockout"):
        print(
            group, {p: r["success"] for p, r in m["panels"][group].items()}, "of 6 each"
        )
    print("Active RTC: delay, on time, discarded / queries")
    for delay in ("0", "90", "260"):
        r = m["stress"]["panels"][delay]
        c = m["stress"]["rtc"][delay]
        check(
            c["discarded"] == c["timeouts"] == c["fallbacks"], "inconsistent timeouts"
        )
        print(f"{delay:>3} ms  {r['success']}/12  {c['discarded']}/{c['queries']}")
    if "forks" in m:
        print(
            "Proven premature handoffs / discretionary handoffs, by at least one admissible continuation"
        )
        for p, r in m["forks"]["by_policy"].items():
            check(
                r["pending"] == 0
                and r["primary_proven"] + r["newly_proven"] == r["proven_lower_bound"],
                "missing fork or duplicate success",
            )
            print(p, r["proven_lower_bound"], "/", r["optional_asks"])

    if "drift" in m:
        t = m["drift"]
        check(t["selected"] == rows["active"]["pulse_tasks"], "sensor stress selection")
        check(
            t["matched_first_receipts"] == 2 * t["selected"], "sensor stress coverage"
        )
        print(
            "Differential bias (mm), on time, requests, empty orders, proven premature in newly lost orders"
        )
        for mm, r in t["panels"].items():
            check(
                r["n"] == t["selected"]
                and 0
                <= r["proven_premature"]
                <= r["eligible_forks"]
                <= r["lost_to_request"],
                "biased continuations",
            )
            check(
                r["success"]
                == t["panels"]["0"]["success"] + r["gained"] - r["newly_lost"],
                "changed outcomes",
            )
            print(
                mm, r["success"], r["request"], r["empty_tasks"], r["proven_premature"]
            )


if __name__ == "__main__":
    path = (
        Path(sys.argv[1])
        if len(sys.argv) > 1
        else Path(__file__).with_name("evidence.json")
    )
    report(json.loads(path.read_text()))
