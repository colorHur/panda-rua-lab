"""Render the comparison table from local metrics.json or the shared aggregates."""

import json
import sys
from pathlib import Path

NAMES = dict(
    strong="Always retry",
    guard="138-tick guard",
    legacy="Frozen 7D gate",
    point="Point / two steps",
    one="Distribution / one step",
    plan="Distribution / two steps",
)


def report(data):
    rows = data["panels"]["primary"]
    print(
        "Policy                    On time   Wrong   Human   Late delivery    Occupancy   Avoidable"
    )
    for name, title in NAMES.items():
        r = rows[name]
        p = r["vs_strong"]
        n = r["n"]
        if not (
            n == 36
            and r["delivered"] + r["request"] == n
            and r["success"] + r["late_delivery"] == r["delivered"]
            and r["mean_s"] == r["ticks"] / n / 20
            and p["unverified"] == 0
        ):
            raise ValueError("incomplete pairs, unsafe or unknown outcomes, or invalid duration")
        print(
            f"{title:<25} {r['success']:>2}/{n}     {r['wrong']}/{n}    {r['request']:>2}/{n}        "
            f"{r['late_delivery']:>2}/{n}           {r['mean_s']:>6.3f}s    "
            f"{p['avoidable_asks']}/{p['strong_on_time_opportunities']}"
        )
    for name in ("strong", "guard", "legacy", "one", "point"):
        pair = data["paired"]["plan_minus_" + name]
        for key in ("success", "request", "ticks"):
            gap = rows["plan"][key] - rows[name][key]
            factor = 100 if key != "ticks" else 0.05
            if abs(pair[key]["delta"] - factor * gap / 36) > 1e-9:
                raise ValueError("inconsistent paired contrast")


if __name__ == "__main__":
    default = Path(__file__).with_name("evidence.json")
    report(json.loads((Path(sys.argv[1]) if len(sys.argv) > 1 else default).read_text()))
