"""Verify and summarize the anonymous 7H block totals. Standard library only."""
from itertools import product
from math import ceil, fsum, isclose
from pathlib import Path
import json
import sys

ARMS = ("raw", "mean", "robust", "point")
UNITS = {"success": 100, "empty_tasks": 100, "request": 100, "ticks": 1 / 20, "absolute_mm": 1}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def between(values):
    """Every element is an eight-order sum within a paired physical layout."""
    n = len(values)
    totals = sorted(fsum(draw) / (8 * n) for draw in product(values, repeat=n))
    return [totals[ceil(len(totals) * k / 40) - 1] for k in (1, 39)]


def verify(data):
    panel, blocks = data["panels"]["primary"], data["blocks"]
    check(len(blocks) == 6 and set(panel) == set(ARMS), "unexpected coverage")
    summary = {}
    for a in ARMS:
        m = panel[a]
        check(all(set(x) == set(ARMS) and x[a]["n"] == 8 for x in blocks), "incomplete block")
        for key in ("n", "success", "wrong", "request", "empty_tasks", "ticks"):
            check(m[key] == sum(x[a][key] for x in blocks), "mismatch " + a + " " + key)
        n = m["n"]
        t = m["ticks"] / 20 / n
        check(isclose(t, m["mean_s"]), "invalid simulated time")
        mae = fsum(x[a]["absolute_mm"] for x in blocks) / n
        k = "robust" if a == "point" else a
        check(isclose(mae, data["calibration"]["primary"][k]["mae_mm"]), "invalid MAE")
        summary[a] = dict(success=m["success"] / n, request=m["request"] / n,
                          wrong=m["wrong"] / n, empty=m["empty_tasks"] / n, mean_s=t, mae=mae)
    for name, pair in data["paired"].items():
        left, right = name.split("_minus_")
        for field, multiplier in UNITS.items():
            differences = [(b[left][field] - b[right][field]) * multiplier for b in blocks]
            expected = pair["mae_mm" if field == "absolute_mm" else field]
            observed = [fsum(differences) / 48, *between(differences)]
            check(all(isclose(x, y, abs_tol=1e-10) for x, y in
                      zip(observed, [expected["delta"], *expected["ci95"]], strict=True)),
                  "paired estimate or interval mismatch " + name + " " + field)
    for delay, row in data["stress"].items():
        c = row["rtc"]
        check(c["timeouts"] == c["discarded"] == c["fallbacks"] <= c["queries"],
              "inconsistent RTC counters at " + delay)
    return summary


def report(data):
    summary = verify(data)
    print("Arm         on-time    wrong    empty  request    mean s    MAE mm")
    for a, row in summary.items():
        print(f"{a:<10} {row['success']:8.2%} {row['wrong']:8.2%} {row['empty']:8.2%}"
              f" {row['request']:8.2%} {row['mean_s']:9.3f} {row['mae']:9.3f}")
    gain = 1 - summary["robust"]["mae"] / summary["mean"]["mae"]
    print(f"Relative MAE reduction vs mean = {gain:.2%}")
    for comp, metrics in data["paired"].items():
        print(comp)
        for field in ("success", "empty_tasks", "mae_mm"):
            m = metrics[field]
            lo, hi = m["ci95"]
            print(f"  {field} {m['delta']:+.3f} {m['unit']} [{lo:+.3f}, {hi:+.3f}]")
    runs = sum(s["runs"] for s in data["counts"].values())
    ticks = sum(s["physical_steps"] for s in data["counts"].values())
    print(f"{runs} runs including controls and branches, {ticks:,} ticks, {ticks * 25:,} substeps.")


if __name__ == "__main__":
    file = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("evidence.json")
    report(json.loads(file.read_text()))
