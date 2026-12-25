"""Standard library only. Check the pairing and recompute trial-level statistics."""

import json
from math import isfinite
from pathlib import Path
from statistics import median

from protocol import CASES


def summarize(rows):
    methods = ("bc", "diffusion")
    expected = json.loads(json.dumps(CASES))
    index = {(r["case_id"], r["method"]): r for r in rows}
    keys = {(i, m) for i in range(1, len(expected) + 1) for m in methods}
    if set(index) != keys or len(index) != len(rows):
        raise ValueError("Missing, duplicate or unexpected result")
    counts = [0] * 4
    starts = set()
    for i, case in enumerate(expected, 1):
        left, right = [index[i, m] for m in methods]
        if left["initial"] in starts or any(
            left[k] != right[k] for k in ("initial", "scene")
        ):
            raise ValueError(f"Reset mismatch in case {i}")
        starts.add(left["initial"])
        for r in (left, right):
            xy = r["final_xy_mm"]
            if (
                r["case"] != case
                or not r["exact_actions"]
                or not 1 <= r["steps"] <= 240
                or not isfinite(xy)
                or xy < 0
                or not isfinite(r["final_z_mm"])
                or r["accepted"] != (r["hold"] >= 10)
                or r["accepted"] != (r["stop"] == "accepted")
                or r["accepted"]
                and (not r["native"] or xy > 6 or abs(r["final_z_mm"]) > 3)
            ):
                raise ValueError(f"Inconsistent receipt in case {i}")
        counts[2 * int(left["accepted"]) + int(right["accepted"])] += 1
    for m in methods:
        trials = [index[i, m] for i in range(1, len(expected) + 1)]
        for label, group in [
            ("all", trials),
            ("1-2 deg", trials[:8]),
            ("3-5 deg", trials[8:]),
        ]:
            print(
                f"{m:10} {label:8} {sum(r['accepted'] for r in group):2}/{len(group)}  median final XY {median(r['final_xy_mm'] for r in group):.3f} mm"
            )
    print("neither / diffusion only / BC only / both", *counts)
    print("actions across both methods", sum(r["steps"] for r in rows))
    return counts


if __name__ == "__main__":
    summarize(json.loads((Path(__file__).parent / "evidence/paired.json").read_text()))
