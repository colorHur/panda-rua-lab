"""7I paired audit. A local reduction uses NumPy and the frozen schedule.
To recalculate display rates from the released counts, only Python is needed:

    python report_i.py --table metrics.json
"""

import argparse
import json
import math
from collections import Counter
from functools import lru_cache
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parent
ARMS = ("h", "fixed", "adaptive")
PAIRS = (("adaptive", "h"), ("adaptive", "fixed"), ("fixed", "h"))
LABELS = {"h": "7H", "fixed": "固定复测", "adaptive": "自适应复测"}
DELAYS = (90, 260)
CONTROL = {8: "stable", 9: "clean", 10: "normal", 11: "stockout"}
HAZARDS = ("wrong", "wrong_pick", "drop", "contact", "guard")
RATES = ("success", "wrong", "empty_tasks", "request", "recheck_tasks")
HZ = 20
SEED = 74101
DRAWS = 20_000


def require(condition, label):
    if not condition:
        raise ValueError(label)


def avg(values):
    samples = list(values)
    return fmean(samples) if samples else None


def stats(values):
    x = sorted(values)
    require(all(math.isfinite(v) and v >= 0 for v in x), "negative or invalid sample")

    def q(f):
        if not x:
            return None
        k = (len(x) - 1) * f
        return x[int(k)] + (k - int(k)) * (x[math.ceil(k)] - x[int(k)])

    return {"n": len(x), "mean": avg(x), "p50": q(0.5), "p95": q(0.95), "max": q(1.0)}


def evidence(row, trace):
    """Physical labels, paid intervals, RTC clocks and the exact first motion prefix."""
    from audit_f import clock, prefix, truth

    k, end = row["decision"], row["ticks"]
    require(
        0 < k < end == len(trace["actions"]) == len(trace["states"]) - 1,
        "control length",
    )
    for name, value in truth(row, trace).items():
        require(row[name] is bool(value), "physical label " + name)
    row["_initial"] = prefix(trace, k, 0)
    row["_first"] = None
    prev, photos, t = None, 0, k
    for index, e in enumerate(row["events"], 1):
        require(e["start"] == t < e["end"] <= end, "event chronology")
        require(e["obs"]["remaining"] == row["budget"] - (t - k), "budget")
        clock(e, row, index, e["reserve"], prev)
        tool = e["chosen"]
        require(tool in e["options"] and e["reply"] in e["options"], "tool mask")
        require(e["fallback"] or e["reply"] == tool, "unbilled substitution")
        t, prev = e["end"], e
        photos += int(tool == "SCAN")
        if tool == "PULSE" and row["_first"] is None:
            row["_first"] = prefix(trace, t, photos)
    require(t == end and photos == len(trace["scans"]), "unbilled motion or image")


def load(root=ROOT):
    """The design and archived physical arrays are read only in local reduction mode."""
    import numpy as np

    from design_i import assignments

    rows = []
    for stage in ("eval", "stress"):
        plan = assignments(stage)
        folder = root / (stage + "1")
        for name in ("result.json", "trace.npz"):
            got = {p.parent.relative_to(folder) for p in folder.glob("w*/*/" + name)}
            require(got == set(plan), "missing or additional " + stage + " " + name)
        for rel, spec in sorted(plan.items()):
            episode = folder / rel
            row = json.loads((episode / "result.json").read_text(encoding="utf8"))
            require(
                all(row[k] == v for k, v in spec.items()), "plan mismatch " + str(rel)
            )
            require(bool(row["delay"]) == (stage == "stress"), "delay stage")
            with np.load(episode / "trace.npz", allow_pickle=False) as z:
                evidence(row, dict(z))
            rows.append(row)
    return rows


def group(rows):
    """Every seed has one geometry, one perturbation schedule and one split."""
    groups = {
        g: {arm: {} for arm in ARMS} for g in ("primary", *CONTROL.values(), *DELAYS)
    }
    origins, stimuli, racks = {}, {}, {}
    for r in rows:
        i, j, arm, condition, d = (
            r[k] for k in ("i", "j", "arm", "condition", "delay")
        )
        require(
            type(i) is int and type(j) is int and 0 <= i < 8 and 0 <= j < 12, "source"
        )
        require(
            arm in ARMS and (d == 0 or (d in DELAYS and j < 2)), "invalid arm or delay"
        )
        require(r["split"] == "test" and r["mode"] == "dynamic", "split or scheduler")
        require(r["absent"] is (j == 11), "stock label")
        require(
            condition in (("drift", "reverse") if j < 8 else (CONTROL[j],)), "condition"
        )
        key = i, j
        origin = tuple(
            r[k]
            for k in (
                "seed",
                "target",
                "budget",
                "rack",
                "fences",
                "layout",
                "speed",
                "start",
                "case",
                "latch",
                "decision",
                "_initial",
            )
        )
        require(origins.setdefault(key, origin) == origin, "unmatched origin")
        require(
            racks.setdefault(i, r["rack"]) == r["rack"], "inconsistent physical layout"
        )
        stimulus = (
            condition,
            r["refs"],
            r["zero"],
            r["at"],
            r["duration"],
            r["target_bias"],
            r["tail_at"],
            r["tail"],
        )
        require(stimuli.setdefault(key, stimulus) == stimulus, "unmatched references")
        name = d or CONTROL.get(j, "primary")
        require(key not in groups[name][arm], "duplicate order")
        groups[name][arm][key] = r
    for k in (0, -1):
        require(
            len({v[k] for v in origins.values()}) == len(origins),
            "duplicate seed or origin",
        )
    require(len({json.dumps(x) for x in racks.values()}) == 8, "layout reuse")
    for name, panel in groups.items():
        js = (
            range(2)
            if name in DELAYS
            else range(8)
            if name == "primary"
            else [j for j, c in CONTROL.items() if c == name]
        )
        expected = {(i, j) for i in range(8) for j in js}
        require(
            all(tasks.keys() == expected for tasks in panel.values()),
            "coverage " + str(name),
        )
    for i in range(8):
        counts = Counter(stimuli[i, j][0] for j in range(8))
        require(counts == {"drift": 4, "reverse": 4}, "per-layout balance")
    return groups


def readings(r):
    """Each pulse is evaluated against the bias *when that pulse was acquired*.

    A post-pulse correction is used for scoring only after an actual RECHECK,
    never for making an earlier choice. Refused proposals carry their old value.
    """
    result = []
    events = r["events"]
    for t, e in enumerate(events):
        if e["chosen"] == "RECHECK":
            require(t > 0 and events[t - 1]["chosen"] == "PULSE", "unpaired recheck")
            require(e["end"] - e["start"] == e["ticks"] + 11, "unbilled recheck")
            require(r["arm"] != "h", "baseline recheck")
        if e["chosen"] != "PULSE":
            continue
        p = e["pulse"]
        target, old = p["bias"], p["estimate"]
        paid = t + 1 < len(events) and events[t + 1]["chosen"] == "RECHECK"
        new = old
        applied = False
        changed_bin = False
        if paid:
            rec = events[t + 1]["recheck"]
            applied = rec["applied"]
            require(type(applied) is bool, "invalid acceptance")
            if applied:
                new = rec["estimate"]
                changed_bin = p["bin"] != rec["bin"]
        require(
            all(math.isfinite(x) for x in (target, old, new)), "non-finite correction"
        )
        result.append(
            {
                "bias": target,
                "before": abs(old - target),
                "after": abs(new - target),
                "paid": paid,
                "applied": applied,
                "changed_bin": changed_bin,
            }
        )
    require(
        len(result) <= 2 and bool(result) == (r["_first"] is not None), "pulse coverage"
    )
    return result


def record(r):
    es = r["events"]
    pulse = readings(r)
    picks = [e for e in es if e["chosen"] in ("GRASP", "TURN")]
    empty = sum(e["status"] == "continue" for e in picks)
    rechecks = [e for e in es if e["chosen"] == "RECHECK"]
    changed = [v for v in pulse if abs(v["bias"] - r["zero"][0]) > 1e-9]
    reversed_bias = [v for v in pulse if v["bias"] * r["zero"][0] < 0]
    return dict(
        shifted_at_pulse_tasks=int(bool(changed)),
        reversed_at_pulse_tasks=int(bool(reversed_bias)),
        **{k: int(r[k]) for k in ("success", "late", "delivered", *HAZARDS)},
        request=int(r["action"] == "REQUEST"),
        late_delivery=int(r["late"] and r["delivered"]),
        attempts=len(picks),
        empty_grasps=empty,
        empty_tasks=int(empty > 0),
        pulse_tasks=int(bool(pulse)),
        pulses=len(pulse),
        recheck_tasks=int(bool(rechecks)),
        rechecks=len(rechecks),
        applied=sum(v["applied"] for v in pulse),
        bin_revisions=sum(v["changed_bin"] for v in pulse),
        recheck_ticks=sum(e["end"] - e["start"] for e in rechecks),
        ticks=r["ticks"] - r["decision"],
    )


def panel(rows):
    """Rates for errors, handoffs and rechecks all use orders as denominator."""
    profiles = [record(r) for r in rows]
    n = len(profiles)
    require(n > 0, "empty panel")
    counts = {k: sum(p[k] for p in profiles) for k in profiles[0]}
    times = [p["ticks"] / HZ for p in profiles]
    pulses = [v for r in rows for v in readings(r)]
    return dict(
        n=n,
        **counts,
        rates={name: counts[name] / n for name in RATES},
        mean_s=avg(times),
        success_mean_s=avg(t for t, p in zip(times, profiles) if p["success"]),
        request_mean_s=avg(t for t, p in zip(times, profiles) if p["request"]),
        mean_recheck_s=counts["recheck_ticks"] / n / HZ,
        before_mae_mm=avg(p["before"] for p in pulses),
        after_mae_mm=avg(p["after"] for p in pulses),
    )


def common_first(arms):
    """Three-way intersection at first completed PULSE, before a potential retest."""
    keys = arms["h"].keys()
    require(all(arms[a].keys() == keys for a in ARMS), "incomplete intersection")
    data = {a: [] for a in ARMS}
    shared = 0
    for k in sorted(keys):
        rows = [arms[a][k] for a in ARMS]
        if any(r["_first"] is None for r in rows):
            continue
        shared += 1

        def identity(r):
            path = []
            for e in r["events"]:
                path.append((e["chosen"], e["start"], e["end"], e["ticks"]))
                if e["chosen"] == "PULSE":
                    break
            return r["_first"], path

        if any(identity(r) != identity(rows[0]) for r in rows[1:]):
            continue
        first = [readings(r)[0] for r in rows]
        require(len({p["bias"] for p in first}) == 1, "different first-pulse bias")
        for a, v in zip(ARMS, first):
            data[a].append(v)
    by_arm = {}
    for arm, items in data.items():
        by_arm[arm] = {
            "before_mae_mm": avg(p["before"] for p in items),
            "after_mae_mm": avg(p["after"] for p in items),
            "rechecked": sum(p["paid"] for p in items),
            "updated": sum(p["applied"] for p in items),
            "improved": sum(p["after"] < p["before"] for p in items),
            "worse": sum(p["after"] > p["before"] for p in items),
        }
    return {
        "orders": len(keys),
        "all_probed": shared,
        "n": len(data["h"]),
        "arms": by_arm,
    }


@lru_cache(maxsize=8)
def bootstrap(blocks):
    import numpy as np

    return np.random.default_rng(SEED).integers(blocks, size=(DRAWS, blocks))


def paired(left, right):
    """Resample racks, preserving all task and policy pairs in every selected rack."""
    import numpy as np

    require(left and left.keys() == right.keys(), "missing pair")
    keys = sorted(left)
    require(
        all(left[k]["_initial"] == right[k]["_initial"] for k in keys),
        "different initial states",
    )
    groups = Counter(i for i, _ in keys)
    require(len(set(groups.values())) == 1, "unequal layout widths")
    a, b = ([record(tasks[k]) for k in keys] for tasks in (left, right))
    out = {"n": len(keys), "layouts": len(groups)}
    draws = bootstrap(len(groups))
    for field in (*RATES, "ticks", "rechecks"):
        diff = np.asarray([x[field] - y[field] for x, y in zip(a, b)], dtype=float)
        per_block = diff.reshape(len(groups), -1).mean(1)
        scale, unit = {"ticks": (1 / HZ, "s"), "rechecks": (1, "events/order")}.get(
            field, (100, "pp")
        )
        samples = per_block[draws].mean(1) * scale
        ci = np.quantile(samples, [0.025, 0.975], method="inverted_cdf")
        out[field] = {
            "delta": float(diff.mean() * scale),
            "unit": unit,
            "higher": int((diff > 0).sum()),
            "lower": int((diff < 0).sum()),
            "equal": int((diff == 0).sum()),
            "ci95": ci.tolist(),
        }
    out["net_success"] = out["success"]["higher"] - out["success"]["lower"]
    times = [
        (x["ticks"] / HZ, y["ticks"] / HZ)
        for x, y in zip(a, b)
        if x["success"] and y["success"]
    ]
    out["both_success"] = {
        "n": len(times),
        "left_s": avg(x for x, y in times),
        "right_s": avg(y for x, y in times),
        "delta_s": avg(x - y for x, y in times),
    }
    return out


def rtc(rows):
    es = [e for r in rows for e in r["events"]]
    gaps = [v for e in es for v in e["tick_intervals_ms"]]
    scored = [e for e in es if e["values"]]
    gates = [e for e in es if "gate" in e["detail"]]
    return {
        "orders": len(rows),
        "queries": len(es),
        "scored": len(scored),
        "gate_opportunities": len(gates),
        "recheck_proposals": sum(e["reply"] == "RECHECK" for e in gates),
        "blocked_rechecks": sum(
            e["reply"] == "RECHECK" and e["fallback"] for e in gates
        ),
        "gate_inference_ms": stats(e["predict_ms"] for e in gates),
        "calibration_ms": stats(r["calibration_ms"] for r in rows),
        "revision_ms": stats(e["revision_ms"] for e in es if e["chosen"] == "RECHECK"),
        "timeouts": sum(e["timeout"] for e in es),
        "expired": sum(e["expired"] for e in es),
        "discarded": sum(e["discarded"] for e in es),
        "fallbacks": sum(e["fallback"] for e in es),
        "changed_tools": sum(e["fallback"] and e["chosen"] != e["reply"] for e in es),
        "timed_out_orders": sum(any(e["timeout"] for e in r["events"]) for r in rows),
        "park_ticks": sum(e["ticks"] for e in es),
        "score_ms": stats(e["predict_ms"] for e in scored),
        "worker_ms": stats(e["predict_ms"] for e in es),
        "latency_ms": stats(e["latency_ms"] for e in es),
        "control_interval_ms": stats(gaps),
        "above_55ms": sum(g > 55 for g in gaps),
    }


def reduce_panel(arms):
    return {a: panel(list(tasks.values())) for a, tasks in arms.items()}


def reduce_rtc(arms):
    return {a: rtc(list(tasks.values())) for a, tasks in arms.items()}


def summarize(rows):
    groups = group(rows)
    primary = groups["primary"]

    def subset(predicate):
        return {
            a: {k: r for k, r in tasks.items() if predicate(r)}
            for a, tasks in primary.items()
        }

    stress = {0: subset(lambda r: r["j"] < 2), **{d: groups[d] for d in DELAYS}}
    strata = {}
    for field in ("condition", "latch"):
        strata[field] = {
            v: reduce_panel(subset(lambda r, field=field, v=v: r[field] == v))
            for v in sorted({r[field] for r in primary["h"].values()})
        }
    return {
        "coverage": {
            "runs": len(rows),
            "layouts": 8,
            "distinct_orders": 96,
            "primary_orders": 64,
            "primary_runs": 192,
            "control_runs": 96,
            "delay_runs": 96,
            "stress_orders_per_arm": 16,
        },
        "panels": {k: reduce_panel(groups[k]) for k in ("primary", *CONTROL.values())},
        "strata": strata,
        "paired": {a + "_minus_" + b: paired(primary[a], primary[b]) for a, b in PAIRS},
        "common_first": {
            **{k: common_first(groups[k]) for k in ("primary", "stable", "clean")},
            **{
                k: common_first(subset(lambda r, k=k: r["condition"] == k))
                for k in ("drift", "reverse")
            },
        },
        "rtc": reduce_rtc(primary),
        "stress": {
            str(d): {"panels": reduce_panel(g), "rtc": reduce_rtc(g)}
            for d, g in stress.items()
        },
        "bootstrap": {
            "draws": DRAWS,
            "resampling_seed": SEED,
            "unit": "paired layout",
            "quantiles": [0.025, 0.975],
        },
        "notes": [
            "Primary pairs use the 64 moving-bias orders only. All controls are separate. Stockout success means a correct handoff.",
            "Rates divide by orders. Empty tasks count orders with at least one unsuccessful GRASP or TURN. Attempts and empty grasps count events.",
            "Time from self-check to terminal action includes all RTC waits and rechecks. Both-success time uses only shared successes.",
            "Shifted and reversed at pulse count orders with at least one observed pulse after the bias changed or crossed zero, respectively. The main denominator includes all orders regardless of exposure.",
            "Panel MAE averages pulse events at their own acquisition-time bias. Different arms can select different pulses.",
            "Common-first MAE restricts to identical physical prefixes and tool timings through the first PULSE in all three arms. After uses only an applied correction, retaining the previous estimate otherwise.",
            "Contrasts are left minus right. Intervals are descriptive paired layout bootstrap percentiles. Net success count is higher minus lower.",
            "Delay cohorts rerun the same 16 orders per arm. Zero delay reuses their primary episodes. RTC intervals cover adjacent waits within one request only.",
        ],
    }


def table(result):
    """Recompute rates and mean occupancy from anonymous integer counts."""
    lines = [
        "| 条件 | 方法 | 订单数 | 按时成功 | 误发 | 空抓订单 | 求助 | 复测订单 | 平均占用 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def render(label, arms):
        for arm in ARMS:
            m = arms[arm]
            n = m["n"]
            require(type(n) is int and n > 0, "invalid denominator")
            fields = [label, LABELS[arm], str(n)]
            for k in RATES:
                count = m[k]
                require(type(count) is int and 0 <= count <= n, "invalid count")
                fields.append(f"{count} ({count / n:.1%})")
            fields.append(f"{m['ticks'] / n / HZ:.3f} s")
            lines.append("| " + " | ".join(fields) + " |")

    render("主批", result["panels"]["primary"])
    for k, name in (("drift", "漂移"), ("reverse", "反向")):
        render(name, result["strata"]["condition"][k])
    for k, name in (
        ("stable", "稳定偏差"),
        ("clean", "无偏差"),
        ("normal", "正常"),
        ("stockout", "缺货"),
    ):
        render(name, result["panels"][k])
    for d in (0, *DELAYS):
        render(f"时延 {d} ms", result["stress"][str(d)]["panels"])
    lines.extend(
        [
            "",
            "| 附加延迟 | 方法 | 超时回退 / 请求 | 回退改变工具 |",
            "|---|---|---:|---:|",
        ]
    )
    for delay in ("0", "90", "260"):
        for a in ARMS:
            clock = result["stress"][delay]["rtc"][a]
            require(
                clock["timeouts"]
                == clock["discarded"]
                == clock["fallbacks"]
                <= clock["queries"],
                "inconsistent RTC totals",
            )
            lines.append(
                f"| {delay} ms | {LABELS[a]} | {clock['timeouts']}/{clock['queries']} | {clock['changed_tools']} |"
            )
    lines.append("\n缺货组的按时成功指正确求助。时延对照复用主批同一批次的部分起点。")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=Path, metavar="AGGREGATES")
    args = parser.parse_args()
    if args.table:
        print(table(json.loads(args.table.read_text(encoding="utf8"))))
    else:
        print(
            json.dumps(
                summarize(load()),
                ensure_ascii=False,
                allow_nan=False,
                separators=(",", ":"),
            )
        )
