"""Offline 7G paired outcomes, decision-prefix evidence and wall-clock checks.

Run python report_g.py from any directory. Only anonymous aggregates are emitted.
No simulator, model, or previous-stage trajectories are needed.
"""

from collections import Counter
import hashlib
import json

import numpy as np

from shared_g import D
from design_g import LEVELS, POLICIES, evaluation
from audit_f import clock, prefix, truth
from report_f import (
    HZ,
    RISKS,
    average,
    clock_summary,
    hist,
    interval,
    path_of,
    quantiles,
    ratio,
    require,
)

TOOLS = {"PULSE", "RESET", "SCAN", "GRASP", "TURN", "PUSH", "ASK"}
PICKS = {"GRASP", "TURN"}


def evidence(row, z):
    """Check physical labels and record the available evidence at each fork.

    The observation at t is included, but the command at t, and the result of
    the current PULSE, scan, or grasp, are deliberately excluded.
    """
    k, n = row["decision"], row["ticks"]
    require(
        0 <= k < n and len(z["states"]) == n + 1 and len(z["actions"]) == n,
        "control and observation boundaries",
    )
    for key, value in truth(row, z).items():
        require(row[key] is bool(value), "physical label " + key)
    row["_initial"] = prefix(z, k, 0)
    history = hashlib.sha256()
    signals = []
    cursor, photos, previous = k, 0, None
    for index, e in enumerate(row["events"], 1):
        require(cursor == e["start"] < e["end"] <= n, "non-contiguous tool interval")
        require(e["obs"]["remaining"] == row["budget"] - (cursor - k), "decision budget")
        require(
            e["signals"] == signals
            and isinstance(e["signals"], list)
            and all(type(v) is int and v in (0, 1, 2) for v in e["signals"]),
            "invalid signals",
        )
        require(
            set(e["options"]) <= TOOLS
            and e["chosen"] in e["options"]
            and e["reply"] in e["options"],
            "tool outside declared options",
        )
        clock(e, row, index, e["reserve"], previous)
        require(e["timeout"] or e["reply"] == e["chosen"], "timely reply not used")
        history.update(
            json.dumps(
                [cursor, e["obs"], e["signals"]],
                sort_keys=True,
                allow_nan=False,
                separators=(",", ":"),
            ).encode()
        )
        e["_pre"] = (
            row["_initial"] if index == 1 else prefix(z, cursor, photos),
            history.hexdigest(),
        )
        history.update(json.dumps([e["chosen"], e["ticks"], e["end"]]).encode())
        if e["chosen"] == "PULSE":
            signal = e["pulse"]["bin"]
            require(
                type(signal) is int and signal in (0, 1, 2) and len(signals) < 2,
                "pulse classification",
            )
            signals.append(signal)
        photos += int(e["chosen"] == "SCAN")
        cursor, previous = e["end"], e
    require(cursor == n and len(z["scans"]) == photos, "unbilled steps or frames")
    tools = path_of(row)
    require(
        tools
        and "ASK" not in tools[:-1]
        and (tools[-1:] == ("ASK",)) == (row["action"] == "REQUEST"),
        "terminal handoff mismatch",
    )


def load(main, stress, plan):
    """Bind every assignment to a pre-existing design and an exact physical origin."""
    require(
        len(plan) == 60
        and {(r["i"], r["j"]) for r in plan} == {(i, j) for i in range(6) for j in range(10)},
        "evaluation coverage",
    )
    require(
        len({r["layout"] for r in plan}) == 6 and len({r["seed"] for r in plan}) == 60,
        "layout or source count",
    )
    data, origins = {}, {}
    for root, delayed in ((main, False), (stress, True)):
        files = set(root.glob("w*/*/result.json"))
        require(
            {p.parent for p in files} == {p.parent for p in root.glob("w*/*/trace.npz")},
            "unpaired trace files",
        )
        for cfg in plan:
            i, j = cfg["i"], cfg["j"]
            if delayed and j not in (0, 1):
                continue
            settings = [("active", 90), ("active", 260)] if delayed else [(p, 0) for p in POLICIES]
            for policy, delay in settings:
                name = f"{i}-{j}-{policy}" + (f"-{delay}" if delayed else "")
                path = root / f"w{(i + 2 * j) % 4}" / name / "result.json"
                require(path in files, "missing " + name)
                files.remove(path)
                r = json.loads(path.read_text(encoding="utf8"))
                require(
                    all(r[k] == v for k, v in cfg.items())
                    and r["policy"] == policy
                    and r["delay"] == delay
                    and r["mode"] == "dynamic",
                    "assignment " + name,
                )
                require(r["absent"] is (j == 9), "stock condition " + name)
                with np.load(path.with_name("trace.npz"), allow_pickle=False) as archive:
                    z = {k: archive[k] for k in archive.files}
                try:
                    evidence(r, z)
                except (KeyError, ValueError, TypeError) as exc:
                    raise ValueError(f"{name}: {exc}") from exc
                initial = r["events"][0]["_pre"]
                require(
                    origins.setdefault((i, j), initial) == initial,
                    "different decision prefixes " + name,
                )
                data[i, j, policy, delay] = r
        require(not files, "unplanned assignments")
    require(len(set(origins.values())) == len(plan), "repeated initial evidence")
    return data


def profile(r):
    es = r["events"]
    tools = path_of(r)
    asks = [e for e in es if e["chosen"] == "ASK"]
    empty = sum(e["chosen"] in PICKS and e["status"] == "continue" for e in es)
    return dict(
        ticks=r["ticks"] - r["decision"],
        attempts=sum(t in PICKS for t in tools),
        empty_grasps=empty,
        empty_tasks=int(empty > 0),
        pulses=tools.count("PULSE"),
        pulse_tasks=int("PULSE" in tools),
        resets=tools.count("RESET"),
        reset_tasks=int("RESET" in tools),
        scans=tools.count("SCAN"),
        queries=len(es),
        wait=sum(e["ticks"] for e in es),
        timeout=sum(e["timeout"] for e in es),
        request=int(r["action"] == "REQUEST"),
        stop=int(r["action"] == "STOP"),
        servo_timeout=int(any(e["status"] == "servo_timeout" for e in es)),
        optional_ask=int(any(len(e["options"]) > 1 for e in asks)),
        late_delivery=int(r["late"] and r["delivered"]),
        unsafe=int(any(r[k] for k in RISKS)),
        **{k: int(r[k]) for k in ("success", "delivered", "late", *RISKS)},
    )


def stats(rows):
    metrics = [profile(r) for r in rows]
    counts = {k: sum(p[k] for p in metrics) for k in metrics[0]}
    es = [e for r in rows for e in r["events"]]

    def seconds(key):
        return average(p["ticks"] / HZ for p in metrics if p[key])

    return dict(
        n=len(rows),
        **counts,
        success_rate=counts["success"] / len(rows),
        wrong_rate=counts["wrong"] / len(rows),
        request_rate=counts["request"] / len(rows),
        pulse_rate=counts["pulse_tasks"] / len(rows),
        empty_task_rate=counts["empty_tasks"] / len(rows),
        time_s=quantiles(p["ticks"] / HZ for p in metrics),
        mean_s=counts["ticks"] / len(rows) / HZ,
        delivery_mean_s=seconds("delivered"),
        success_mean_s=seconds("success"),
        request_mean_s=seconds("request"),
        forced_ask=counts["request"] - counts["optional_ask"],
        request_after_empty=sum(p["request"] and p["empty_tasks"] for p in metrics),
        request_after_pulse=sum(p["request"] and p["pulse_tasks"] for p in metrics),
        delivered_after_empty=sum(p["delivered"] and p["empty_tasks"] for p in metrics),
        success_after_empty=sum(p["success"] and p["empty_tasks"] for p in metrics),
        pulse_ticks=sum(e["end"] - e["start"] for e in es if e["chosen"] == "PULSE"),
        tools=hist(e["chosen"] for e in es),
        empty_hist=hist(p["empty_grasps"] for p in metrics),
        pulse_hist=hist(p["pulses"] for p in metrics),
        first_action=hist(r["events"][0]["chosen"] for r in rows if r["events"]),
        paths=hist(" > ".join(path_of(r)) or "(none)" for r in rows),
    )


def ask_comparison(subject, references):
    """Separate whole-order differences from supported decisions at the same state.

    A policy can decline only once. Multiple successful reference policies on
    that task still represent a single opportunity. Never compare private belief
    estimates or policies' scores as if they were physical observations.
    """
    require(
        references and all(r.keys() == subject.keys() for r in references),
        "incomplete handoff comparison",
    )
    c = Counter()
    for key, r in subject.items():
        refs = [other[key] for other in references]
        require(all(v["_initial"] == r["_initial"] for v in refs), "unmatched origin")
        winning = [v for v in refs if v["success"]]
        c["other_on_time"] += bool(winning)
        c["whole_order_success_gap"] += bool(winning and not r["success"])
        c["whole_order_request_gap"] += bool(winning and r["action"] == "REQUEST")
        opportunity = available = False
        for idx, e in enumerate(r["events"]):
            if "ASK" not in e["options"] or len(e["options"]) == 1:
                continue
            ask = e["chosen"] == "ASK"
            # Comparison stops at the first actual discretionary handoff.
            at_fork = [
                v
                for v in refs
                if len(v["events"]) > idx
                and v["events"][idx]["_pre"] == e["_pre"]
                and v["events"][idx]["chosen"] != "ASK"
            ]
            eligible = [v for v in at_fork if v["events"][idx]["chosen"] in e["options"]]
            recovered = any(v["success"] for v in at_fork)
            executable = any(v["success"] for v in eligible)
            opportunity |= recovered
            available |= executable
            if ask:
                c["optional_asks"] += 1
                c["verified_asks"] += bool(at_fork)
                c["available_continuations"] += bool(eligible)
                c["early_asks"] += recovered
                c["available_early_asks"] += executable
                c["not_in_action_set"] += bool(at_fork and not eligible)
                c["unmatched_asks"] += not at_fork
                break
        c["shared_success_opportunities"] += opportunity
        c["available_success_opportunities"] += available
    return dict(
        n=len(subject),
        **{
            k: c[k]
            for k in (
                "other_on_time",
                "whole_order_success_gap",
                "whole_order_request_gap",
                "optional_asks",
                "verified_asks",
                "early_asks",
                "shared_success_opportunities",
                "available_success_opportunities",
                "available_continuations",
                "available_early_asks",
                "not_in_action_set",
                "unmatched_asks",
            )
        },
        early_ask_rate=ratio(c["early_asks"], c["shared_success_opportunities"]),
        available_early_rate=ratio(c["available_early_asks"], c["available_success_opportunities"]),
        early_fraction_of_verified_asks=ratio(c["early_asks"], c["verified_asks"]),
    )


def pair(left, right):
    """Equal-weight task differences. Resample entire matched layout blocks."""
    require(left and left.keys() == right.keys(), "unmatched task keys")
    require(all(left[k]["_initial"] == right[k]["_initial"] for k in left), "unmatched origin")
    layouts = sorted({i for i, _ in left})
    widths = {sum(i == block for i, _ in left) for block in layouts}
    require(len(widths) == 1, "unequal layout widths")
    pairs = [(k, profile(left[k]), profile(right[k])) for k in sorted(left)]
    out = dict(n=len(pairs), layouts=len(layouts), resamples=len(layouts) ** len(layouts))
    units = dict(ticks=(1 / HZ, "s"), wait=(1, "ticks"))
    for name in ("attempts", "empty_grasps", "pulses", "resets", "scans", "queries", "timeout"):
        units[name] = (1, "events/order")
    for name in pairs[0][1]:
        scale, unit = units.get(name, (100, "pp"))
        blocks = Counter()
        higher = lower = 0
        for (i, _), a, b in pairs:
            delta = a[name] - b[name]
            blocks[i] += delta
            higher += int(delta > 0)
            lower += int(delta < 0)
        out[name] = dict(
            delta=sum(blocks.values()) * scale / len(pairs),
            unit=unit,
            higher=higher,
            lower=lower,
            equal=len(pairs) - higher - lower,
            ci95=interval([blocks[i] for i in layouts], next(iter(widths)), scale),
        )
    for flag in ("success", "delivered", "request"):
        times = [(a["ticks"] / HZ, b["ticks"] / HZ) for _, a, b in pairs if a[flag] and b[flag]]
        out["both_" + flag] = dict(
            n=len(times),
            left_s=average(a for a, _ in times),
            right_s=average(b for _, b in times),
            delta_s=average(a - b for a, b in times),
        )
    out["different_tool_paths"] = sum(path_of(left[k]) != path_of(right[k]) for k in left)
    return out


def losses(e, latch):
    """Unnormalized three-class Brier and binary probability of being ready."""
    p = np.asarray(e["detail"]["belief"], dtype=float)
    require(
        p.shape == (3,)
        and np.isfinite(p).all()
        and np.min(p) >= 0
        and abs(float(p.sum()) - 1) < 1e-8,
        "invalid belief",
    )
    target = np.eye(3)[LEVELS.index(latch)]
    return float(np.sum((p - target) ** 2)), float((p[0] - target[0]) ** 2)


def diagnostic(rows):
    """Score the same selected orders before and after the first paid pulse.

    The hidden latch is used only to score stored forecasts offline. A second
    pulse, if selected, cannot affect the forecast at its own decision.
    """
    counts = Counter()
    samples = []
    for r in rows:
        require(r["policy"] == "active" and r["latch"] in LEVELS, "diagnostic cohort")
        es = r["events"]
        path = path_of(r)
        counts["offered"] += any("PULSE" in e["options"] for e in es)
        if "PULSE" not in path:
            continue
        counts["selected"] += 1
        index = path.index("PULSE")
        first = es[index]
        if set(path[:index]) & (PICKS | {"RESET"}) or first["signals"]:
            continue
        counts["eligible"] += 1
        if index + 1 >= len(es) or first["pulse"] is None:
            continue
        following = es[index + 1]
        y = first["pulse"]["bin"]
        require(following["signals"] == [y], "first pulse was not the next receipt")
        counts["received"] += 1
        counts["second_pulse_after_receipt"] += path.count("PULSE") == 2
        if not all(e["values"] and "belief" in e["detail"] for e in (first, following)):
            continue
        counts["scored"] += 1
        # An expired forecast is available for audit but cannot guide the robot.
        if first["timeout"] or following["timeout"]:
            continue
        prior, posterior = (losses(e, r["latch"]) for e in (first, following))
        samples.append(
            (r["latch"], y, prior, posterior, path.count("PULSE") == 2, following["chosen"])
        )

    def summary(records):
        def metric(idx):
            x = [a[idx] for _, _, a, _, _, _ in records]
            y = [b[idx] for _, _, _, b, _, _ in records]
            return dict(
                prior=average(x),
                posterior=average(y),
                delta=average(b - a for a, b in zip(x, y)),
                improved=sum(b < a for a, b in zip(x, y)),
            )

        return dict(
            n=len(records),
            brier=metric(0),
            ready_brier=metric(1),
            second_pulse=sum(int(s) for _, _, _, _, s, _ in records),
            signal_hist=hist(v[1] for v in records),
            next_tool=hist(v[-1] for v in records),
        )

    return dict(
        orders=len(rows),
        **{
            k: counts[k]
            for k in (
                "offered",
                "selected",
                "eligible",
                "received",
                "second_pulse_after_receipt",
                "scored",
            )
        },
        **summary(samples),
        by_latch={level: summary([v for v in samples if v[0] == level]) for level in LEVELS},
    )


def compact(rows):
    profiles = [profile(r) for r in rows]
    return dict(
        n=len(rows),
        mean_s=average(v["ticks"] / HZ for v in profiles),
        **{
            k: sum(v[k] for v in profiles)
            for k in (
                "success",
                "delivered",
                "request",
                "late_delivery",
                "unsafe",
                "empty_grasps",
                "empty_tasks",
                "pulses",
                "pulse_tasks",
                "resets",
            )
        },
    )


def summarize(data):
    def select(policy, js, delay=0):
        return {(i, j): data[i, j, policy, delay] for i in range(6) for j in js}

    primary = {p: select(p, range(8)) for p in POLICIES}
    panels = {
        name: {p: stats(list(select(p, js).values())) for p in POLICIES}
        for name, js in (("primary", range(8)), ("normal", (8,)), ("stockout", (9,)))
    }
    paired = {
        "active_minus_" + p: pair(primary["active"], primary[p]) for p in POLICIES if p != "active"
    }
    early = {}
    for policy, rows in primary.items():
        others = {p: rs for p, rs in primary.items() if p != policy}
        early[policy] = dict(
            any_reference=ask_comparison(rows, list(others.values())),
            by_reference={p: ask_comparison(rows, [rs]) for p, rs in others.items()},
        )
    strata = {}
    for key in ("latch", "kind", "case"):
        levels = sorted({r[key] for r in primary["active"].values()})
        strata[key] = {
            str(v): {
                p: compact([r for r in rows.values() if r[key] == v]) for p, rows in primary.items()
            }
            for v in levels
        }
    # Every layout received the same number of each fault, in different task orders.
    fault_pairs = {}
    for level in LEVELS:
        a, b = (
            {k: r for k, r in primary[p].items() if r["latch"] == level}
            for p in ("active", "blind")
        )
        metrics = pair(a, b)
        fault_pairs[level] = {
            k: metrics[k]
            for k in (
                "n",
                "layouts",
                "success",
                "request",
                "ticks",
                "empty_grasps",
                "empty_tasks",
                "resets",
                "both_success",
            )
        }
    delayed = {str(d): select("active", (0, 1), d) for d in (0, 90, 260)}
    return dict(
        coverage=dict(
            runs=len(data),
            main=sum(d == 0 for _, _, _, d in data),
            stress=sum(d != 0 for _, _, _, d in data),
            matched_initial_states=60,
            layouts=6,
            primary_tasks_per_policy=48,
            stress_tasks_per_delay=12,
            **{k: sum(r[k] for r in data.values()) for k in ("success", "delivered", *RISKS)},
        ),
        panels=panels,
        paired=paired,
        early_ask=early,
        strata=strata,
        active_minus_blind_by_latch=fault_pairs,
        probe=diagnostic(list(primary["active"].values())),
        rtc={p: clock_summary(list(select(p, range(10)).values())) for p in POLICIES},
        stress=dict(
            panels={d: stats(list(rs.values())) for d, rs in delayed.items()},
            rtc={d: clock_summary(list(rs.values())) for d, rs in delayed.items()},
            paired={d + "_minus_0": pair(delayed[d], delayed["0"]) for d in ("90", "260")},
        ),
        notes=[
            "Primary outcomes use 48 in-stock faults per policy. Normal and stockout controls are separate.",
            "Stress repeats 12 matched active orders. Zero delay reuses those main orders.",
            "Differences are left minus right. Percentile CIs resample all six paired layouts with replacement. Only six independent layout blocks limit precision.",
            "Ticks measure simulated occupancy from the first decision including park and requests. Paired ticks are converted to seconds. Joint-success times condition on both completing.",
            "Empty grasps are GRASP or TURN receipts returning continue. Servo timeouts are separate. PULSE excludes the shared startup check.",
            "A whole-order gap means another policy succeeded from the same start. It need not share the later handoff state.",
            "An early ASK requires a discretionary handoff and an on-time safe alternative with matching physical, command, observation and signal history. The available subset additionally requires that the caller could select the reference's next tool.",
            "Early ASK rate divides by orders with any such successful alternative at a discretionary decision. Multiple references count once. This is observational support, not a proof of optimality.",
            "Probe scores only active orders with a first paid pulse before reset or grasp and timely beliefs immediately before and after. The three-class Brier sums squared errors. Ready Brier scores brief versus inhibited. Lower is better.",
            "RTC summaries use worker and park clocks. Single-tick queries have no within-query period. The measured frequency does not describe motion execution.",
        ],
    )


def report():
    return summarize(load(D / "eval1", D / "stress1", evaluation()))


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, allow_nan=False))
