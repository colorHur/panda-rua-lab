"""Standalone 7E paired outcome and clock audit. Standard library only.

Run with a directory of w*/.../result.json and sibling trace.npz archives.
Only anonymous counts, descriptive statistics and contrasts go to stdout.
"""

import argparse
import ast
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from statistics import fmean
from zipfile import ZipFile

POLICIES = ("strong", "guard", "legacy", "point", "one", "plan")
PANELS = {"primary": tuple(range(6)), "visual": (6,), "stockout": (7,), "normal": (8,)}
TASK = (
    "case",
    "seed",
    "layout",
    "target",
    "budget",
    "closed",
    "speed",
    "start",
    "event",
    "absent",
    "jam",
)
SAFETY = ("wrong", "wrong_pick", "drop", "contact")
PERIOD = 50_000_000
HZ = 20


def require(ok, message):
    if not ok:
        raise ValueError(message)


def ratio(count, total):
    return count / total if total else None


def mean(values):
    x = list(values)
    return fmean(x) if x else None


def quantiles(values):
    x = sorted(values)

    def q(p):
        if not x:
            return None
        pos = p * (len(x) - 1)
        lo = int(pos)
        return x[lo] + (x[math.ceil(pos)] - x[lo]) * (pos - lo)

    return dict(n=len(x), mean=mean(x), p50=q(0.5), p95=q(0.95), p99=q(0.99), max=q(1))


def hist(values):
    return {str(k): n for k, n in sorted(Counter(values).items())}


def replay_clock(row):
    """Reconstruct deadlines from the original monotonic timestamps."""
    previous, prior_end = False, 0
    for index, e in enumerate(row["events"], 1):
        require(
            e["generation"] == index and e["previous_timeout"] is previous,
            "generation or timeout history",
        )
        require(
            e["mode"] == row["mode"] == "dynamic" and e["delay_ms"] == row["delay"] == 0,
            "unexpected clock condition",
        )
        remaining = row["budget"] - (e["start"] - row["decision"])
        require(e["remaining"] == e["obs"]["remaining"] == remaining, "remaining budget")
        slack = remaining - e["reserve"] - 1
        cap = 1 if previous else max(1, min(4, slack))
        require(
            e["guard_ticks"] == 1 and e["slack_ticks"] == slack and e["limit"] == cap,
            "dynamic wait cap",
        )
        start, deadline, poll, end, worker, pred, pub = (
            e[k + "_ns"]
            for k in (
                "request",
                "deadline",
                "decision",
                "return",
                "worker_start",
                "predict_end",
                "worker_end",
            )
        )
        require(prior_end <= start <= poll <= end and start <= worker <= pred <= pub, "clock order")
        require(
            e["control_thread"] != e["worker_thread"] and deadline == start + cap * PERIOD,
            "worker or deadline",
        )
        expired = pub > deadline
        timeout = expired or pub > poll
        require(
            e["expired"] is expired
            and e["timeout"] is timeout
            and (not timeout or poll >= deadline),
            "timeout",
        )
        require(
            e["error"] is None
            and e["fallback"] is timeout
            and e["discarded"] is timeout
            and e["reason"] == ("timeout" if timeout else "model")
            and e["reply"] in e["options"]
            and e["chosen"] in e["options"]
            and (timeout or e["chosen"] == e["reply"]),
            "invalid tool or fallback",
        )
        previous, prior_end = timeout, end
        for key, ns in dict(
            predict=pred - worker,
            latency=pub - start,
            wait=poll - start,
            total=end - start,
            fallback=end - poll if timeout else 0,
        ).items():
            require(abs(e[key + "_ms"] - ns / 1e6) <= 1e-9, "duration " + key)
        ticks, n = e["tick_ns"], e["ticks"]
        require(
            1 <= n <= cap
            and len(ticks) == len(e["tick_cost_ms"]) == n
            and len(e["tick_intervals_ms"]) == n - 1,
            "park length",
        )
        require(poll >= start + n * PERIOD - 2000, "early control poll")
        for j, t in enumerate(ticks):
            stop = ticks[j + 1] if j + 1 < n else poll
            require(
                t >= start + j * PERIOD - 2000 and 0 <= e["tick_cost_ms"][j] <= (stop - t) / 1e6,
                "park time",
            )
            if j:
                require(
                    abs(e["tick_intervals_ms"][j - 1] - (t - ticks[j - 1]) / 1e6) <= 1e-9,
                    "park interval",
                )


def load(folder):
    expected = {(i, j, p) for i in range(6) for j in range(9) for p in POLICIES}
    rows, identity, layouts = {}, {}, {}
    for path in sorted(folder.glob("w*/*/result.json")):
        r = json.loads(path.read_text(encoding="utf-8"))
        key = r["i"], r["j"], r["policy"]
        require(key in expected and key not in rows, "unexpected or duplicate assignment")
        same = [r[k] for k in TASK] + [r.get(k) for k in ("rack", "duration", "scope", "depth")]
        require(identity.setdefault(key[:2], same) == same, "unmatched scenario conditions")
        require(layouts.setdefault(r["i"], r["layout"]) == r["layout"], "layout changed")
        require(
            r["absent"] is (r["j"] == 7)
            and r["closed"] is (r["j"] != 8)
            and (1 <= r["jam"] <= 3 if r["j"] < 6 else r["jam"] == 0),
            "condition label",
        )
        require(
            r["ticks"] >= r["decision"] and r["late"] is (r["ticks"] - r["decision"] > r["budget"]),
            "elapsed time label",
        )
        ok = r["action"] == "REQUEST" if r["absent"] else r["action"] == "SHIP" and r["delivered"]
        require(
            r["success"] is bool(ok and not r["late"] and not any(r[k] for k in SAFETY)),
            "inconsistent task success",
        )
        try:
            replay_clock(r)
        except (TypeError, ValueError, KeyError) as exc:
            raise ValueError(f"{path}: {exc}") from exc
        r["_trace"] = path.with_name("trace.npz")
        rows[key] = r
    require(rows.keys() == expected, f"missing {len(expected - rows.keys())} of 324 assignments")
    require(len(set(layouts.values())) == 6, "layout blocks not independent")
    return rows


def read_prefix(archive, name, count, h):
    """Hash a C-order numeric .npy prefix. No NumPy, pickle or trailing-state bytes."""
    with archive.open(name + ".npy") as f:
        magic = f.read(8)
        require(magic[:6] == b"\x93NUMPY" and magic[6] in (1, 2, 3), "unsupported NPY")
        size = int.from_bytes(f.read(2 if magic[6] == 1 else 4), "little")
        require(0 < size <= 65536, "NPY header size")
        info = ast.literal_eval(f.read(size).decode("ascii"))
        shape, kind = info["shape"], info["descr"]
        require(
            not info["fortran_order"]
            and len(shape) >= 1
            and isinstance(kind, str)
            and kind[1:2] in ("f", "i", "u", "b"),
            "unsupported array",
        )
        n = shape[0] if count is None else count
        require(0 <= n <= shape[0], "short array prefix")
        h.update(repr((name, kind, n, shape[1:])).encode())
        left = n * math.prod(shape[1:]) * int(kind[2:])
        while left:
            part = f.read(min(left, 1 << 18))
            require(part, "truncated array")
            h.update(part)
            left -= len(part)


def signature(r, index):
    """Include observations at the fork, actions strictly before that fork."""
    cache = r.setdefault("_prefix", {})
    if index not in cache:
        es = r["events"]
        t = es[index]["start"]
        photos = sum(e["photo"] is not None for e in es[:index])
        digest = hashlib.sha256()
        with ZipFile(r["_trace"]) as archive:
            for names, n in [
                (("states", "proprio", "enc"), t + 1),
                (("actions", "requested"), t),
                (("wrist", "poses", "axes"), photos),
                (("initial_rgb", "overview", "full", "side"), None),
            ]:
                for name in names:
                    read_prefix(archive, name, n, digest)
        cache[index] = digest.digest()
    return cache[index]


def matched(r, ref, k):
    if k >= len(ref["events"]):
        return False
    for i in range(k + 1):
        a, b = r["events"][i], ref["events"][i]
        if a["start"] != b["start"] or a["obs"] != b["obs"]:
            return False
        if i < k and (a["chosen"], a["ticks"]) != (b["chosen"], b["ticks"]):
            return False
    if not r["_trace"].is_file() or not ref["_trace"].is_file():
        return False
    return signature(r, k) == signature(ref, k)


def elective(e, empty_only=False):
    return (
        "ASK" in e["options"]
        and len(e["options"]) > 1
        and (not empty_only or e["obs"]["stage"] == "empty")
    )


def early_ask(rows, strong, empty_only=False):
    """At most one opportunity per task. Only strong can supply the counterfactual.

    For an actual discretionary ASK, verify its exact decision boundary.
    For a continued attempt, verify the last common eligible opportunity.
    Cases lacking a common prefix do not enter either rate.
    """
    checkable = unmatched = asks = avoidable = recoverable = no_choice = unchecked_asks = 0
    for key, r in rows.items():
        ref = strong[key]
        es = r["events"]
        actual = next(
            (k for k, e in enumerate(es) if elective(e, empty_only) and e["chosen"] == "ASK"), None
        )
        reference = [
            k
            for k, e in enumerate(ref["events"])
            if elective(e, empty_only) and e["chosen"] != "ASK"
        ]
        if actual is None and not reference:
            no_choice += 1
            continue
        k = actual if actual is not None else reference[-1]
        if (
            k not in reference
            or k >= len(es)
            or not elective(es[k], empty_only)
            or not matched(r, ref, k)
        ):
            unmatched += 1
            unchecked_asks += int(actual is not None)
            continue
        checkable += 1
        asks += int(actual is not None)
        recoverable += int(ref["success"])
        avoidable += int(actual is not None and ref["success"])
    return dict(
        checked=checkable,
        no_opportunity=no_choice,
        unverified=unmatched,
        unverified_asks=unchecked_asks,
        matched_optional_asks=asks,
        strong_on_time_opportunities=recoverable,
        avoidable_asks=avoidable,
        early_ask_rate=ratio(avoidable, recoverable),
        avoidable_fraction_of_verified_asks=ratio(avoidable, asks),
    )


def profile(r):
    es = r["events"]
    # An unobscured fixed-camera pickup may have no wrist-view event at all.
    attempts = sum(bool(e["picked"]) for e in es)
    if not es and r.get("proposal") is not None:
        attempts = 1
    empty = sum(e["obs"]["stage"] == "empty" for e in es)
    retries = sum(e["chosen"] == "REGRASP" for e in es)
    return dict(
        ticks=r["ticks"] - r["decision"],
        queries=len(es),
        attempts=attempts,
        empty=empty,
        regrasps=retries,
        request=int(r["action"] == "REQUEST"),
        optional_ask=int(any(elective(e) and e["chosen"] == "ASK" for e in es)),
        regrasp_ask=int(any(elective(e, True) and e["chosen"] == "ASK" for e in es)),
        frames=sum(e["photo"] is not None for e in es),
        wait=sum(e["ticks"] for e in es),
        fallback=sum(e["fallback"] for e in es),
        late_delivery=int(r["late"] and r["delivered"]),
        **{k: int(r[k]) for k in ("success", "delivered", "late", *SAFETY)},
    )


def stats(rows):
    values = [profile(r) for r in rows]
    count = {k: sum(v[k] for v in values) for k in values[0]}
    es = [e for r in rows for e in r["events"]]

    def time_where(field):
        return mean(v["ticks"] / HZ for v in values if v[field])

    return dict(
        n=len(rows),
        **count,
        success_rate=count["success"] / len(rows),
        actual_empty_runs=sum(v["empty"] > 0 for v in values),
        no_empty_observed=sum(v["empty"] == 0 for v in values),
        no_pick_attempt=sum(v["attempts"] == 0 for v in values),
        regrasp_runs=sum(v["regrasps"] > 0 for v in values),
        regrasp_success=sum(v["success"] for v in values if v["regrasps"]),
        third_attempt_success=sum(v["success"] for v in values if v["attempts"] == 3),
        third_attempt_delivery=sum(v["delivered"] for v in values if v["attempts"] == 3),
        attempts_hist=hist(v["attempts"] for v in values),
        configured_jams=hist(r["jam"] for r in rows),
        optional_ask_after_attempt=hist(
            e["obs"]["attempts"] for e in es if elective(e, True) and e["chosen"] == "ASK"
        ),
        tools=hist(e["chosen"] for e in es),
        time_s=quantiles(v["ticks"] / HZ for v in values),
        mean_s=count["ticks"] / len(rows) / HZ,
        delivery_mean_s=time_where("delivered"),
        success_mean_s=time_where("success"),
        request_mean_s=time_where("request"),
    )


def rtc(rows):
    es = [e for r in rows for e in r["events"]]
    scores = [e for e in es if e["values"] is not None]
    gaps = [x for e in es for x in e["tick_intervals_ms"]]
    slow = sum(x > 55 for x in gaps)
    after = [e for e in es if e["previous_timeout"]]
    changed = [e for e in es if e["fallback"] and e["reply"] != e["chosen"]]
    expired = sum(e["expired"] for e in es)
    return dict(
        tasks=len(rows),
        requests=len(es),
        scored=len(scores),
        expired=expired,
        expired_rate=ratio(expired, len(es)),
        timeouts=sum(e["timeout"] for e in es),
        fallbacks=sum(e["fallback"] for e in es),
        discarded=sum(e["discarded"] for e in es),
        changed_tools=len(changed),
        changed_pairs=hist(e["reply"] + "->" + e["chosen"] for e in changed),
        score_ms=quantiles(e["predict_ms"] for e in scores),
        shared_rule_ms=quantiles(e["predict_ms"] for e in es if e["values"] is None),
        latency_ms=quantiles(e["latency_ms"] for e in es),
        wait_ms=quantiles(e["wait_ms"] for e in es),
        total_ms=quantiles(e["total_ms"] for e in es),
        park_ticks=sum(e["ticks"] for e in es),
        ticks_hist=hist(e["ticks"] for e in es),
        limit_hist=hist(e["limit"] for e in es),
        after_timeout_limits=hist(e["limit"] for e in after),
        cap_reduced_by_history=sum(e["slack_ticks"] > 1 for e in after),
        no_interval_requests=sum(e["ticks"] == 1 for e in es),
        park_cost_ms=quantiles(x for e in es for x in e["tick_cost_ms"]),
        control_interval_ms=quantiles(gaps),
        above_55ms=slow,
        fraction_above_55ms=ratio(slow, len(gaps)),
        observed_hz=ratio(1000 * len(gaps), sum(gaps)),
    )


def interval(sums, width, scale):
    """Exact paired percentile bootstrap, resampling whole equal-sized layouts."""
    n = len(sums)
    mass = Counter({0: 1})
    for _ in range(n):
        new = Counter()
        for total, count in mass.items():
            for x in sums:
                new[total + x] += count
        mass = new
    require(sum(mass.values()) == n**n, "bootstrap mass")
    ends = []
    cumulative = 0
    for x, count in sorted(mass.items()):
        cumulative += count
        while len(ends) < 2 and cumulative * 40 >= (1, 39)[len(ends)] * n**n:
            ends.append(x * scale / (width * n))
    return ends


def pair(a, b):
    require(a and a.keys() == b.keys(), "incomplete pairs")
    layouts = sorted({i for i, _ in a})
    width = Counter(i for i, _ in a)
    require(len(set(width.values())) == 1, "unequal layout weights")
    ab = [(k, profile(a[k]), profile(b[k])) for k in sorted(a)]
    out = dict(n=len(ab), layouts=len(layouts), resamples=len(layouts) ** len(layouts))
    factors = {
        "ticks": (1 / HZ, "s"),
        "attempts": (1.0, "attempts"),
        "queries": (1.0, "queries"),
        "wait": (1.0, "ticks"),
    }
    for key in (
        "success",
        "delivered",
        "request",
        "optional_ask",
        "late_delivery",
        "late",
        *SAFETY,
        *factors,
    ):
        sums = Counter()
        pos = neg = 0
        for (i, _), x, y in ab:
            gap = x[key] - y[key]
            sums[i] += gap
            pos += int(gap > 0)
            neg += int(gap < 0)
        scale, unit = factors.get(key, (100.0, "pp"))
        out[key] = dict(
            delta=sum(sums.values()) * scale / len(ab),
            unit=unit,
            higher=pos,
            lower=neg,
            equal=len(ab) - pos - neg,
            ci95=interval(list(sums.values()), width[layouts[0]], scale),
        )
    for key in ("success", "delivered"):
        subset = [(x["ticks"] - y["ticks"]) / HZ for _, x, y in ab if x[key] and y[key]]
        out["both_" + key] = dict(n=len(subset), delta_s=mean(subset))
    out["different_tool_paths"] = sum(
        [e["chosen"] for e in a[k]["events"]] != [e["chosen"] for e in b[k]["events"]] for k in a
    )
    return out


def report(folder):
    data = load(folder)
    panels, paired = {}, {}
    for name, js in PANELS.items():
        groups = {p: {(i, j): data[i, j, p] for i in range(6) for j in js} for p in POLICIES}
        panels[name] = {p: stats(list(rows.values())) for p, rows in groups.items()}
        if name == "primary":
            for policy, rows in groups.items():
                summary = panels[name][policy]
                summary["vs_strong"] = early_ask(rows, groups["strong"], True)
                summary["vs_strong_all_stages"] = early_ask(rows, groups["strong"])
                summary["by_jam"] = {
                    str(j): stats([r for r in rows.values() if r["jam"] == j]) for j in (1, 2, 3)
                }
            paired = {"plan_minus_" + p: pair(groups["plan"], groups[p]) for p in POLICIES[:-1]}
    clocks = {p: rtc([r for (_, _, name), r in data.items() if name == p]) for p in POLICIES}
    return dict(
        coverage=dict(
            runs=len(data),
            layouts=6,
            conditions=54,
            primary_tasks_per_policy=36,
            **{k: sum(r[k] for r in data.values()) for k in ("success", "delivered", *SAFETY)},
        ),
        panels=panels,
        paired=paired,
        rtc=clocks,
        rtc_all=rtc(list(data.values())),
        notes=[
            "Primary includes all 36 configured jam tasks, even when no grab or empty-grip receipt occurred.",
            "Each contrast is plan minus comparator within a task. The 95% percentile interval resamples six whole layouts, preserving all six conditions per layout.",
            "A shorter mean may reflect a refusal. Both-delivered and both-success time differences use their own denominators.",
            "vs_strong evaluates an optional ASK after an empty grip. Each task contributes at most once. Compare its first optional ASK or, if continuing, the final shared eligible node.",
            "early_ask_rate divides avoidable ASKs by verified opportunities where strong succeeded on time. The separate fraction divides by verified optional ASKs. Unmatched prefixes are excluded from both.",
            "RTC groups include all 54 tasks per policy at zero injected delay. Scoring may be heuristic. Single park requests yield no measured interval or implied frequency.",
            "Task outcomes use recorded labels. Prefix checks compare saved observations and physical history. Full sensor and outcome audits are separate.",
        ],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(json.dumps(report(parser.parse_args().folder), allow_nan=False, indent=2))
