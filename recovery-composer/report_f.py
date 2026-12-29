"""7F paired outcomes and 20 Hz scheduler checks, standard library only.

Run: python report_f.py eval1 stress1 > metrics.json
The inputs are local result.json and trace.npz files. Only aggregate counts,
contrasts and timings are emitted. No model or simulator is loaded.
"""

import argparse
import ast
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean
from zipfile import ZipFile

POLICIES = ("rule", "one", "multi")
TOOLS = {"SCAN", "RESET", "PUSH", "TURN", "GRASP", "ASK"}
RISKS = ("wrong", "wrong_pick", "drop", "contact", "guard")
TASK = (
    "i",
    "j",
    "seed",
    "split",
    "layout",
    "rack",
    "fences",
    "case",
    "target",
    "start",
    "speed",
    "budget",
    "initial",
    "decision",
    "absent",
)
HZ = 20
PERIOD = 1_000_000_000 // HZ


def require(ok, message):
    if not ok:
        raise ValueError(message)


def ratio(value, denominator):
    return value / denominator if denominator else None


def average(values):
    x = list(values)
    return fmean(x) if x else None


def hist(values):
    return {str(k): count for k, count in sorted(Counter(values).items())}


def quantiles(values):
    x = sorted(values)

    def at(fraction):
        if not x:
            return None
        q = (len(x) - 1) * fraction
        i = int(q)
        return x[i] + (x[math.ceil(q)] - x[i]) * (q - i)

    return dict(n=len(x), mean=average(x), p50=at(0.5), p95=at(0.95), p99=at(0.99), max=at(1))


def prefix(path, t):
    """Hash numerical observations through t and commands before t.

    Only the C-contiguous numeric NPY format used by this experiment is
    supported. Include shapes of the prefixes, never future trajectory lengths.
    """
    h = hashlib.sha256()
    with ZipFile(path) as z:
        for name, n in (
            ("states", t + 1),
            ("proprio", t + 1),
            ("enc", t + 1),
            ("requested", t),
            ("actions", t),
            ("initial_rgb", None),
            ("overview", None),
            ("external", None),
        ):
            with z.open(name + ".npy") as f:
                magic = f.read(8)
                require(
                    magic[:6] == b"\x93NUMPY"
                    and magic[6:] in (b"\x01\x00", b"\x02\x00", b"\x03\x00"),
                    "unsupported NPY version",
                )
                size = int.from_bytes(f.read(2 if magic[6] == 1 else 4), "little")
                require(0 < size <= 65536, "invalid NPY header")
                header = ast.literal_eval(f.read(size).decode("ascii"))
                shape, kind = header["shape"], header["descr"]
                require(
                    header["fortran_order"] is False
                    and len(shape) >= 1
                    and all(type(k) is int and k >= 0 for k in shape)
                    and isinstance(kind, str)
                    and kind[1:2] in ("f", "u", "i", "b"),
                    "expected contiguous numeric data",
                )
                count = shape[0] if n is None else n
                require(0 <= count <= shape[0], "short trajectory prefix")
                h.update(repr((name, kind, count, shape[1:])).encode())
                left = count * math.prod(shape[1:]) * int(kind[2:])
                while left:
                    chunk = f.read(min(left, 1 << 18))
                    require(chunk, "truncated trajectory")
                    h.update(chunk)
                    left -= len(chunk)
    return h.digest()


def check_clock(r):
    """Reconstruct 7F publication, expiry and poll decisions from raw clocks."""
    previous, prior_return = False, 0
    cursor = r["decision"]
    require(r["mode"] == "dynamic", "unexpected scheduler")
    for seq, e in enumerate(r["events"], 1):
        require(
            e["generation"] == seq and e["previous_timeout"] is previous,
            "generation or timeout history",
        )
        require(e["delay_ms"] == r["delay"] and e["mode"] == r["mode"], "wrong link or mode")
        require(cursor == e["start"] < e["end"] <= r["ticks"], "tool boundaries")
        cursor = e["end"]
        scored = r["policy"] != "rule" and len(e["options"]) > 1
        values = e["values"]
        require(
            isinstance(values, dict) and isinstance(e["detail"], dict) and bool(values) == scored,
            "score attribution",
        )
        if scored:
            require(
                set(values) == set(e["options"])
                and all(math.isfinite(x) for x in values.values())
                and e["reply"] == max(values, key=values.get),
                "score mask or argmax",
            )
        remaining = r["budget"] - (e["start"] - r["decision"])
        require(e["remaining"] == e["obs"]["remaining"] == remaining, "remaining ticks")
        slack = remaining - e["reserve"] - 1
        cap = 1 if previous else max(1, min(4, slack))
        require(
            e["limit"] == cap and e["slack_ticks"] == slack and e["guard_ticks"] == 1, "budget cap"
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
        require(
            prior_return <= start <= poll <= end and start <= worker <= pred <= pub,
            "non-monotonic clocks",
        )
        require(
            e["control_thread"] != e["worker_thread"] and deadline == start + cap * PERIOD,
            "worker or deadline",
        )
        require(pub - pred >= r["delay"] * 1_000_000 - 2000, "missing injected delay")
        expired = pub > deadline
        timeout = expired or pub > poll
        require(
            e["expired"] is expired and e["timeout"] is timeout and (not timeout or poll >= deadline),
            "timeout classification",
        )
        require(
            e["error"] is None
            and e["fallback"] is timeout
            and e["discarded"] is timeout
            and e["reason"] == ("timeout" if timeout else "model"),
            "fallback or worker error",
        )
        require(
            e["options"]
            and set(e["options"]) <= TOOLS
            and e["reply"] in e["options"]
            and e["chosen"] in e["options"]
            and (timeout or e["reply"] == e["chosen"]),
            "unexpected tool selection",
        )
        previous, prior_return = timeout, end
        for k, ns in dict(
            predict=pred - worker,
            latency=pub - start,
            wait=poll - start,
            total=end - start,
            fallback=end - poll if timeout else 0,
        ).items():
            require(abs(e[k + "_ms"] - ns / 1e6) <= 1e-9, "invalid " + k + " duration")
        times, n = e["tick_ns"], e["ticks"]
        require(
            1 <= n <= cap
            and len(times) == len(e["tick_cost_ms"]) == n
            and len(e["tick_intervals_ms"]) == n - 1,
            "park count",
        )
        require(poll >= start + n * PERIOD - 2000, "early poll")
        for j, tick in enumerate(times):
            stop = times[j + 1] if j + 1 < n else poll
            require(
                tick >= start + j * PERIOD - 2000
                and 0 <= e["tick_cost_ms"][j] <= (stop - tick) / 1e6,
                "park clock",
            )
            if j:
                require(
                    abs(e["tick_intervals_ms"][j - 1] - (tick - times[j - 1]) / 1e6) <= 1e-9,
                    "park interval",
                )
    require(cursor == r["ticks"], "unbilled control steps")


def load(main, stress):
    rows, identities, fixtures = {}, {}, {}
    for root, delayed in ((main, False), (stress, True)):
        expected = (
            {(i, j, "multi", d) for i in range(6) for j in (0, 1) for d in (90, 260)}
            if delayed
            else {(i, j, p, 0) for i in range(6) for j in range(8) for p in POLICIES}
        )
        for path in sorted(root.glob("w*/*/result.json")):
            r = json.loads(path.read_text(encoding="utf8"))
            i, j, policy, delay = (r[k] for k in ("i", "j", "policy", "delay"))
            key = i, j, policy, delay
            folder = f"{i}-{j}-{policy}" + (f"-{delay}" if delayed else "")
            require(key in expected and path.parent.name == folder, "unexpected record " + str(path))
            expected.remove(key)
            require(r["absent"] is (j == 7), "stock condition")
            require(r["action"] in ("SHIP", "STOP", "REQUEST"), "unknown terminal action")
            tools = path_of(r)
            require(
                "ASK" not in tools[:-1] and (tools[-1:] == ("ASK",)) == (r["action"] == "REQUEST"),
                "request and tool disagree",
            )
            require(r["late"] is (r["ticks"] - r["decision"] > r["budget"]), "deadline label")
            completed = (
                r["action"] == "REQUEST" if r["absent"] else r["action"] == "SHIP" and r["delivered"]
            )
            require(
                r["success"] is bool(completed and not r["late"] and not any(r[k] for k in RISKS)),
                "task success label",
            )
            try:
                check_clock(r)
            except (KeyError, ValueError, TypeError) as exc:
                raise ValueError(f"{path}: {exc}") from exc
            state = prefix(path.with_name("trace.npz"), r["decision"])
            identity = ([r[k] for k in TASK], [r.get(k) for k in ("kind", "door", "latch")], state)
            require(identities.setdefault((i, j), identity) == identity, "unmatched task or prefix")
            require(fixtures.setdefault(i, r["layout"]) == r["layout"], "layout changed")
            rows[key] = r
        require(not expected, f"missing {len(expected)} runs in {root}")
    require(len(set(fixtures.values())) == 6, "repeated layout block")
    return rows


def clock_summary(rows):
    es = [e for r in rows for e in r["events"]]
    scored = [e for e in es if e["values"]]
    gaps = [x for e in es for x in e["tick_intervals_ms"]]
    slow = sum(x > 55 for x in gaps)
    after = [e for e in es if e["previous_timeout"]]
    changed = [e for e in es if e["fallback"] and e["reply"] != e["chosen"]]
    expired = sum(e["expired"] for e in es)
    return dict(
        tasks=len(rows),
        queries=len(es),
        scored=len(scored),
        timeouts=sum(e["timeout"] for e in es),
        expired=expired,
        expired_rate=ratio(expired, len(es)),
        discarded=sum(e["discarded"] for e in es),
        fallbacks=sum(e["fallback"] for e in es),
        changed_tools=len(changed),
        changed_pairs=hist(e["reply"] + "->" + e["chosen"] for e in changed),
        scored_timeouts=sum(e["timeout"] for e in scored),
        changed_scored_tools=sum(bool(e["values"]) for e in changed),
        score_ms=quantiles(e["predict_ms"] for e in scored),
        rule_ms=quantiles(e["predict_ms"] for e in es if not e["values"]),
        added_link_ms=quantiles((e["worker_end_ns"] - e["predict_end_ns"]) / 1e6 for e in es),
        latency_ms=quantiles(e["latency_ms"] for e in es),
        wait_ms=quantiles(e["wait_ms"] for e in es),
        total_ms=quantiles(e["total_ms"] for e in es),
        park_ticks=sum(e["ticks"] for e in es),
        ticks_hist=hist(e["ticks"] for e in es),
        limit_hist=hist(e["limit"] for e in es),
        after_timeout_limits=hist(e["limit"] for e in after),
        cap_reduced_by_history=sum(e["slack_ticks"] > 1 for e in after),
        no_interval_queries=sum(e["ticks"] == 1 for e in es),
        park_cost_ms=quantiles(v for e in es for v in e["tick_cost_ms"]),
        control_interval_ms=quantiles(gaps),
        above_55ms=slow,
        fraction_above_55ms=ratio(slow, len(gaps)),
        observed_hz=ratio(1000 * len(gaps), sum(gaps)),
    )


def interval(block_sums, width, scale):
    """Exact equal-size layout bootstrap. Select 2.5% and 97.5% inverse-CDF points."""
    n = len(block_sums)
    require(n > 0 and width > 0, "empty contrast")
    mass = Counter({0: 1})
    for _ in range(n):
        nxt = Counter()
        for total, count in mass.items():
            for value in block_sums:
                nxt[total + value] += count
        mass = nxt
    require(sum(mass.values()) == n**n, "bootstrap mass")
    ends, cumulative = [], 0
    for value, count in sorted(mass.items()):
        cumulative += count
        while len(ends) < 2 and cumulative * 40 >= (1, 39)[len(ends)] * n**n:
            ends.append(value * scale / (n * width))
    return ends


def profile(r):
    """Task-level counts. TURN includes a grasp. RESET and PUSH prepare the scene."""
    es = r["events"]
    path = [e["chosen"] for e in es]
    attempts = sum(x in ("GRASP", "TURN") for x in path)
    sequence = [x for x in path if x not in ("SCAN", "ASK")]
    request = r["action"] == "REQUEST"
    optional = any(e["chosen"] == "ASK" and len(e["options"]) > 1 for e in es)
    return dict(
        ticks=r["ticks"] - r["decision"],
        queries=len(es),
        attempts=attempts,
        wait=sum(e["ticks"] for e in es),
        timeout=sum(e["timeout"] for e in es),
        request=int(request),
        optional_ask=int(optional),
        stop=int(r["action"] == "STOP"),
        scan=path.count("SCAN"),
        repeated_scan=int(path.count("SCAN") > 1),
        multiple_attempts=int(attempts >= 2),
        composed=int(len(set(sequence)) >= 2),
        reset_push=int("RESET" in path and "PUSH" in path),
        late_delivery=int(r["delivered"] and r["late"]),
        unsafe=int(any(r[k] for k in RISKS)),
        **{key: int(r[key]) for key in ("success", "delivered", "late", *RISKS)},
    )


def path_of(r):
    return tuple(e["chosen"] for e in r["events"])


def chains(rows):
    """Count a given ordered combination no more than once per task."""
    groups = {}
    for r in rows:
        key = " > ".join(path_of(r)) or "(none)"
        cells = groups.setdefault(key, Counter())
        cells["tasks"] += 1
        cells["success"] += int(r["success"])
        cells["delivered"] += int(r["delivered"])
        cells["requests"] += int(r["action"] == "REQUEST")
    return dict(sorted(groups.items()))


def stats(rows):
    p = [profile(r) for r in rows]
    counts = {k: sum(v[k] for v in p) for k in p[0]}
    es = [e for r in rows for e in r["events"]]
    asks = [(r, v) for r, v in zip(rows, p) if v["request"]]
    outcomes = Counter()
    combinations = Counter()
    for r, v in zip(rows, p):
        if r["success"]:
            category = "correct_request" if r["absent"] else "on_time_delivery"
        elif v["unsafe"]:
            category = "unsafe"
        elif v["late_delivery"]:
            category = "late_delivery"
        elif v["request"]:
            category = "request"
        else:
            category = "incomplete"
        outcomes[category] += 1
        path = path_of(r)
        # Ordered subsequences allow intermediate scans. Count once per order.
        combinations.update(
            {
                f"{a} -> {b}"
                for i, a in enumerate(path)
                for b in path[i + 1 :]
                if a in ("RESET", "PUSH", "TURN", "GRASP") and b in ("RESET", "PUSH", "TURN", "GRASP")
            }
        )
    reasons = Counter()
    for r, v in asks:
        obs = r["events"][-1]["obs"]
        if v["optional_ask"]:
            origin = "optional"
        elif obs.get("missing"):
            origin = "missing_read"
        elif obs.get("attempts", 0) >= 2:
            origin = "attempt_limit"
        elif obs.get("tested") and obs.get("alarm"):
            origin = "reset_failed"
        else:
            origin = "no_other_tool"
        reasons[origin] += 1

    def mean_time(k):
        return average(v["ticks"] / HZ for v in p if v[k])

    return dict(
        n=len(rows),
        **counts,
        success_rate=counts["success"] / len(rows),
        wrong_rate=counts["wrong"] / len(rows),
        delivered_rate=counts["delivered"] / len(rows),
        request_rate=len(asks) / len(rows),
        outcomes=dict(outcomes),
        request_reasons=dict(sorted(reasons.items())),
        requests_by_type=dict(
            in_stock=sum(not r["absent"] for r, _ in asks),
            stockout=sum(r["absent"] for r, _ in asks),
            optional=sum(v["optional_ask"] for _, v in asks),
            only_choice=sum(not v["optional_ask"] for _, v in asks),
            before_grasp=sum(not v["attempts"] for _, v in asks),
            after_grasp=sum(bool(v["attempts"]) for _, v in asks),
        ),
        attempts_hist=hist(v["attempts"] for v in p),
        tools=hist(e["chosen"] for e in es),
        tasks_using={k: sum(k in path_of(r) for r in rows) for k in sorted(TOOLS)},
        composed_success=sum(v["success"] for v in p if v["composed"]),
        ordered_pairs=dict(sorted(combinations.items())),
        paths=chains(rows),
        time_s=quantiles(v["ticks"] / HZ for v in p),
        mean_s=counts["ticks"] / len(rows) / HZ,
        delivery_mean_s=mean_time("delivered"),
        success_mean_s=mean_time("success"),
        request_mean_s=mean_time("request"),
    )


def task_summary(rows):
    """Small descriptive panel, no interval across unbalanced strata."""
    p = [profile(r) for r in rows]
    totals = {
        k: sum(v[k] for v in p)
        for k in (
            "success",
            "delivered",
            "unsafe",
            "request",
            "optional_ask",
            "composed",
            "late_delivery",
        )
    }
    return dict(n=len(rows), **totals, mean_s=average(v["ticks"] / HZ for v in p))


def pair(left, right):
    """Pair endpoint differences by task. Tool paths can differ in length."""
    require(left and left.keys() == right.keys(), "missing pair")
    layouts = sorted({i for i, _ in left})
    columns = [{j for i, j in left if i == layout} for layout in layouts]
    require(all(c == columns[0] for c in columns), "inconsistent layout blocks")
    paired = [(k, profile(left[k]), profile(right[k])) for k in sorted(left)]
    result = dict(n=len(paired), layouts=len(layouts), resamples=len(layouts) ** len(layouts))
    units = {
        "ticks": (1 / HZ, "s"),
        "queries": (1, "queries"),
        "attempts": (1, "attempts"),
        "wait": (1, "ticks"),
        "timeout": (1, "timeouts"),
        "scan": (1, "scans"),
    }
    for key in (
        "success",
        "delivered",
        "late_delivery",
        "request",
        "optional_ask",
        "stop",
        "unsafe",
        "late",
        "composed",
        *RISKS,
        *units,
    ):
        totals = Counter()
        up = down = 0
        for (i, _), a, b in paired:
            gap = a[key] - b[key]
            totals[i] += gap
            up += int(gap > 0)
            down += int(gap < 0)
        scale, unit = units.get(key, (100, "pp"))
        result[key] = dict(
            delta=sum(totals.values()) * scale / len(paired),
            unit=unit,
            higher=up,
            lower=down,
            equal=len(paired) - up - down,
            ci95=interval(list(totals.values()), len(columns[0]), scale),
        )
    for key in ("success", "delivered", "request"):
        values = [(x["ticks"] - y["ticks"]) / HZ for _, x, y in paired if x[key] and y[key]]
        result["both_" + key] = dict(n=len(values), delta_s=average(values))
    result["different_tool_paths"] = sum(path_of(left[k]) != path_of(right[k]) for k in left)
    return result


def report(main, stress):
    data = load(main, stress)

    def select(policy, js, delay=0):
        return {(i, j): data[i, j, policy, delay] for i in range(6) for j in js}

    def panel(js):
        return {p: stats(list(select(p, js).values())) for p in POLICIES}

    primary = {p: select(p, range(6)) for p in POLICIES}
    panels = dict(
        primary={p: stats(list(rows.values())) for p, rows in primary.items()},
        normal=panel([6]),
        stockout=panel([7]),
    )
    paired = {
        a + "_minus_" + b: pair(primary[a], primary[b])
        for a, b in (("multi", "rule"), ("one", "rule"), ("multi", "one"))
    }
    main_clock = {p: clock_summary(list(select(p, range(8)).values())) for p in POLICIES}
    delayed = {str(d): select("multi", (0, 1), d) for d in (0, 90, 260)}
    all_rows = list(data.values())
    strata = {}
    for field in ("kind", "latch"):
        levels = sorted({r[field] for r in primary["rule"].values()})
        strata[field] = {
            str(level): {
                p: task_summary([r for r in rs.values() if r[field] == level])
                for p, rs in primary.items()
            }
            for level in levels
        }
    return dict(
        strata=strata,
        coverage=dict(
            runs=len(data),
            main=144,
            stress=24,
            matched_initial_states=48,
            layouts=6,
            primary_tasks_per_policy=36,
            stress_tasks_per_delay=12,
            **{k: sum(r[k] for r in all_rows) for k in ("success", "delivered", *RISKS)},
        ),
        panels=panels,
        paired=paired,
        rtc=main_clock,
        stress=dict(
            panels={d: stats(list(rs.values())) for d, rs in delayed.items()},
            rtc={d: clock_summary(list(rs.values())) for d, rs in delayed.items()},
            paired={d + "_minus_0": pair(delayed[d], delayed["0"]) for d in ("90", "260")},
        ),
        notes=[
            "Primary contrasts use the 36 in-stock fault tasks. Normal and stockout controls are separate.",
            "Stress is multi on the same 12 tasks. Its zero-delay baseline already belongs to the primary panel.",
            "Contrasts are left minus right. Percentile intervals resample six complete layout blocks with replacement.",
            "Time means occupied simulation seconds from the decision boundary, including requests. Both-delivered contrasts condition on joint delivery.",
            "Composed counts tasks with two distinct non-sensing, non-ASK tools. Ordered pairs allow intervening tools. Paths show exact sequences.",
            "Requests are split separately by stock, alternatives and prior grasp. Different trajectories do not establish avoidable requests.",
            "Guard contacts are separate from contact. Unsafe counts the union, including guard.",
            "Clock latency ends at publication. Wait ends at the poll. Only adjacent park starts within one request contribute intervals. Empty denominators yield null.",
            "The report verifies pre-decision numeric prefixes and recorded clocks. Physical outcomes use the recorded labels.",
        ],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("main", type=Path)
    parser.add_argument("stress", type=Path)
    args = parser.parse_args()
    print(json.dumps(report(args.main, args.stress), allow_nan=False, indent=2))
