"""Timing and bitwise checks on paired eager/graph outputs."""
import numpy as np
from apprentice.common import require
from apprentice.state import TOOLS, pick
from service.worker import checked
from .scorer import DEFAULT_LENGTHS

ARMS = ("eager", "graph")
PHASES = ("cold", "hot", "sparse")
GAP_NS = 250_000_000


def schedule(lengths):
    cold = {}
    for k, n in lengths.items():
        cold.setdefault(n, k)
    for phase in PHASES:
        keys = cold.values() if phase == "cold" else lengths.keys()
        for i, key in enumerate(keys):
            reverse = (i + int(phase == "sparse")) % 2
            for arm in ARMS[::-1] if reverse else ARMS:
                yield phase, key, arm


def compare(ref, got):
    a, b = [np.asarray([r["logits"] for r in rows], dtype="<f4") for rows in (ref, got)]
    same = a.view("<u4") == b.view("<u4")
    diff = np.abs(a.astype(float) - b.astype(float))
    n = len(ref)
    require(n == len(got) and all(x["key"] == y["key"] for x, y in zip(ref, got, strict=True)),
            "not paired")
    return dict(pairs=n, identical_logits=int(same.sum()), identical_vectors=int(same.all(1).sum()),
                max_abs_error=float(diff.max()), mismatches=[x["key"] for i, x in enumerate(ref)
                                                             if not same[i].all()],
                raw_same=sum(x["raw"] == y["raw"] for x,y in zip(ref,got,strict=True)),
                masked_same=sum(x["masked"] == y["masked"] for x,y in zip(ref,got,strict=True)))


def timing(rows, states):
    ns = np.array([r["received_ns"] - r["begin_ns"] for r in rows], dtype=np.int64)
    with_gap = sum(r["received_ns"] - r["gap_ns"] for r in rows)
    n = len(rows)
    count = sum(r["invalid"] for r in rows)
    def percentile(k):
        return float(np.percentile(ns, k) / 1e6)
    return dict(n=n, p50_ms=percentile(50), p95_ms=percentile(95), max_ms=percentile(100),
                over_50_ms=int((ns > 50_000_000).sum()), over_200_ms=int((ns > 200_000_000).sum()),
                requests_per_service_second=float(1e9 * n / ns.sum()),
                requests_per_second_with_gap=1e9 * n / with_gap,
                preparation_ms=sum(r["ready_ns"] - r["begin_ns"] for r in rows)/1e6,
                raw_invalid=count, raw_invalid_rate=count/n,
                masked_invalid=sum(r["masked"] not in states[r["key"]].choices for r in rows))


def summarize(rows, states, lengths):
    prior = 0
    for record, expected in zip(rows, schedule(lengths), strict=True):
        phase, key, arm = expected
        s = states[key]
        require((record["phase"], record["key"], record["arm"]) == expected
                and record["shape"] == lengths[key] and record["signature"] == s.signature,
                "schedule or input mismatch")
        require(prior <= record["gap_ns"] <= record["begin_ns"] <= record["ready_ns"]
                < record["received_ns"], "clock error")
        if phase == "sparse":
            require(record["begin_ns"] - record["gap_ns"] >= GAP_NS, "short idle time")
        prior = record["received_ns"]
        q = checked(record["logits"])
        require(all(float(np.float32(v)) == v for v in q), "non-float32 scores")
        require(record["raw"] == pick(q, TOOLS) and record["masked"] == pick(q, s.choices)
                and record["invalid"] is (record["raw"] not in s.choices), "dispatch mismatch")
    report, comparisons = {}, {}
    hot = {a: {r["key"]: r for r in rows if r["phase"] == "hot" and r["arm"] == a} for a in ARMS}
    for p in PHASES:
        arms = {a: [r for r in rows if r["phase"] == p and r["arm"] == a] for a in ARMS}
        report[p] = {a: timing(rs, states) for a, rs in arms.items()}
        comparisons[p] = compare(arms["eager"], arms["graph"])
        if p != "hot":
            for a, sub in arms.items():
                comparisons[p + "_versus_hot_" + a] = compare([hot[a][r["key"]] for r in sub], sub)
    verified = all(d["pairs"] == d["identical_vectors"] == d["raw_same"] == d["masked_same"]
                   for d in comparisons.values())
    return dict(timing=report, comparisons=comparisons, bitwise_exact=verified)
