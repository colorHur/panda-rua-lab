"""Recompute aggregate 7H metrics from local logs. No policy or simulator is loaded."""

import json
import math
from functools import lru_cache

import numpy as np

from shared_h import D
import report_g as g
from report_f import average, clock_summary, hist, quantiles, require


ARMS = ("raw", "mean", "robust")
CONDITIONS = ("minus", "plus", "spike")
CONTROL = ("raw", "robust")
CONTRASTS = (("robust", "raw"), ("robust", "mean"), ("mean", "raw"))


def load(root=D):
    """Bind both archives to their schedules, then verify physical labels and clocks."""
    from design_h import assignments

    rows = []
    for stage, n in (("eval", 264), ("stress", 24)):
        plan = assignments(stage)
        folder = root / (stage + "1")
        require(len(plan) == n, "assignment count for " + stage)
        for file in ("result.json", "trace.npz"):
            paths = {x.parent.relative_to(folder) for x in folder.glob("w*/*/" + file)}
            require(paths == set(plan), "missing or unexpected " + stage + " " + file)
        for rel, cfg in sorted(plan.items()):
            path = folder / rel
            try:
                row = json.loads((path / "result.json").read_text(encoding="utf8"))
                require(all(k in row and row[k] == v for k, v in cfg.items()), "assignment")
                require(bool(row["delay"]) == (stage == "stress"), "delay cohort")
                with np.load(path / "trace.npz", allow_pickle=False) as z:
                    g.evidence(row, dict(z))
            except (KeyError, ValueError, TypeError) as exc:
                raise ValueError(f"{stage} {rel}: {exc}") from exc
            rows.append(row)
    return rows


def calibration(rows):
    """One pre-pulse forecast per assigned order, including orders with no pulse."""
    errors = [r["estimate"] - r["offsets"][0] for r in rows]
    require(errors and all(math.isfinite(v) for v in errors), "invalid calibration errors")
    return dict(
        n=len(errors),
        bias_mm=average(errors),
        mae_mm=average(abs(e) for e in errors),
        rmse_mm=math.sqrt(average(e * e for e in errors)),
        mean_sd_mm=average(r["sd"] for r in rows),
    )


def group(rows):
    """One observation per task and arm in each panel, with matched sensor draws."""
    groups = {
        name: {arm: {} for arm in arms}
        for name, arms in (
            ("primary", ARMS), ("clean", CONTROL), ("normal", CONTROL),
            ("stockout", CONTROL), ("stress", ("90", "260")),
        )
    }
    origins, draws = {}, {}
    for r in rows:
        i, j, arm, offset, delay = (r[k] for k in ("i", "j", "arm", "condition", "delay"))
        key = (i, j)
        require(r["policy"] == "active" and r["mode"] == "dynamic" and r["branch"] is None,
                "unexpected policy or branch")
        require(r["absent"] is (j == 9), "stock label")
        require(len(r["offsets"]) == 2 and len(r["refs"]) == 4, "sensor lengths")
        numbers = [r["estimate"], r["sd"], *r["refs"], *r["offsets"]]
        require(all(type(v) in (int, float) and math.isfinite(v) for v in numbers)
                and r["sd"] >= 0 and (arm != "raw" or r["estimate"] == 0), "invalid sensor data")
        if delay:
            require(arm == "robust" and j < 2 and offset in CONDITIONS, "stress assignment")
            name, arm = "stress", str(delay)
        elif j < 8:
            require(offset in (*CONDITIONS, "clean"), "unknown fault condition")
            name = "clean" if offset == "clean" else "primary"
        else:
            name = "normal" if j == 8 else "stockout"
            require(offset == name, "mismatched control condition")
        require(arm in groups[name] and key not in groups[name][arm], "unknown or duplicate arm")
        groups[name][arm][key] = r
        initial = (r["seed"], r["layout"], r["case"], r["latch"], r["target"],
                   r["budget"], r["events"][0]["_pre"], r["_initial"])
        require(origins.setdefault(key, initial) == initial, "mismatched task or initial evidence")
        condition_key = ("primary" if name == "stress" else name, key)
        draw = (offset, r["refs"], r["offsets"])
        require(draws.setdefault(condition_key, draw) == draw, "different paired sensor draws")
    for name, js in (("primary", range(8)), ("clean", range(8)), ("normal", [8]),
                     ("stockout", [9]), ("stress", range(2))):
        expected = {(i, j) for i in range(6) for j in js}
        require(all(set(rs) == expected for rs in groups[name].values()), "coverage " + name)
    require(len({v[-1] for v in origins.values()}) == len({v[0] for v in origins.values()}) == 60,
            "reused order or physical prefix")
    layouts = [{v[1] for (k, _), v in origins.items() if k == i} for i in range(6)]
    require(all(len(s) == 1 for s in layouts) and len(set.union(*layouts)) == 6, "layout blocks")
    for key, zero in groups["primary"]["robust"].items():
        if key[1] >= 2:
            continue
        for delayed in groups["stress"].values():
            require(all(zero[k] == delayed[key][k] for k in ("estimate", "sd")),
                    "stress calibration changed")
    return groups


def first_read(row):
    """Return only a timely pair of forecasts spanning the first PULSE."""
    es = row["events"]
    for index, e in enumerate(es):
        if e["chosen"] in {"RESET", "GRASP", "TURN"}:
            break
        if e["chosen"] != "PULSE":
            continue
        if index + 1 == len(es):
            break
        nxt = es[index + 1]
        require(not e["signals"] and nxt["signals"] == [e["pulse"]["bin"]], "pulse chronology")
        if any(q["timeout"] or not q["values"] or "belief" not in q["detail"] for q in (e, nxt)):
            break
        # The final physical prefix includes release, but no command from the
        # subsequent decision. Its signal may differ because of calibration.
        prefix = (e["_pre"], nxt["_pre"][0])
        return prefix, e["pulse"]["bin"], g.losses(e, row["latch"]), g.losses(nxt, row["latch"])
    return None


def joint_probe(left, right):
    """Separate changes in which tasks were probed from posterior quality."""
    require(left.keys() == right.keys(), "unpaired diagnostic orders")
    both = []
    for key in sorted(left):
        require(left[key]["_initial"] == right[key]["_initial"], "unmatched diagnostic order")
        x, y = first_read(left[key]), first_read(right[key])
        if x is not None and y is not None:
            both.append((x, y))
    matched = [(x, y) for x, y in both if x[0] == y[0]]

    def score(k):
        return dict(
            left_prior=average(x[2][k] for x, _ in matched),
            right_prior=average(y[2][k] for _, y in matched),
            left_posterior=average(x[3][k] for x, _ in matched),
            right_posterior=average(y[3][k] for _, y in matched),
            delta=average(x[3][k] - y[3][k] for x, y in matched),
        )

    return dict(orders=len(left), both_scored=len(both), n=len(matched),
                changed_bin=sum(x[1] != y[1] for x, y in matched),
                brier=score(0), ready_brier=score(1))


@lru_cache(maxsize=6)
def draws(n):
    """All ordered block draws, shared by both arms of each contrast."""
    require(1 <= n <= 6, "unexpected number of blocks")
    return np.indices((n,) * n, dtype=np.int8).reshape(n, -1).T


def error_pair(left, right):
    """Recompute nonlinear RMSE separately for each arm in each paired resample."""
    require(left and left.keys() == right.keys(), "missing calibration pair")
    blocks = sorted({i for i, _ in left})
    keys = [[k for k in sorted(left) if k[0] == i] for i in blocks]
    require(len({len(b) for b in keys}) == 1, "unequal calibration block widths")

    def errors(rows):
        return np.asarray([[rows[k]["estimate"] - rows[k]["offsets"][0] for k in block]
                           for block in keys], dtype=float)

    a, b = errors(left), errors(right)
    ids = draws(len(blocks))

    def contrast(x, y, fn):
        gap = fn(x[ids].mean(1)) - fn(y[ids].mean(1))
        ends = np.quantile(gap, [.025, .975], method="inverted_cdf")
        return dict(delta=float(fn(x.mean()) - fn(y.mean())), ci95=ends.tolist(), unit="mm")

    return dict(mae_mm=contrast(abs(a).mean(1), abs(b).mean(1), lambda z: z),
                rmse_mm=contrast((a*a).mean(1), (b*b).mean(1), np.sqrt))


def compare(left, right):
    return dict(**g.pair(left, right), **error_pair(left, right), joint_probe=joint_probe(left, right))


def rtc(rows):
    es = [e for r in rows for e in r["events"]]
    timeouts = [sum(e["timeout"] for e in r["events"]) for r in rows]
    setup = [r["calibration_ms"] for r in rows]
    require(all(math.isfinite(t) and t >= 0 for t in setup), "invalid calibration time")
    return dict(**clock_summary(rows), timeout_orders=sum(n > 0 for n in timeouts),
                calibration_ms=quantiles(setup),
                timeouts_per_order=hist(timeouts),
                timeout_proposals=hist(e["reply"] for e in es if e["timeout"]),
                timeout_executions=hist(e["chosen"] for e in es if e["timeout"]))


def strata(primary, field):
    """Descriptive panels only. Per-condition layout counts need not be equal."""
    result = {}
    for value in sorted({r[field] for r in primary["raw"].values()}):
        panel = result[str(value)] = {}
        for arm, tasks in primary.items():
            rows = [r for r in tasks.values() if r[field] == value]
            diag = g.diagnostic(rows)
            panel[arm] = dict(
                **g.compact(rows),
                wrong=sum(r["wrong"] for r in rows),
                calibration=calibration(rows),
                probe=dict(n=diag["n"], brier=diag["brier"], ready_brier=diag["ready_brier"]),
            )
    return result


def summarize(rows):
    groups = group(rows)
    primary, clean = groups["primary"], groups["clean"]
    require(set(r["condition"] for r in primary["raw"].values()) == set(CONDITIONS),
            "missing corruption condition")
    panels = {name: {p: g.stats(list(rs.values())) for p, rs in arms.items()}
              for name, arms in groups.items() if name != "stress"}
    paired = {a + "_minus_" + b: compare(primary[a], primary[b]) for a, b in CONTRASTS}
    baseline = {k: r for k, r in primary["robust"].items() if k[1] < 2}
    stress = {"0": baseline, **groups["stress"]}
    return dict(
        coverage=dict(
            runs=len(rows), distinct_orders=60, layouts=6, primary_orders=48,
            primary_runs=144, clean_runs=96, normal_runs=12, stockout_runs=12,
            stress_runs=24, stress_orders_per_delay=12,
            conditions=hist(r["condition"] for r in primary["raw"].values()),
            latches=hist(r["latch"] for r in primary["raw"].values()),
        ),
        panels=panels,
        paired=paired,
        clean_paired={"robust_minus_raw": compare(clean["robust"], clean["raw"])},
        shifted_minus_clean={p: compare(primary[p], clean[p]) for p in CONTROL},
        calibration={name: {p: calibration(list(tasks.values())) for p, tasks in groups[name].items()}
                     for name in ("primary", "clean")},
        probe={name: {p: g.diagnostic(list(tasks.values())) for p, tasks in groups[name].items()}
               for name in ("primary", "clean")},
        strata={k: strata(primary, k) for k in ("condition", "latch")},
        rtc={name: {p: rtc(list(rs.values())) for p, rs in arms.items()}
             for name, arms in groups.items() if name != "stress"},
        stress=dict(
            panels={d: g.stats(list(rs.values())) for d, rs in stress.items()},
            rtc={d: rtc(list(rs.values())) for d, rs in stress.items()},
            paired={d + "_minus_0": g.pair(stress[d], baseline) for d in ("90", "260")},
        ),
        notes=[
            "Primary task outcomes use 48 in-stock fault orders per arm. Clean reuses all 48 starts. Normal and stockout controls have six distinct orders each.",
            "Stress uses robust on the same 12 primary orders at each delay. Zero delay is a subset of the main runs.",
            "Contrasts are left minus right, pairing original orders and enumerating all 46656 paired six-layout block draws. The intervals are descriptive. Condition and latch strata show counts without intervals.",
            "Simulated occupancy starts at the decision boundary. Shared success time conditions on both arms succeeding, including safe on-time delivery for in-stock tasks. Ticks in paired contrasts use seconds.",
            "A continuing GRASP or TURN counts as an empty attempt. An order may have several attempts. PULSE does not count as a grasp.",
            "Calibration uses estimate minus first true differential offset in mm for every assigned order, even if no PULSE was executed. RMSE is recomputed within each paired draw.",
            "Brier sums the three squared probability errors. Only timely forecasts immediately before and after a first PULSE preceding any reset or grasp are scored. Each arm selects its own subset.",
            "Joint probes restrict to orders with identical physical histories through the first release and comparable timely forecasts. The posterior delta is left minus right on this intersection.",
            "RTC counts tool queries. Calibration time includes controller setup before the first request and is not charged to simulated occupancy. Single-park queries have no adjacent-tick interval. These wall clocks cannot establish a full-motion servo frequency.",
        ],
    )


def report():
    return summarize(load())


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, allow_nan=False))
