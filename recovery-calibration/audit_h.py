"""Offline verification of 7H calibration, action histories and physical outcomes."""

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import product
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from shared_h import D, G

import audit_g as g
from audit_g import check, same, read
import audit_f as f


def references(x, decision, seed, zero):
    """Use only the four consecutive windows in the pre-decision release."""
    check(type(decision) is int and 12 <= decision < len(x["proprio"]), "reference horizon")
    check(len(zero) == 4 and np.isfinite(zero).all(), "reference offsets")
    check(np.all(x["phases"][decision - 12 : decision] == "release_probe"), "reference phase")
    windows = x["proprio"][decision - 12 : decision + 1 : 3, 7:9]
    check(windows.shape == (5, 2) and np.isfinite(windows).all(), "reference windows")
    widths = np.abs(windows[:, 0] - windows[:, 1])
    return [
        float(
            (widths[k] - widths[k + 1]) * 1000
            + np.random.default_rng([7410, seed, k]).normal(0.0, 4.0)
            + zero[k]
        )
        for k in range(4)
    ]


def corrected(raw, offset, estimate):
    """Correct the continuous displacement before assigning its categorical bin."""
    value = float(raw["delta"] + offset - estimate)
    return dict(raw, delta=value, bin=g.category(value))


@lru_cache(maxsize=1)
def fit():
    with np.load(D / "fit1/model.npz", allow_pickle=False) as z:
        return dict(z)


def posterior_grid(refs, epsilon, scale):
    """Independent log-space calculation of the four reference posteriors."""
    grid = np.arange(-20, 21, dtype=float)
    residual = np.asarray(refs)[:, None] - grid
    likelihood = (
        ((1 - epsilon) / 4) * np.exp(-0.5 * (residual / 4) ** 2)
        + (epsilon / 24) * np.exp(-0.5 * (residual / 24) ** 2)
    )
    logp = np.log(likelihood).cumsum(axis=0) - 0.5 * (grid / scale) ** 2
    p = np.exp(logp - logp.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    mean = p @ grid
    sd = np.sqrt((p * (grid - mean[:, None]) ** 2).sum(axis=1))
    return p[-1], np.column_stack([mean, sd])


def joint(weights, estimate, params):
    """Marginalize ONE common nuisance variable over both receipts before conditioning."""
    from scipy.special import ndtr

    loc = params["mu"][:, :, None] + np.arange(-20, 21) - estimate
    sigma = np.hypot(params["spread"][:, :, None], 4)
    lo, hi = (ndtr((boundary - loc) / sigma) for boundary in (3, 9))
    bins = np.stack([lo, hi - lo, 1 - hi], axis=-1)
    cells = (bins[0] * weights[None, :, None]).transpose(0, 2, 1) @ bins[1]
    cells = np.maximum(cells, 1.0e-12)
    return cells / cells.sum(axis=(1, 2), keepdims=True)


def calibration(arm, refs):
    from sensor_h import calibrate

    cal = calibrate(arm, refs)
    if arm == "robust":
        w, track = posterior_grid(refs, *fit()["params"])
        for key, expected in (
            ("weights", w), ("track", track), ("estimate", track[-1, 0]), ("sd", track[-1, 1])
        ):
            check(
                np.shape(cal[key]) == np.shape(expected)
                and np.allclose(cal[key], expected, atol=1e-12, rtol=0),
                "incorrect calibration " + key,
            )
    elif arm == "mean":
        same(cal, dict(estimate=float(np.mean(refs)), sd=2.0), "mean calibration")
    else:
        check(arm == "raw", "unknown calibration")
        same(cal, dict(estimate=0.0, sd=0.0), "raw calibration")
    return cal


def robust_check(model, visible, signals, scores, detail, cells):
    if not visible["alarm"]:
        b = np.array([1.0, 0, 0])
    elif visible["tested"]:
        b = np.array([0.0, 0, 1])
    else:
        b = np.array(model.prior, dtype=float)
        if len(signals) == 1:
            b *= cells[:, signals[0], :].sum(axis=-1)
        elif len(signals) == 2:
            b *= cells[:, signals[0], signals[1]]
        if visible["attempts"]:
            b[0] *= 1 - float(model.legacy.alarm_close[0])
        b /= b.sum()
    check(
        np.shape(detail["belief"]) == (3,)
        and np.allclose(detail["belief"], b, atol=2e-12, rtol=0),
        "posterior inconsistent with observed bins",
    )
    info = detail["voi"]
    if "PULSE" in scores:
        other = max(v for k, v in scores.items() if k != "PULSE")
        check(
            info["best_without_current_pulse"] == other
            and abs(info["net"] - (scores["PULSE"] - other)) < 1e-12
            and abs(info["information_gain"] - (scores["PULSE"] - info["unread"])) < 1e-12,
            "incorrect information value",
        )
    else:
        check(not info, "unexpected information value")


def query(row, raw, signals, event, model, cells=None):
    """Score again with the reconstructed public history and no continuous hand feedback."""
    from probe_g import sanitize

    g.validate_history(event, raw, signals)
    visible = dict(raw, hand=[])
    same(sanitize(raw, list(signals)), visible, "decision input")
    choices = g.legal(visible, signals, "active")
    same(event["options"], choices, "legal tools")
    scores, detail = {}, {}
    if len(choices) == 1:
        reply = f.rule(visible)
    else:
        scores, detail = model.score(visible, list(signals), "active")
        check(set(scores) == set(choices) and np.isfinite(list(scores.values())).all(), "scores")
        if row["arm"] != "robust":
            g.belief_check(model, visible, signals, scores, detail)
        else:
            robust_check(model, visible, signals, scores, detail, cells)
        reply = max(scores, key=scores.get)
    for k, v in (("values", scores), ("detail", detail)):
        same(event[k], json.loads(json.dumps(v, allow_nan=False)), "recomputed " + k)
    issued = f.rule(visible) if event["fallback"] else reply
    check(
        event["reply"] == reply and event["chosen"] == issued and issued in choices,
        "unexpected tool or fallback",
    )
    return issued


def inspect(path, cfg, signatures=None, query_fn=query):
    """Replay one immutable trajectory, replacing only the 7G sensor driver and score call."""
    from policy_h import controller

    r, x = read(path / "result.json"), g.load(path)
    for key, value in cfg.items():
        same(r[key], value, "assignment." + key)
    ref = references(x, r["decision"], cfg["seed"], cfg["zero"])
    same(r["refs"], ref, "reference receipt")
    cal = calibration(cfg["arm"], ref)
    for field in ("estimate", "sd"):
        same(r[field], cal[field], "calibration." + field)
    same(r["track"], cal.get("track", []), "calibration history")
    check(
        0 <= r["calibration_ms"] < 1000 * r["wall_s"] < np.inf,
        "invalid calibration timing",
    )
    model = controller(cfg["arm"], cal)
    cells = None
    if cfg["arm"] == "robust":
        cells = joint(np.asarray(cal["weights"]), cal["estimate"], fit())
        check(np.array_equal(model.prior, fit()["prior"]), "unexpected prior")
        first = np.asarray(model.first)
        check(
            np.allclose(first[:, :, None] * np.asarray(model.second).transpose(1, 0, 2), cells,
                        atol=1e-12, rtol=0)
            and np.allclose(model.unread_second, cells.sum(axis=1), atol=1e-12, rtol=0),
            "incorrect conditional measurement model",
        )
    original = g.pulse

    def driver(motion, seed, n):
        check(seed == cfg["seed"], "different pulse seed")
        raw = original(motion, seed, n)
        return corrected(raw, cfg["offsets"][n], cal["estimate"])

    with patch.object(g, "pulse", driver), patch.object(g, "load", return_value=x):
        verified = g.inspect(path, model, signatures, query_fn=lambda *args: query_fn(*args, cells))
    same({k: v for k, v in verified.items() if k != "_audit"}, r, "changed record")
    verified["_audit"]["terminal"] = f.prefix(x, r["ticks"], len(x["scans"]))
    return verified


def pairing(rows):
    """Group by physical command history. The derived bins may legitimately differ."""
    physical, refs, finished, readings = [], {}, {}, {}
    counts = Counter()
    for r in rows:
        source = (r["i"], r["j"])
        key = (source, r["condition"])
        same(refs.setdefault(key, r["refs"]), r["refs"], "unmatched reference receipts")
        d = r["_audit"]
        forks, path = [], []
        for (history, t, fingerprint, obs), e in zip(d["forks"], r["events"], strict=True):
            body = {k: v for k, v in obs.items() if k != "signals"}
            forks.append((history, t, fingerprint, body))
            path.append((e["chosen"], e["ticks"]))
            if e["pulse"] is not None:
                signature = (source, tuple(path))
                widths = [e["pulse"][k] for k in ("before", "after")]
                counts["matched_pulses"] += int(signature in readings)
                same(readings.setdefault(signature, widths), widths, "pulse motion changed")
        end = (source, tuple(path))
        counts["matched_terminal"] += int(end in finished)
        same(finished.setdefault(end, d["terminal"]), d["terminal"], "unmatched terminal motion")
        physical.append(dict(r, _audit=dict(d, forks=forks)))
    return dict(**f.pair(physical), reference_panels=len(refs), **counts)


def isolation(plan):
    """Historical permutation names remain in their original split. Geometry must be novel."""
    from design_g import bank, evaluation
    from design_f import TEST

    sources = g.split_keys(plan)
    prior = bank() + evaluation()
    check(
        len(plan) == len(sources["seeds"]) == len(sources["geometry"]) == 60
        and len(sources["racks"]) == 6,
        "reused 7H source",
    )
    check(
        {(r["i"], r["j"]) for r in plan} == {(i, j) for i in range(6) for j in range(10)},
        "incomplete 7H schedule",
    )
    fixtures = {}
    check(
        Counter(r["condition"] for r in plan)
        == dict(minus=16, plus=16, spike=16, normal=6, stockout=6),
        "unbalanced corruption schedule",
    )
    for i in range(6):
        check(
            Counter(r["latch"] for r in plan if r["i"] == i)
            == dict(brief=3, reset=3, hard=2, none=2),
            "unbalanced fault schedule",
        )
    for r in plan:
        i, j = r["i"], r["j"]
        same(r["rack"], fixtures.setdefault(i, r["rack"]), "rack varies within layout")
        check(r["split"] == "test" and r["layout"] == TEST[i], "layout identity")
        condition = r["condition"]
        b = r["offsets"][0]
        check(r["offsets"] == [b, b] and len(r["zero"]) == 4, "invalid driver schedule")
        if condition == "spike":
            delta = sorted(abs(x - b) for x in r["zero"])
            check(4 <= abs(b) <= 9 and np.allclose(delta, [0, 0, 0, 24], atol=1e-12, rtol=0),
                  "invalid spike")
        else:
            check(b == {"plus": 8, "minus": -8}.get(condition, 0) and r["zero"] == [b] * 4,
                  "invalid reference schedule")
        if j < 8:
            check(
                r["condition"] in ("minus", "plus", "spike")
                and r["case"] in ("hidden", "shift")
                and r["latch"] in ("brief", "reset", "hard"),
                "invalid compound order",
            )
        else:
            check(
                r["case"] == ("steady" if j == 8 else "stockout")
                and condition == ("normal" if j == 8 else "stockout") and r["latch"] == "none",
                "invalid control order",
            )
    return dict(
        prior_f=g.old_design(plan),
        prior_g=g.separate(sources, g.split_keys(prior), "7G schedule"),
    )


def archives(signatures):
    """Recheck the G bank and all available historical sources without invoking the simulator."""
    from design_g import bank, evaluation

    plan = bank()
    same(read(G / "bank_plan.json"), plan, "7G calibration plan")
    history, samples = g.bank_evidence(plan)
    result = dict(
        fit_g=g.check_fit(samples),
        fit_h=check_fit(samples),
        overlap={s: g.separate(signatures, history[s], "7G " + s) for s in ("train", "val")},
        previous_f=g.old_archives(signatures),
    )
    if (G / "eval1").is_dir():
        past = defaultdict(set)
        expected = g.assignments(evaluation(), "eval")
        for rel in g.inventory(G / "eval1", expected, False):
            path = G / "eval1" / rel
            old, x = read(path / "result.json"), g.load(path)
            for key, value in expected[rel].items():
                same(old[key], value, "historical assignment." + key)
            check(np.array_equal(x["states"][0, 10:], g.source_key(old)), "7G origin changed")
            g.collect(past, old, x)
        check(len(past["origin"]) == 60, "unexpected historical source count")
        result["overlap"]["previous_test"] = g.separate(signatures, past, "7G evaluation")
    return result


def workers(root, paths, expected, partial):
    scenes = g.workers(root, paths, expected, False, partial)
    fit = g.sha(D / "fit1/model.npz")
    envs = {
        root / rel.parent / f"{expected[rel]['i']}-{expected[rel]['kind']}-env.json"
        for rel in paths
    }
    for path in envs:
        same(read(path)["fit"], fit, "calibration artifact")
    if not partial:
        check(set(root.glob("w*/*-env.json")) == envs, "unexpected scene")
    return scenes


def movements(r):
    """The two physical strokes have already been matched to proprioception by g.inspect."""
    return np.array([1000 * (e["pulse"]["before"] - e["pulse"]["after"])
                     for e in r["events"][:2]])


def variants(samples):
    """Reconstruct the registered six draws per held-out source. These are not new orders."""
    for r, rel in samples:
        with np.load(G / "bank1" / rel / "trace.npz", allow_pickle=False) as z:
            x = {k: z[k] for k in ("phases", "proprio")}
        label = ("brief", "reset", "hard").index(r["latch"])
        for j in range(6):
            rng = np.random.default_rng([132818, j, r["seed"]])
            offset = float(rng.uniform(-12, 12)) if j else 0.0
            zero = [offset] * 4
            if j >= 3:
                zero[int(rng.integers(4))] += float(rng.choice([-1, 1]) * rng.uniform(15, 32))
            refs = references(x, r["decision"], r["seed"] + 1000 * j, zero)
            yield label, refs, movements(r) + offset + rng.normal(0, 4, 2), offset


def metrics(records, params, fitted):
    costs, errors, residuals = [], [], []
    for label, refs, pulse, offset in records:
        weights, track = posterior_grid(refs, *params)
        est = track[-1, 0]
        cells = joint(weights, est, fitted)
        y, z = map(g.category, pulse - est)
        for likelihood in (cells[:, y].sum(axis=1), cells[:, y, z]):
            p = fitted["prior"] * likelihood
            p /= p.sum()
            costs.append(-np.log(p[label]))
            residuals.append(((p - np.eye(3)[label]) ** 2).sum())
        errors.append(abs(offset - est))
    return dict(nll=np.mean(costs), mae=np.mean(errors), brier=np.mean(residuals))


def check_fit(samples):
    """Validate the fit against the hash-verified G bank, with an independent grid search."""
    same(read(D / "fit1/ledger.json"), read(G / "fit1/ledger.json"), "7H source ledger")
    history = read(D / "fit1/history.json")
    same(history["sha256"], g.sha(D / "fit1/model.npz"), "7H trained weights")
    train = [r for r, _ in samples["train"]]
    records = list(variants(samples["val"]))
    sizes = dict(train=len(train), validation=len(samples["val"]), variants=len(records))
    same(sizes, dict(train=96, validation=32, variants=192), "bank sizes")
    same(sizes, {k: history[k] for k in sizes}, "7H fit sizes")
    strokes = np.stack(list(map(movements, train)))
    labels = np.array([("brief", "reset", "hard").index(r["latch"]) for r in train])
    recovered = {"prior": np.bincount(labels) / len(train)}
    samples_by_class = [strokes[labels == 0], strokes[labels > 0], strokes[labels > 0]]
    for key, fn in (("mu", np.mean), ("spread", np.std)):
        recovered[key] = np.column_stack([fn(s, axis=0) for s in samples_by_class])
        check(np.isfinite(recovered[key]).all(), "invalid " + key)
    grid = list(product((0.01, 0.08, 0.20), (6.0, 12.0, 24.0)))
    same([c["params"] for c in history["candidates"]], list(map(list, grid)), "parameter search")
    errors, losses = [], []
    for p, claimed in zip(grid, history["candidates"]):
        result = metrics(records, p, recovered)
        errors.extend(float(abs(claimed[k] - v)) for k, v in result.items())
        losses.append(result["nll"])
    check(np.isfinite(errors).all() and max(errors) < 1e-12, "incorrect validation metrics")
    idx = int(np.argmin(losses))
    same(history["best"], history["candidates"][idx], "validation selection")
    recovered["params"] = np.asarray(grid[idx])
    check(
        set(recovered) == set(fit()) and all(np.array_equal(fit()[k], v) for k, v in recovered.items()),
        "incorrect calibration fit",
    )
    return dict(**sizes, candidates=len(grid), selected=list(grid[idx]),
                exact_arrays=len(recovered), max_metric_error=max(errors))


def schedule(plan, stage):
    """Enumerate the expected panels independently of randomized run order."""
    from design_h import assignments

    target = {}
    for r in plan:
        i, j = r["i"], r["j"]
        if stage == "stress":
            trials = [(r, "robust", delay) for delay in (90, 260)] if j < 2 else []
        else:
            trials = [(r, a, 0) for a in ("raw", "robust")]
            if j < 8:
                clean = dict(r, condition="clean", zero=[0.0] * 4, offsets=[0.0] * 2)
                trials.extend([(r, "mean", 0), (clean, "raw", 0), (clean, "robust", 0)])
        for source, arm, wait in trials:
            rel = Path(f"w{(i + 2 * j) % 4}/{i}-{j}-{source['condition']}-{arm}-{wait}")
            check(rel not in target, "duplicate schedule entry")
            target[rel] = dict(source, arm=arm, delay=wait, mode="dynamic", policy="active", branch=None)
    check(len(target) == {"eval": 264, "stress": 24}[stage], "panel size")
    same({str(k): v for k, v in assignments(stage).items()},
         {str(k): v for k, v in target.items()}, "registered assignments")
    return target


def delayed(rows, plan):
    """Match stressed runs with the independently checked, zero-delay primary arm."""
    keys = {(r["i"], r["j"]) for r in rows}
    parents = {}
    for rel, cfg in schedule(plan, "eval").items():
        key = cfg["i"], cfg["j"]
        if key in keys and cfg["arm"] == "robust" and cfg["condition"] != "clean":
            parents[key] = inspect(D / "eval1" / rel, cfg)
    check(set(parents) == keys, "missing zero-delay reference")
    for row in rows:
        parent = parents[row["i"], row["j"]]
        for name in ("estimate", "sd", "track", "refs"):
            same(row[name], parent[name], "delay changed " + name)
        for name in ("values", "detail", "reply", "options", "obs", "signals"):
            same(row["events"][0][name], parent["events"][0][name], "initial prediction." + name)
    return pairing(rows + list(parents.values()))


def audit(stage, partial=False):
    from design_h import evaluation

    plan = read(D / "test_plan.json")
    same(plan, evaluation(), "test design")
    design = isolation(plan)
    expected = schedule(plan, stage)
    root = D / (stage + "1")
    paths = g.inventory(root, expected, partial)
    scenes = workers(root, paths, expected, partial)
    signatures = defaultdict(set)
    rows = []
    for rel in paths:
        try:
            rows.append(inspect(root / rel, expected[rel], signatures))
        except Exception as exc:
            raise ValueError(f"{rel}: {exc}") from exc
    report = dict(
        stage=stage, partial=partial, scenes=scenes, design=design,
        pairing=pairing(rows), coverage=g.coverage(rows),
        reference_intervals=4 * len(rows),
        conditions=dict(Counter(r["condition"] for r in rows)),
        arms=dict(Counter(r["arm"] for r in rows)),
    )
    if not partial:
        report["archives"] = archives(signatures)
        if stage == "stress":
            report["with_zero_delay"] = delayed(rows, plan)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("eval", "stress"))
    parser.add_argument("--partial", action="store_true", help="skip unfinished rows and archive checks")
    args = parser.parse_args()
    print(json.dumps(audit(args.stage, args.partial), indent=2, allow_nan=False))
