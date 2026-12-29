"""Rebuild 7I sensor evidence, asynchronous releases, motion and outcomes from raw traces.

No simulation, training or parameter changes. The cursor exposes only completed
measurements to a fresh controller. Historical archives are never needed at run time.
"""

import argparse
from collections import Counter, defaultdict
from itertools import permutations
import json
from pathlib import Path

import numpy as np
from shared_i import D, H, G
import audit_h as h
import audit_g as g
import audit_f as f
from audit_f import check, read, same

ARMS = ("h", "fixed", "adaptive")


def isolation(plan):
    """Use only the two permutations outside all 22 prior layout classes."""
    from design_f import TRAIN, VAL, TEST, fixtures
    from design_g import bank, evaluation as old_g
    from design_h import evaluation as old_h

    old = TRAIN + VAL + TEST
    new = {"".join(p) for p in permutations("RGBY")} - set(old)
    check(len(set(old)) == 22 and new == {"YRGB", "RBYG"}, "layout partition")
    check(
        len(plan) == 96
        and {(r["i"], r["j"]) for r in plan} == {(i, j) for i in range(8) for j in range(12)},
        "test schedule incomplete",
    )
    keys = g.split_keys(plan)
    check(
        len(keys["seeds"]) == len(keys["geometry"]) == 96 and len(keys["racks"]) == 8,
        "repeated initial seed, state or rack",
    )
    check({r["layout"] for r in plan} == new, "permutation overlap")
    for i in range(8):
        group = [r for r in plan if r["i"] == i]
        check(group[0]["layout"] == ("YRGB", "RBYG")[i % 2], "rack permutation")
        check(
            all(
                r["split"] == "test"
                and r["layout"] == group[0]["layout"]
                and r["rack"] == group[0]["rack"]
                for r in group
            ),
            "fixture changed",
        )
        main = [r for r in group if r["j"] < 8]
        check(
            Counter(r["condition"] for r in main) == dict(drift=4, reverse=4),
            "unbalanced shift modes",
        )
        check(
            Counter(r["latch"] for r in main) == dict(brief=3, reset=3, hard=2),
            "unbalanced hidden modes",
        )
        check(
            Counter(r["condition"] for r in main if r["j"] < 2) == dict(drift=1, reverse=1),
            "delay subset balance",
        )
        check(
            {r["latch"] for r in group if 8 <= r["j"] <= 9} == {"brief", "reset"},
            "stationary shift controls",
        )
        for r in group:
            profile_check(r)
            same(r["fences"], fixtures(r["rack"], r["kind"]), "fixture geometry")
            j = r["j"]
            if j >= 8:
                same(
                    r["condition"], ("stable", "clean", "normal", "stockout")[j - 8], "control panel"
                )
            if j >= 10:
                check(
                    r["latch"] == "none" and r["case"] == ("steady" if j == 10 else "stockout"),
                    "normal or stockout",
                )
            else:
                check(
                    r["latch"] in ("brief", "reset", "hard") and r["case"] in ("hidden", "shift"),
                    "invalid compound fault",
                )
    return dict(
        racks=len(keys["racks"]),
        origins=len(keys["geometry"]),
        new_permutations=len(new),
        historical_permutations=len(old),
        prior_f=g.old_design(plan),
        prior_g=g.separate(keys, g.split_keys(bank() + old_g()), "7G schedule"),
        prior_h=g.separate(keys, g.split_keys(old_h()), "7H schedule"),
    )


def schedule(plan, stage):
    """Require all arms at all registered delays, irrespective of worker ordering."""
    from design_i import assignments

    check(stage in ("eval", "stress"), "unknown cohort")
    expected = assignments(stage)
    sources = {(r["i"], r["j"]): r for r in plan}
    targets = {
        (i, j, arm, delay)
        for i, j in sources
        if stage == "eval" or j < 2
        for arm in ARMS
        for delay in ((0,) if stage == "eval" else (90, 260))
    }
    check(len(expected) == len(targets) == {"eval": 288, "stress": 96}[stage], "cohort size")
    for rel, cfg in expected.items():
        key = cfg["i"], cfg["j"], cfg["arm"], cfg["delay"]
        check(key in targets, "duplicate or unplanned arm")
        targets.remove(key)
        row = sources[key[:2]]
        same(
            cfg,
            dict(row, arm=key[2], policy="active", branch=None, delay=key[3], mode="dynamic"),
            "assignment",
        )
        i, j, arm, delay = key
        check(rel == Path(f"w{(i + 2 * j) % 4}/{i}-{j}-{arm}-{delay}"), "worker path")
    check(not targets, "missing trials")
    return expected


def gate_check(fit_dir="fit1"):
    """Regenerate training features, then independently solve the six ridge problems."""
    from fit_h import source
    from fit_i import examples

    rows, ledger = source()
    same(ledger, read(D / fit_dir / "ledger.json"), "gate source identity")
    same(ledger, read(G / "fit1/ledger.json"), "shared source ledger")
    metadata = read(D / fit_dir / "history.json")
    same(metadata["sources"], dict(train=96, val=32), "gate source counts")
    path = D / fit_dir / "model.npz"
    same(metadata["sha256"], g.sha(path), "gate artifact identity")
    with np.load(path, allow_pickle=False) as z:
        params = dict(z)
    expected = {a + "_" + k for a in ("measure", "adopt") for k in ("w", "b", "coef")}
    check(set(params) == expected, "gate fields")
    train, val = (list(examples(rows[k])) for k in ("train", "val"))
    check(
        metadata["draws"] == 48
        and len(train) == metadata["train"] == 9216
        and len(val) == metadata["validation"] == 3072,
        "augmented counts",
    )
    y, truth = (np.asarray([v[2] for v in batch]) for batch in (train, val))
    choices, pred, residuals = {}, {}, []
    for i, name in enumerate(("measure", "adopt")):
        rng = np.random.default_rng([7589, i])
        w = rng.normal(0, 1.0, (6 + 4 * i, 192))
        b = rng.uniform(-np.pi, np.pi, 192)
        check(
            np.array_equal(params[name + "_w"], w) and np.array_equal(params[name + "_b"], b),
            "gate basis generation",
        )

        def expand(records, i=i, w=w, b=b):
            data = np.asarray([r[i] for r in records])
            check(
                data.shape == (len(records), w.shape[0]) and np.isfinite(data).all(),
                "gate input dimensions or missing inputs",
            )
            return np.column_stack((np.ones(len(data)), data, np.cos(data @ w + b)))

        x, q = expand(train), expand(val)
        losses, solutions = [], []
        selection = metadata["selection"][name]
        options = [1.0, 10.0, 100.0]
        same([x[1] for x in selection["candidates"]], options, "ridge search space")
        for penalty, (reported, _) in zip(options, selection["candidates"], strict=True):
            # The validation features can score an existing solution, not enter the fit.
            gram = x.T @ x
            gram.flat[:: len(gram) + 1] += penalty
            beta = np.linalg.solve(gram, x.T @ y)
            solutions.append(beta)
            mse = float(np.mean((q @ beta - truth) ** 2))
            residuals.append(abs(mse - reported))
            losses.append(mse)
        best = int(np.argmin(losses))
        same(selection["ridge"], options[best], "held-out ridge selection")
        residuals.extend(
            [
                abs(selection["validation_mse"] - losses[best]),
                abs(selection["constant_mse"] - np.mean((truth - y.mean()) ** 2)),
            ]
        )
        check(
            np.allclose(solutions[best], params[name + "_coef"], atol=1e-10, rtol=0),
            "gate coefficient differs from train-only fit",
        )
        choices[name] = options[best]
        pred[name] = q @ solutions[best]
    same(metadata["price"], 0.035, "diagnostic price")
    original = np.asarray([x[3] for x in val])
    for name in ("never", "fixed", "adaptive"):
        paid = pred["measure"] > 0.035 if name == "adaptive" else np.full(len(val), name == "fixed")
        used = paid & (pred["adopt"] > 0.0) if name == "adaptive" else paid
        scores = metadata["validation_proxy"][name]
        check(
            (scores["paid"], scores["used"]) == (int(paid.sum()), int(used.sum())),
            "validation decisions",
        )
        loss = original - truth * used
        residuals.extend(
            (
                abs(scores["brier"] - loss.mean()),
                abs(scores["penalized"] - (loss + 0.035 * paid).mean()),
            )
        )
    check(np.isfinite(residuals).all() and max(residuals) < 1e-10, "gate validation statistics")
    return dict(
        ledger=len(ledger),
        train=len(train),
        validation=len(val),
        selected=choices,
        max_validation_difference=float(max(residuals)),
    )


def archives(signatures):
    """Check all training and validation records plus any local prior test archives."""
    from design_h import evaluation as old_h

    verified = h.archives(signatures)
    verified["fit_i"] = gate_check()
    root = H / "eval1"
    if root.is_dir():
        plan = old_h()
        expected = h.schedule(plan, "eval")
        past = defaultdict(set)
        for p in g.inventory(root, expected, False):
            row = read(root / p / "result.json")
            for key, value in expected[p].items():
                same(row[key], value, "7H assignment." + key)
            x = g.load(root / p)
            check(np.array_equal(x["states"][0, 10:], g.source_key(row)), "7H origin")
            g.collect(past, row, x)
        check(len(past["origin"]) == len(plan), "7H physical source count")
        verified["previous_h"] = dict(
            checked=True,
            runs=len(expected),
            sources=len(plan),
            overlap=g.separate(signatures, past, "7H evaluation"),
        )
    else:
        verified["previous_h"] = dict(checked=False, reason="archive unavailable")
    return verified


def delayed(rows, plan):
    """Audit the main no-delay counterpart once per source and policy."""
    keys = {(r["i"], r["j"], r["arm"]) for r in rows}
    parents = {}
    for rel, cfg in schedule(plan, "eval").items():
        key = cfg["i"], cfg["j"], cfg["arm"]
        if key in keys:
            parents[key] = inspect(D / "eval1" / rel, cfg)
    check(set(parents) == keys, "missing zero-delay source")
    for row in rows:
        parent = parents[row["i"], row["j"], row["arm"]]
        for name in ("values", "detail", "reply", "options", "obs", "signals"):
            same(row["events"][0][name], parent["events"][0][name], "initial prediction." + name)
    return pairing(rows + list(parents.values()))


def pairing(rows):
    """Pair only through common tool/wait histories. No common future is required."""
    report = h.pairing(rows)
    seen, n = {}, 0
    for row in rows:
        path = []
        for e in row["events"]:
            path.append((e["chosen"], e["ticks"]))
            key = row["i"], row["j"], tuple(path)
            if e["pulse"] is not None:
                # The true offset, physical response, noise and witness must be common.
                item = {k: e["pulse"][k] for k in ("before", "after", "bias", "witness")}
            elif e["recheck"] is not None:
                item = {k: e["recheck"][k] for k in ("refs", "candidate")}
            else:
                continue
            n += int(key in seen)
            same(seen.setdefault(key, item), item, "unpaired diagnostic measurement")
    return dict(report, matched_diagnostic_receipts=n)


def profile_check(row):
    start = row["zero"][0]
    same(row["zero"], [start] * 4, "shared initial offset")
    check(row["at"] in (*range(1, 5), *range(6, 20)), "onset")
    check(
        3 <= row["tail_at"] - row["at"] - row["duration"] <= 13 and abs(row["tail"]) <= 4,
        "secondary disturbance",
    )
    target = row["target_bias"]
    c = row["condition"]
    if c in ("drift", "reverse", "stable"):
        check(5 <= abs(start) <= 10, "initial bias")
    else:
        check(start == 0.0, "spurious bias in control")
    if c == "reverse":
        check(target * start < 0 and 5 <= abs(target) <= 11 and row["duration"] == 1, "reversal")
    elif c == "drift":
        check(
            4 <= row["duration"] <= 15
            and abs(target) <= 16
            and 5 - 1e-12 <= abs(target - start) <= 13 + 1e-12,
            "drift magnitude",
        )
    else:
        check(target == start and row["tail"] == 0.0 and row["duration"] == 1, "control profile")


def drift(row, t):
    """Reconstruct physical-time ramps without calling the instrument driver."""
    value = row["zero"][0]
    for onset, duration, change in (
        (row["at"], row["duration"], row["target_bias"] - value),
        (row["tail_at"], 10, row["tail"]),
    ):
        distance = min(duration, max(0, t + 1 - onset))
        value += change * (distance / duration)
    return value


def difference(x, end, namespace, offset):
    """Three completed ticks. Only the two required aperture measurements are read."""
    check(type(end) is int and 3 <= end < len(x["proprio"]), "reference boundary")
    pair = x["proprio"][[end - 3, end], 7:9]
    check(pair.shape == (2, 2) and np.isfinite(pair).all(), "aperture samples")
    before, after = np.abs(pair[:, 0] - pair[:, 1])
    noise = np.random.default_rng(namespace).normal(0.0, 4.0)
    return float((before - after) * 1000 + offset + noise)


def reference_blocks(x, end, row, n):
    """First two stationary ticks settle the jaws. Then acquire three measurements."""
    check(
        0 <= n < 2 and end >= 11 and np.all(x["phases"][end - 11 : end] == "recheck"),
        "unexpected recheck history",
    )
    values = []
    for idx, t in enumerate((end - 6, end - 3, end)):
        bias = drift(row, t - row["decision"])
        values.append(difference(x, t, [7522, row["seed"], n, idx], bias))
    return values


def observe_pulse(m, row, n, estimate):
    raw = g.pulse(m, row["seed"], n)
    bias = drift(row, m.t - 5 - row["decision"])
    witness = difference(m.x, m.t, [7521, row["seed"], n], drift(row, m.t - row["decision"]))
    receipt = h.corrected(raw, bias, estimate)
    receipt.update(bias=bias, witness=witness, estimate=estimate)
    return raw["delta"] + bias, witness, receipt


def projection(head, fields):
    """Evaluate a gate directly from the frozen feature map, bypassing online inference."""
    from gate_i import load_gate

    z = load_gate()
    p = np.asarray(fields, float)
    nonlinear = np.cos(z[head + "_w"].T @ p + z[head + "_b"])
    return float(np.dot(z[head + "_coef"], np.r_[1.0, p, nonlinear]))


def verify_gain(value, expected):
    if expected is None:
        check(value is None, "fixed retest used adaptive gain")
    else:
        check(np.isfinite(value) and abs(value - expected) < 1.0e-12, "gate prediction")


def gate_decision(arm, obs, fields, gate, base):
    """Verify gain, available slack and cost before the physical recheck exists."""
    same(gate["base"], base, "proposal before recheck")
    minimum = {"free": 144, "rail": 165, "corner": 273}[f.geometry(obs)] if obs["verified"] else 154
    slack = obs["remaining"] - minimum
    gain = None if arm == "fixed" else projection("measure", fields)
    price = 0.035 + 0.12 * max(0.0, min(1.0, (30 - slack) / 30))
    verify_gain(gate["gain"], gain)
    check(slack == gate["slack"] and price == gate["cost"], "gate budget")
    take = arm == "fixed" or (slack >= 12 and gain > price)
    same(gate["take"], take, "recheck choice")
    return "RECHECK" if take else base


def verify_revision(arm, refs, fields, result, old, prior_cells, n):
    """Rebuild the candidate in log space. An accepted second revision cannot change pulse one."""
    weights, track = h.posterior_grid(refs, *h.fit()["params"])
    candidate, sd = map(float, track[-1])
    verify_gain(result["candidate"], candidate)
    verify_gain(result["candidate_sd"], sd)
    x = [*fields, candidate / 9, sd / 3, (candidate - old) / 10, float(np.std(refs)) / 6]
    score = None if arm == "fixed" else projection("adopt", x)
    verify_gain(result["score"], score)
    apply = score is None or score > 0.0
    same(result["applied"], apply, "adoption decision")
    verify_gain(result["estimate"], candidate if apply else old)
    if not apply:
        return prior_cells
    updated = h.joint(weights, candidate, h.fit())
    if n == 2:
        updated = prior_cells.sum(axis=2)[:, :, None] * updated.sum(axis=1)[:, None, :]
    return updated


def query(arm, obs, signals, event, agent, cells, fields):
    """The caller supplies a fresh controller, never the simulator, test ID or future receipts."""
    from probe_g import sanitize

    g.validate_history(event, obs, signals)
    same(agent.signals, signals, "online bins")
    public = sanitize(obs, list(signals))
    same(public, dict(obs, hand=[]), "finger firewall")
    proposed, options, values, detail = agent.proposal(public)
    choices = g.legal(public, signals, "active")
    if len(choices) == 1:
        expected = f.rule(public)
        check(not values and not detail, "forced handoff was scored")
    else:
        check(
            set(values) == set(choices) and np.isfinite(list(values.values())).all(),
            "missing or nonfinite utility",
        )
        h.robust_check(agent.model, public, signals, values, detail, cells)
        expected = max(values, key=values.get)
        if arm != "h" and public["history"][-1:] == ["PULSE"]:
            choices.insert(-1, "RECHECK")
            expected = gate_decision(arm, public, fields, detail["gate"], expected)
        else:
            check("gate" not in detail, "gate read the wrong tool")
    check(expected == proposed, "proposal violates the decision rule")
    same(options, choices, "legal mask and preferred tie order")
    for key, value in (("options", options), ("values", values), ("detail", detail)):
        same(event[key], json.loads(json.dumps(value, allow_nan=False)), "replayed " + key)
    issued = f.rule(public) if event["fallback"] else proposed
    check(
        event["reply"] == proposed
        and event["chosen"] == issued
        and issued in choices
        and proposed in choices,
        "released tool or late reply",
    )
    return issued


def inspect(path, cfg, signatures=None, *, mask_release=False):
    """Replay the complete control ledger, advancing only after the score has been verified."""
    from policy_i import Agent

    row, x = read(path / "result.json"), g.load(path)
    for key, value in cfg.items():
        same(row[key], value, "trial assignment." + key)
    check(1 <= len(row["events"]) <= 8, "empty or overlong episode")
    m, memory, d = g.physics(row, x)
    refs = h.references(x, m.t, row["seed"], row["zero"])
    same(row["refs"], refs, "initial references")
    cal = h.calibration("robust", refs)
    for key in ("estimate", "sd", "track"):
        same(row[key], cal[key], "initial calibration." + key)
    agent = Agent(row["arm"], refs)
    estimate = cal["estimate"]
    check(0 <= row["calibration_ms"] < 1000 * row["wall_s"] < np.inf, "preparation clock")
    cells = h.joint(np.asarray(cal["weights"]), estimate, h.fit())
    sd = cal["sd"]
    fields = None
    action, status, previous = "STOP", "continue", None
    history, signals, forks, codes = [], [], [], []
    for j, e in enumerate(row["events"], 1):
        check(status == "continue" and m.t == e["start"], "non-contiguous control history")
        obs = dict(
            **memory,
            hand=x["proprio"][m.t].tolist(),
            tray=x["enc"][m.t].tolist(),
            remaining=row["budget"] - (m.t - row["decision"]),
            history=list(history),
        )
        f.clock(e, row, j, f.reserve(obs), previous)
        if previous and previous["revision_ms"] is not None:
            check(
                previous["revision_ms"] <= (e["request_ns"] - previous["return_ns"]) / 1.0e6,
                "controller consumed unfinished recalibration",
            )
        tool = query(row["arm"], obs, signals, e, agent, cells, fields)
        forks.append(
            (
                tuple(history),
                m.t,
                f.prefix(x, m.t, memory["scanned"]),
                dict(obs, signals=list(signals)),
            )
        )
        previous = e
        m.issue("decide", x["proprio"][m.t, :3], e["ticks"])
        photo, found, width, pulse, recheck = None, {}, None, None, None
        try:
            if tool == "ASK":
                action, status = "REQUEST", "handoff"
            elif tool == "PULSE":
                raw, witness, pulse = observe_pulse(m, row, len(signals), estimate)
                fields = [
                    estimate / 9,
                    sd / 3,
                    (raw - estimate - 6) / 10,
                    (witness - estimate + 4) / 10,
                    (raw - witness - 10) / 12,
                    float(len(signals)),
                ]
                if mask_release:
                    fields[3:5] = [0.0, 0.0]
                agent.receive(raw, witness)
                same(agent.latest[1], fields, "pre-test features")
                signals.append(pulse["bin"])
            elif tool == "RECHECK":
                check(
                    history[-1:] == ["PULSE"] and signals and row["arm"] != "h",
                    "recheck must immediately follow its own pulse",
                )
                m.issue("recheck", f.PARK, 11)
                measurements = reference_blocks(x, m.t, row, len(signals) - 1)
                recheck = agent.revise(measurements)
                cells = verify_revision(
                    row["arm"], measurements, fields, recheck, estimate, cells, len(signals)
                )
                estimate = recheck["estimate"]
                if recheck["applied"]:
                    sd = recheck["candidate_sd"]
                signals[-1] = g.category(raw - estimate)
            elif tool == "RESET":
                width = m.reset(row)
                memory.update(tested=True, alarm=width > 0.055)
            elif tool == "SCAN":
                photo, found = g.image_receipt(m, row, memory, codes)
            elif tool == "PUSH":
                m.push(memory["xy"])
                memory.update(pushed=True, verified=False)
            else:
                check(
                    tool in ("GRASP", "TURN") and memory["verified"],
                    "grasp without verified position",
                )
                memory["attempts"] += 1
                if m.grab(memory["xy"], tool == "TURN"):
                    action, status = "SHIP", "complete"
                else:
                    memory["alarm"] = True
                width = m.lift_width
        except f.MotionTimeout:
            status = "servo_timeout"
        history.append(tool)
        if tool == "RECHECK":
            check(0 <= e["revision_ms"] < 1000 * row["wall_s"], "invalid revision duration")
        else:
            check(e["revision_ms"] is None, "unpaid revision")
        same(agent.signals, signals, "late or non-causal revision")
        expected = dict(
            photo=photo,
            found=found,
            width=width,
            pulse=pulse,
            recheck=recheck,
            end=m.t,
            status=status,
        )
        for key, value in expected.items():
            same(e[key], value, "tool receipt." + key)
    check(
        status != "continue" and action == row["action"] and status == row["reason"],
        "terminal outcome",
    )
    d.update(m.verify())
    for key, value in f.truth(row, x).items():
        same(row[key], value, "label." + key)
    check(row["absent"] is (row["case"] == "stockout"), "stock status")
    d.update(
        origin=f.digest(x["states"][0]),
        forks=forks,
        signals=signals,
        terminal=f.prefix(x, row["ticks"], len(x["scans"])),
        decoded_codes=len(codes),
        code_errors_over_18mm=sum(v > 18 for v in codes),
        max_code_error_mm=max(codes, default=0.0),
        pad_substeps=int(x["pads"][row["decision"] :].sum()),
        guard_substeps=int(x["guard"][row["decision"] :].sum()),
    )
    row["_audit"] = d
    if signatures is not None:
        g.collect(signatures, row, x)
    return row


def audit(stage, partial=False):
    from design_i import evaluation

    plan = read(D / "test_plan.json")
    same(plan, evaluation(), "test design")
    design = isolation(plan)
    expected = schedule(plan, stage)
    root = D / (stage + "1")
    paths = g.inventory(root, expected, partial)
    scenes = h.workers(root, paths, expected, partial)
    gate = g.sha(D / "fit1/model.npz")
    for rel in paths:
        cfg = expected[rel]
        env = read(root / rel.parent / f"{cfg['i']}-{cfg['kind']}-env.json")
        same(env["gate"], gate, "gate weights")
    signatures = defaultdict(set)
    rows = []
    for rel in paths:
        try:
            rows.append(inspect(root / rel, expected[rel], signatures))
        except Exception as exc:
            raise ValueError(f"{rel}: {exc}") from exc
    repeated = [e for r in rows for e in r["events"] if e["chosen"] == "RECHECK"]
    report = dict(
        stage=stage,
        partial=partial,
        scenes=scenes,
        design=design,
        pairing=pairing(rows),
        coverage=g.coverage(rows),
        physical_racks=len({r["i"] for r in rows}),
        checks=len(repeated),
        recheck_ticks=sum(e["ticks"] + 11 for e in repeated),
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
    parser.add_argument("--partial", action="store_true", help="skip completion and source checks")
    args = parser.parse_args()
    print(json.dumps(audit(args.stage, args.partial), indent=2, allow_nan=False))
