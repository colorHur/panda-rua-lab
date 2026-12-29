"""7G offline verification using recorded sensor data and the public 7F control contract."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
from shared_g import D, F

import audit_f as f
from audit_f import check, same, read
from plan_f import State


def category(mm):
    check(np.isfinite(mm), "nonfinite pulse displacement")
    return int(mm >= 3.0) + int(mm >= 9.0)


def pulse(motion, seed, count):
    """Measure only after the decision wait and before re-opening. No next-step width."""
    check(type(count) is int and 0 <= count < 2, "pulse count")
    start = motion.t
    before = motion.width()
    motion.issue("pulse", f.PARK, 3, 1.0, 0.83)
    after = motion.width()
    movement = (before - after) * 1000
    noise = np.random.default_rng([7409, seed, count]).normal(0.0, 4.0)
    delta = float(movement + noise)
    motion.issue("release_pulse", f.PARK, 5)
    check(motion.t == start + 8, "pulse duration")
    return dict(before=before, after=after, delta=delta, bin=category(delta))


def validate_history(e, obs, signals):
    """The continuous pulse values stay on the diagnostic channel."""
    same(e["obs"], obs, "recorded memory")
    same(e["signals"], list(signals), "available pulse bins")
    check(len(signals) == obs["history"].count("PULSE"), "out-of-order pulse observation")
    check(all(type(x) is int and x in (0, 1, 2) for x in signals), "invalid signal alphabet")


def source_key(cfg):
    """Recreate the source-specific part of the state even without the 7F archive."""
    rng = np.random.default_rng(cfg["seed"])
    rack = np.asarray(cfg["rack"])
    poses = []
    for part in "RGBY":
        xy = rack[cfg["layout"].index(part)] + rng.uniform(-0.005, 0.005, 2)
        half = rng.uniform(-0.05, 0.05) / 2.0
        poses.extend([*xy, 0.821, np.cos(half), 0.0, 0.0, np.sin(half)])
    return np.array([*poses, cfg["start"], *([0.0] * 33), cfg["speed"]], dtype=float)


def split_keys(plan):
    return dict(
        seeds={r["seed"] for r in plan},
        racks={tuple(map(tuple, r["rack"])) for r in plan},
        geometry={f.digest(source_key(r)) for r in plan},
    )


def separate(a, b, name):
    check(a.keys() == b.keys(), "mismatched comparison keys")
    overlap = {k: len(a[k] & b[k]) for k in a}
    check(not any(overlap.values()), name + " overlap " + str([k for k, n in overlap.items() if n]))
    return overlap


def old_design(plan):
    from design_f import bank, evaluation
    from twins_f import cases

    prior = bank() + evaluation() + cases()
    old = split_keys(prior)
    check(len(old["seeds"]) == len(old["geometry"]) == 140, "unexpected 7F source count")
    for r in plan:
        check(
            all(r["split"] == q["split"] for q in prior if r["layout"] == q["layout"]),
            "historical permutation changed split",
        )
    return dict(sources=140, overlap=separate(split_keys(plan), old, "7F schedule"))


def collect(sig, r, x):
    """Compare physical and public evidence at all decision points, with no policy identifier."""
    sig["origin"].add(f.digest(x["states"][0]))
    for e in r["events"]:
        obs = e["obs"]
        sig["physical_prefix"].add(f.prefix(x, e["start"], obs["scanned"]))
        visible = dict(obs, hand=[], signals=e.get("signals", []))
        sig["observation"].add(json.dumps(visible, sort_keys=True, allow_nan=False))
        state = State.read(obs)
        sig["state"].add(state)
        sig["motion"].add(state.motion().tobytes())
        sig["embedding"].add(state.embedding().tobytes())


def inventory(folder, expected, partial):
    paths = {p.parent.relative_to(folder) for p in folder.glob("w*/*/result.json")}
    traces = {p.parent.relative_to(folder) for p in folder.glob("w*/*/trace.npz")}
    check(
        paths and paths <= traces <= expected.keys(),
        "missing or unexpected trial in " + folder.name,
    )
    if not partial:
        check(paths == traces == set(expected), "incomplete cohort in " + folder.name)
    return sorted(paths)


def old_archives(current, root=F):
    """Inspect 7F raw archives when available. The distributed schedules are always checked."""
    from design_f import bank, evaluation
    from twins_f import cases

    result = {}
    for stage, plan in (
        ("bank", bank()),
        ("eval", evaluation()),
        ("stress", evaluation()),
        ("twins", cases()),
    ):
        folder = root / (stage + "1")
        if not folder.is_dir():
            result[stage] = dict(checked=False, reason="archive unavailable")
            continue
        if stage == "twins":
            expected = {}
            for r in plan:
                i, j, latch = r["i"], r["j"], r["latch"]
                for p in ("rule", "one", "multi"):
                    expected[Path(f"w{(i + 2 * j) % 4}/{i}-{j}-{latch}-{p}")] = dict(
                        r, policy=p, branch=None, delay=0, mode="dynamic"
                    )
        else:
            expected = f.assignments(plan, stage)
        past = defaultdict(set)
        for rel in inventory(folder, expected, False):
            row = read(folder / rel / "result.json")
            for field, value in expected[rel].items():
                same(row[field], value, "historical assignment." + field)
            with np.load(folder / rel / "trace.npz", allow_pickle=False) as raw:
                x = dict(raw)
            check(np.array_equal(source_key(row), x["states"][0, 10:]), "wrong historical origin")
            collect(past, row, x)
        n = len({r["seed"] for r in expected.values()})
        check(len(past["origin"]) == n, "reused 7F source")
        result[stage] = dict(
            checked=True,
            runs=len(expected),
            sources=n,
            overlap=separate(current, past, "7F " + stage),
        )
    return result


def physics(row, x):
    check(not row.get("shared"), "physics reuse")
    check(row["latch"] in ("none", "brief", "reset", "hard"), "invalid fault")
    check(np.array_equal(x["states"][0, 10:], source_key(row)), "initial sensor state")
    d = f.sensors(row, x)
    d.update(f.restock(row, x))
    f.images(x, row)
    m = f.Motion(x)
    probe = m.setup(row)
    same(row["probe_width"], probe, "probe width")
    initial = f.identify(x["initial_rgb"])
    check(set(initial) == {"R", "G"}, "initial identification")
    error = max(
        float(np.linalg.norm(x["states"][row["initial"], 10 + i * 7 : 12 + i * 7] - initial[tag]))
        for i, tag in enumerate("RG")
    )
    check(error < 0.018, "initial camera geometry")
    xy = initial[row["target"]]
    hint = f.movement(x["initial_rgb"], x["overview"], xy)
    memory = dict(
        xy=xy,
        fences=row["fences"],
        verified=not row["door"] and hint < 14,
        hint=hint,
        alarm=probe > 0.055,
        pushed=False,
        tested=False,
        scanned=0,
        attempts=0,
        missing=False,
    )
    d.update(probe_alarm=probe > 0.055, max_initial_code_error_mm=error * 1000)
    return m, memory, d


def image_receipt(m, row, memory, errors):
    m.issue("scan", f.PARK, 12)
    idx = memory["scanned"]
    image = m.x["scans"][idx]
    check(np.ptp(image) > 0, "blank scan")
    found = f.identify(image)
    for tag, position in found.items():
        i = "RGBY".index(tag)
        now = m.x["states"][m.t]
        mark = now[10 + 7 * i : 12 + 7 * i] - 0.002 * now[48 + 6 * i : 50 + 6 * i]
        errors.append(float(1000 * np.linalg.norm(mark - position)))
    pos = found.get(row["target"])
    memory.update(scanned=idx + 1, verified=pos is not None, missing=pos is None)
    if pos is not None:
        memory["xy"] = pos
    return idx, found


SAMPLE = ("PULSE", "PULSE", "RESET", "ASK")
POLICIES = ("rule", "multi", "reflex", "blind", "active")


def legal(o, signals, policy):
    choices = f.options(o)
    if (
        policy in ("active", "reflex", "forced")
        and "RESET" in choices
        and not o["attempts"]
        and len(signals) < 2
        and not o["pushed"]
    ):
        choices.insert(-1, "PULSE")
    return choices


def reflex(o, signals, choices):
    if "PULSE" in choices and not signals:
        return "ASK" if o["remaining"] < 154 else "PULSE"
    if signals and signals[-1] == 2 and "RESET" in choices:
        if not o["verified"]:
            return "SCAN"
        zone = f.geometry(o)
        if zone != "corner":
            act, cost = ("GRASP", 144) if zone == "free" else ("TURN", 165)
            if act in choices:
                return act if o["remaining"] >= cost else "ASK"
    return f.rule(o)


def belief_check(model, visible, signals, scores, detail):
    """Reconstruct the posterior independently of the online recursive filter."""
    if not visible["alarm"]:
        expected = [1.0, 0.0, 0.0]
    elif visible["tested"]:
        expected = [0.0, 0.0, 1.0]
    else:
        expected = posterior(model.prior, model.table, signals)
        if visible["attempts"]:
            expected[0] *= 1 - float(model.legacy.alarm_close[0])
            expected /= expected.sum()
    check(
        np.shape(detail["belief"]) == (3,)
        and np.allclose(detail["belief"], expected, rtol=0.0, atol=1.0e-12),
        "belief used unobserved evidence",
    )
    info = detail["voi"]
    if "PULSE" in scores:
        other = max(value for key, value in scores.items() if key != "PULSE")
        check(
            other == info["best_without_current_pulse"]
            and abs(scores["PULSE"] - other - info["net"]) < 1.0e-12
            and abs(scores["PULSE"] - info["unread"] - info["information_gain"]) < 1.0e-12,
            "inconsistent value of information",
        )
    else:
        check(not info, "reported unavailable pulse value")


def query(r, raw, signals, event, model):
    """Do not expose hand feedback or unquantized diagnostic values to the model."""
    from probe_g import sanitize

    validate_history(event, raw, signals)
    visible = dict(raw, hand=[])
    same(sanitize(raw, list(signals)), visible, "observation filter")
    policy = r["policy"]
    choices = legal(visible, signals, policy)
    same(event["options"], choices, "control gate")
    scores, detail = {}, {}
    if policy == "forced":
        pos = len(visible["history"])
        check(r["branch"] == "sample" and pos < len(SAMPLE), "unplanned sensor acquisition")
        reply = SAMPLE[pos]
    elif policy == "reflex":
        reply = reflex(visible, signals, choices)
    elif policy == "rule" or len(choices) == 1:
        reply = f.rule(visible)
    else:
        check(policy in ("multi", "blind", "active"), "unknown scored policy")
        scores, detail = model.score(visible, list(signals), policy)
        check(
            set(scores) == set(choices) and np.isfinite(list(scores.values())).all(),
            "action scores",
        )
        if policy != "multi":
            belief_check(model, visible, signals, scores, detail)
        reply = max(scores, key=scores.get)
    for key, value in (("values", scores), ("detail", detail)):
        same(event[key], json.loads(json.dumps(value, allow_nan=False)), "reconstructed " + key)
    issued = f.rule(visible) if event["fallback"] else reply
    check(
        event["reply"] == reply and event["chosen"] == issued and issued in choices, "released tool"
    )
    return issued


def load(path):
    with np.load(path / "trace.npz", allow_pickle=False) as z:
        return dict(z)


def inspect(path, model=None, signatures=None, query_fn=query):
    """All observations and expected decisions are built before advancing the replay cursor."""
    row, x = read(path / "result.json"), load(path)
    check(1 <= len(row["events"]) <= 8, "empty or overlong episode")
    m, memory, d = physics(row, x)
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
        tool = query_fn(row, obs, signals, e, model)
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
        photo, found, width, receipt = None, {}, None, None
        try:
            if tool == "ASK":
                action, status = "REQUEST", "handoff"
            elif tool == "PULSE":
                receipt = pulse(m, row["seed"], len(signals))
                signals.append(receipt["bin"])
            elif tool == "RESET":
                width = m.reset(row)
                memory.update(tested=True, alarm=width > 0.055)
            elif tool == "SCAN":
                photo, found = image_receipt(m, row, memory, codes)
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
        expected = dict(
            photo=photo, found=found, width=width, pulse=receipt, end=m.t, status=status
        )
        for key, value in expected.items():
            same(e[key], value, "tool receipt." + key)
    check(
        status != "continue" and action == row["action"] and status == row["reason"],
        "terminal outcome",
    )
    if row["branch"] is not None:
        check(tuple(history) == SAMPLE and len(signals) == 2, "incomplete calibration program")
    d.update(m.verify())
    for key, value in f.truth(row, x).items():
        same(row[key], value, "label." + key)
    check(row["absent"] is (row["case"] == "stockout"), "stock status")
    d.update(
        origin=f.digest(x["states"][0]),
        forks=forks,
        signals=signals,
        decoded_codes=len(codes),
        code_errors_over_18mm=sum(v > 18 for v in codes),
        max_code_error_mm=max(codes, default=0.0),
        pad_substeps=int(x["pads"][row["decision"] :].sum()),
        guard_substeps=int(x["guard"][row["decision"] :].sum()),
    )
    row["_audit"] = d
    if signatures is not None:
        collect(signatures, row, x)
    return row


def groups(bank, test):
    from design_f import TRAIN, VAL, TEST

    check(len(set(TRAIN + VAL + TEST)) == 22, "layout group overlap")
    for plan, layouts, width in ((bank, TRAIN + VAL, 8), (test, TEST, 10)):
        check(
            len(plan) == len(layouts) * width
            and {(r["i"], r["j"]) for r in plan}
            == {(i, j) for i in range(len(layouts)) for j in range(width)},
            "missing condition",
        )
        for i, layout in enumerate(layouts):
            current = [r for r in plan if r["i"] == i]
            split = "test" if width == 10 else ("train" if i < 12 else "val")
            check(
                all(
                    r["layout"] == layout
                    and r["split"] == split
                    and r["rack"] == current[0]["rack"]
                    for r in current
                ),
                "wrong source group",
            )
            counts = Counter(r["latch"] for r in current if r["j"] < 8)
            check(counts == dict(brief=3, reset=3, hard=2), "unbalanced hidden conditions")
            if width == 10:
                check(
                    all(
                        (r["case"], r["latch"])
                        == (("steady" if r["j"] == 8 else "stockout"), "none")
                        for r in current
                        if r["j"] >= 8
                    ),
                    "invalid controls",
                )
    keys = split_keys(bank + test)
    check(
        len(keys["seeds"]) == len(keys["geometry"]) == 188 and len(keys["racks"]) == 22,
        "reused physical origin, seed or fixture",
    )


def assignments(plan, stage):
    from design_g import arms, key, POLICIES as public_policies

    check(tuple(public_policies) == POLICIES, "unknown policy set")
    expected = {}
    for r in plan:
        i, j = r["i"], r["j"]
        if stage == "bank":
            schedule = [("forced", "sample", 0)]
        elif stage == "stress":
            schedule = [("active", None, d) for d in (90, 260)] if j < 2 else []
        else:
            schedule = [(p, None, 0) for p in POLICIES]
        check(sorted(schedule) == sorted(arms(r, stage)), "arm schedule")
        worker = (i if stage == "bank" else i + 2 * j) % 4
        for p, branch, delay in schedule:
            name = f"{i}-{j}-{branch or p}" + (f"-{delay}" if delay else "")
            check(name == key(r, stage, p, branch, delay), "episode name")
            path = Path(f"w{worker}/{name}")
            check(path not in expected, "duplicate run")
            expected[path] = dict(
                r, policy=p, branch=branch, delay=delay, mode="static" if branch else "dynamic"
            )
    check(
        len(expected) == {"bank": 128, "eval": 300, "stress": 24}[stage], "incomplete assignments"
    )
    return expected


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def workers(root, paths, expected, train, partial):
    artifacts = dict(
        model=None if train else sha(D / "fit1/model.npz"),
        legacy=None if train else sha(D / "legacy/model.npz"),
    )
    scenes, systems = {}, set()
    for rel in paths:
        cfg = expected[rel]
        i, kind = cfg["i"], cfg["kind"]
        env = read(root / rel.parent / f"{i}-{kind}-env.json")
        for k, v in dict(**artifacts, rack=cfg["rack"], fences=cfg["fences"]).items():
            same(env[k], v, "environment." + k)
        check(
            env["lift"] == "2067777cb8b532e9263dd09fd6448c41cc31224bb27be4a3b734010ae13eb540",
            "robot asset identity",
        )
        check(scenes.setdefault((i, kind), env["scene"]) == env["scene"], "fixture XML changed")
        systems.add(tuple(env[k] for k in ("mujoco", "numpy", "python")))
    check(len(systems) == 1 and len(set(scenes.values())) == len(scenes), "worker configuration")
    if not partial:
        for i in range(4):
            done = read(root / f"w{i}/done.json")
            check(
                done["seconds"] > 0
                and done["rows"] == sum(p.parts[0] == f"w{i}" for p in expected),
                "worker completion",
            )
    return len(scenes)


def coverage(rows):
    report = f.coverage(rows)
    events = [e for r in rows for e in r["events"] if e["pulse"] is not None]
    report.update(
        pulses=len(events),
        pulse_bins=dict(Counter(e["pulse"]["bin"] for e in events)),
        pulse_counts=dict(Counter(len(r["_audit"]["signals"]) for r in rows)),
        pulse_control_steps=sum(e["end"] - e["start"] for e in events),
        pulse_waits=sum(e["ticks"] for e in events),
        first_alarm_disagreements=sum(
            r["_audit"]["probe_alarm"] != (r["latch"] != "none") for r in rows
        ),
    )
    return report


def stress_references(rows):
    """Delayed trials are deliberately paired to the same undelayed physical sources."""
    references = {}
    for r in rows:
        i, j = r["i"], r["j"]
        if (i, j) not in references:
            path = D / "eval1" / f"w{(i + 2 * j) % 4}/{i}-{j}-active"
            main = read(path / "result.json")
            check(
                main["policy"] == "active" and main["delay"] == 0 and main["seed"] == r["seed"],
                "wrong zero-delay reference",
            )
            row = main["events"][0]
            x = load(path)
            references[i, j] = (
                f.digest(x["states"][0]),
                f.prefix(x, main["decision"], 0),
                dict(row["obs"], signals=row["signals"]),
            )
        d = r["_audit"]
        check(
            references[i, j] == (d["origin"], d["forks"][0][2], d["forks"][0][3]),
            "predecision receipt changed under delay",
        )
    return len(references)


def bank_evidence(plan):
    """Re-read all physical calibration sources, independent of any exported fit list."""
    expected = assignments(plan, "bank")
    evidence = defaultdict(lambda: defaultdict(set))
    samples = defaultdict(list)
    inventory(D / "bank1", expected, False)
    for path in expected:
        row = inspect(D / "bank1" / path, signatures=evidence[expected[path]["split"]])
        for field, value in expected[path].items():
            same(row[field], value, "reference source." + field)
        samples[row["split"]].append((row, path))
    check(len(samples["train"]) == 96 and len(samples["val"]) == 32, "physical source counts")
    separate(evidence["train"], evidence["val"], "training and calibration")
    return evidence, samples


def reconstruct(train, alpha):
    """Estimate the pooled emissions independently from two observed bins per source."""
    labels = np.array([row["label"] for row in train])
    bins = np.array([row["signals"] for row in train])
    check(
        bins.shape == (len(train), 2) and np.isin(bins, [0, 1, 2]).all(), "invalid training signals"
    )
    frequencies = np.bincount(labels, minlength=3)
    check(len(frequencies) == 3 and frequencies.min() > 0, "missing hidden mode")
    counts = np.stack(
        [
            [np.bincount(column[mask], minlength=3) for mask in (labels == 0, labels != 0)]
            for column in bins.T
        ]
    )
    smoothed = counts + alpha
    table = smoothed / smoothed.sum(axis=-1, keepdims=True)
    return frequencies / len(train), table[:, [0, 1, 1]], counts


def posterior(prior, table, signals):
    """Direct Bayes formula. No tested or hidden mode reaches this update."""
    weights = np.array(prior, float, copy=True)
    check(len(signals) <= 2, "unexpected number of observations")
    for n, signal in enumerate(signals):
        check(type(signal) is int and signal in (0, 1, 2), "invalid receipt")
        weights *= np.asarray(table)[n, :, signal]
    check(np.isfinite(weights).all() and weights.min() >= 0 and weights.sum() > 0, "posterior mass")
    return weights / weights.sum()


def validation(prior, table, rows):
    scores = []
    target = np.eye(3)[[r["label"] for r in rows]]
    for n in range(3):
        pred = np.stack([posterior(prior, table, r["signals"][:n]) for r in rows])
        scores.append(
            dict(
                n=len(rows),
                log_loss=float(-np.log((pred * target).sum(axis=1)).mean()),
                brier=float(((pred - target) ** 2).sum() / len(rows)),
                ready_brier=float(((pred[:, 0] - target[:, 0]) ** 2).mean()),
            )
        )
    return scores


def check_fit(samples):
    """Rebuild the ledger, selection criterion and chosen emission matrix from raw histories."""
    data, ledger = {}, []
    for split in ("train", "val"):
        data[split] = []
        for row, rel in samples[split]:
            reference = D / "bank1" / rel
            label = ("brief", "reset", "hard").index(row["latch"])
            check(
                (row["events"][2]["width"] > 0.055) == (label == 2), "inconsistent service receipt"
            )
            data[split].append(dict(label=label, signals=row["_audit"]["signals"]))
            ledger.append(
                dict(
                    group=row["i"],
                    split=split,
                    seed=row["seed"],
                    start=row["_audit"]["forks"][0][2],
                    trace=sha(reference / "trace.npz"),
                    result=sha(reference / "result.json"),
                )
            )
        same(read(D / "fit1" / f"{split}.json"), data[split], "exported " + split)
    same(read(D / "fit1/ledger.json"), ledger, "source ledger")
    check(len({r["start"] for r in ledger}) == len(ledger) == 128, "duplicated fit prefix")
    history = read(D / "fit1/history.json")
    same(history["rows"], dict(train=96, val=32), "split sizes")
    candidates = (0.25, 0.5, 1.0, 2.0, 4.0)
    same([x["alpha"] for x in history["candidates"]], list(candidates), "smoothing grid")
    losses, residuals = [], []
    for registered in history["candidates"]:
        prior, table, counts = reconstruct(data["train"], registered["alpha"])
        scores = validation(prior, table, data["val"])
        loss = (scores[1]["log_loss"] + scores[2]["log_loss"]) / 2
        losses.append(loss)
        residuals.append(abs(registered["loss"] - loss))
        check(len(registered["validation"]) == 3, "validation horizon")
        for old, measured in zip(registered["validation"], scores):
            check(set(old) == set(measured) and old["n"] == len(data["val"]), "validation keys")
            residuals.extend(abs(old[k] - measured[k]) for k in measured)
    check(np.isfinite(residuals).all() and max(residuals) < 1.0e-12, "incorrect validation metrics")
    chosen = int(np.argmin(losses))
    same(history["best"], history["candidates"][chosen], "smoothing selection")
    prior, table, counts = reconstruct(data["train"], candidates[chosen])
    check(np.array_equal(counts, history["train_counts"]), "emission counts")
    model_path = D / "fit1/model.npz"
    check(sha(model_path) == history["sha256"], "changed observation model")
    with np.load(model_path, allow_pickle=False) as saved:
        check(set(saved.files) == {"prior", "table"}, "unexpected fitted fields")
        for key, value in (("prior", prior), ("table", table)):
            check(
                np.array_equal(value, saved[key]) and np.array_equal(value, history[key]),
                "changed fitted " + key,
            )
    legacy = F / "fit1/model.npz"
    if legacy.is_file():
        with (
            np.load(legacy, allow_pickle=False) as old,
            np.load(D / "legacy/model.npz", allow_pickle=False) as fit,
        ):
            check(
                set(old.files) == set(fit.files)
                and all(np.array_equal(old[k], fit[k]) for k in old.files),
                "7F baseline weights changed",
            )
    return dict(
        sources=len(ledger),
        checked_hashes=2 * len(ledger),
        train=96,
        validation=32,
        candidates=len(candidates),
        selected_alpha=candidates[chosen],
        mean_validation_log_loss=losses[chosen],
        max_metric_error=max(residuals),
        exact_model_arrays=2,
        legacy_arrays_checked=legacy.is_file(),
    )


def audit(stage, partial=False):
    from design_g import bank, evaluation

    check(stage in ("bank", "fit", "eval", "stress"), "invalid cohort")
    train = stage == "bank"
    root = D / (stage + "1")
    bank_plan = read(D / "bank_plan.json")
    same(bank_plan, bank(), "bank design")
    if stage == "fit":
        check(not partial, "fit verification needs every source")
        groups(bank_plan, evaluation())
        history, samples = bank_evidence(bank_plan)
        return dict(
            stage=stage,
            fit=check_fit(samples),
            train_val_overlap=separate(history["train"], history["val"], "calibration split"),
        )
    held = evaluation() if train else read(D / "test_plan.json")
    if not train:
        same(held, evaluation(), "evaluation design")
    groups(bank_plan, held)
    plan = bank_plan if train else held
    design_overlap = old_design(bank_plan + held)
    expected = assignments(plan, stage)
    paths = inventory(root, expected, partial)
    scenes = workers(root, paths, expected, train, partial)
    model = None
    if not train:
        from policy_g import Policy

        model = Policy()
    signatures = defaultdict(lambda: defaultdict(set))
    rows = []
    for rel in paths:
        try:
            cfg = expected[rel]
            row = inspect(root / rel, model, signatures[cfg["split"]])
            for name, value in cfg.items():
                same(row[name], value, "assignment." + name)
            rows.append(row)
        except Exception as exc:
            raise ValueError(f"{rel}: {exc}") from exc
    pairing = f.pair(rows)
    report = dict(
        stage=stage,
        partial=partial,
        scenes=scenes,
        prior_design=design_overlap,
        pairing=pairing,
        coverage=coverage(rows),
    )
    if train:
        report["splits"] = {
            s: coverage([r for r in rows if r["split"] == s]) for s in sorted(signatures)
        }
        if len(signatures) == 2:
            report["train_val_overlap"] = separate(
                signatures["train"], signatures["val"], "calibration split"
            )
    if not partial:
        combined = defaultdict(set)
        for values in signatures.values():
            for key, keys in values.items():
                combined[key].update(keys)
        report["prior_archives"] = old_archives(combined)
        if not train:
            history, samples = bank_evidence(bank_plan)
            report["fit"] = check_fit(samples)
            report["bank_overlap"] = {
                s: separate(signatures["test"], history[s], s + " vs test")
                for s in ("train", "val")
            }
            if stage == "stress":
                report["matched_zero_delay_sources"] = stress_references(rows)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("bank", "fit", "eval", "stress"))
    cli.add_argument(
        "--partial", action="store_true", help="skip unfinished trials and raw cross-cohort checks"
    )
    args = cli.parse_args()
    print(json.dumps(audit(args.stage, args.partial), indent=2, allow_nan=False))
