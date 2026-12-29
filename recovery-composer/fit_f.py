"""Learn observable skill outcomes, conditional cost models and a short-horizon leaf critic."""

import sys
import json
import time
import hashlib
from collections import Counter
from dataclasses import asdict
import numpy as np
from design_f import D, bank, BRANCHES, key, save
from audit_f import prefix
from plan_f import State, ACTIONS, PICK

MOTIONS = (*PICK, "PUSH")
PENALTIES = (0.03, 0.3, 3.0, 30.0)


def read(p):
    return json.loads(p.read_text())


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def extract(root):
    if read(D / "bank_plan.json") != bank():
        raise ValueError("unexpected bank")
    if len(list(root.glob("w*/*/result.json"))) != 240:
        raise ValueError("incomplete collection")
    transitions = {"train": {}, "val": {}}
    leaves = {"train": {}, "val": {}}
    ledger = []
    for cfg in bank():
        i, j = cfg["i"], cfg["j"]
        split = cfg["split"]
        anchor = None
        for branch in BRANCHES:
            path = root / f"w{i % 4}" / key(cfg, "bank", "forced", branch, 0)
            r = read(path / "result.json")
            if any(cfg[k] != r[k] for k in cfg) or r["branch"] != branch or r["policy"] != "forced":
                raise ValueError("branch assignment")
            with np.load(path / "trace.npz", allow_pickle=False) as f:
                z = dict(f)
            origin = hashlib.sha256(z["states"][0].tobytes()).hexdigest()
            start = prefix(z, r["decision"], 0)
            if anchor is None:
                anchor = origin, start
            if anchor != (origin, start):
                raise ValueError("unpaired physical history")
            receipts = []
            for n, e in enumerate(r["events"]):
                if e["fallback"] or e["ticks"] != 1:
                    raise ValueError("uncontrolled scheduler wait")
                state = State.read(e["obs"])
                choice = e["chosen"]
                at, end = e["start"], e["end"]
                if choice not in state.legal():
                    raise ValueError("illegal intervention")
                prev = prefix(z, at, state_to_scans(e))
                later = r["events"][n + 1 :]
                nxt = State.read(later[0]["obs"]) if later else None
                unsafe = bool(z["guard"][at:end].any() or z["hits"][at:end].any())
                if not later:
                    unsafe = (
                        unsafe
                        or any(r[b] for b in ("wrong", "wrong_pick", "drop"))
                        or r["action"] == "STOP"
                    )
                if choice == "ASK":
                    outcome = "handoff"
                elif unsafe:
                    outcome = "unsafe"
                elif choice == "RESET":
                    outcome = "blocked" if nxt.alarm else "clear"
                elif choice == "SCAN":
                    outcome = "missing" if nxt.missing else "located"
                elif choice == "PUSH":
                    outcome = "moved"
                elif nxt is not None:
                    outcome = "empty"
                else:
                    outcome = "ship" if r["delivered"] else "unsafe"
                trans = dict(
                    origin=origin,
                    group=i,
                    pre=prev,
                    action=choice,
                    state=asdict(state),
                    ticks=end - at,
                    outcome=outcome,
                    after=asdict(nxt) if nxt else None,
                )
                ident = (prev, choice)
                if transitions[split].setdefault(ident, trans) != trans:
                    raise ValueError("identical prefix produced inconsistent transition")
                receipts.append([prev, choice])
                # The ASK branch measures stopping cost only. Each distinct continuing suffix
                # receives 1/K weight at a shared state, independent of its rollout multiplicity.
                if branch != "stop" and choice != "ASK":
                    suffix = tuple(q["chosen"] for q in r["events"][n:])
                    risk = (
                        any(r[k] for k in ("wrong", "wrong_pick", "guard", "drop", "contact"))
                        or r["action"] == "STOP"
                    )
                    leaf = dict(
                        origin=origin,
                        group=i,
                        pre=prev,
                        state=asdict(state),
                        path=list(suffix),
                        ticks=r["ticks"] - at,
                        good=int(r["delivered"] and not risk),
                        handoff=int(r["action"] == "REQUEST"),
                        risk=int(risk),
                    )
                    if leaves[split].setdefault((prev, suffix), leaf) != leaf:
                        raise ValueError("suffix mismatch")
            ledger.append(
                dict(
                    split=split,
                    i=i,
                    j=j,
                    seed=cfg["seed"],
                    layout=cfg["layout"],
                    branch=branch,
                    origin=origin,
                    start=start,
                    receipts=receipts,
                    trace=sha(path / "trace.npz"),
                    result=sha(path / "result.json"),
                )
            )
    for field in ("origin", "seed", "layout", "start"):
        a, b = ({r[field] for r in ledger if r["split"] == p} for p in transitions)
        if not a.isdisjoint(b):
            raise ValueError("source overlap: " + field)
    return {
        s: dict(steps=list(transitions[s].values()), leaves=list(leaves[s].values()))
        for s in transitions
    }, ledger


def state_to_scans(e):
    return e["obs"]["scanned"]


def motion_data(rows, name):
    subset = [r for r in rows if r["action"] == name and r["outcome"] in ("ship", "moved")]
    if not subset:
        raise ValueError("missing motion support: " + name)
    return np.stack([State(**r["state"]).motion() for r in subset]), np.array(
        [r["ticks"] for r in subset]
    )


def smooth(rows, test):
    return (sum(test(r) for r in rows) + 0.5) / (len(rows) + 1.0)


def train(train_data, val_data):
    tr = train_data["steps"]
    va = val_data["steps"]
    mse = []
    models = []
    for alpha in PENALTIES:
        betas = []
        residuals = []
        for a in MOTIONS:
            x, y = motion_data(tr, a)
            penalty = alpha * np.diag([0.0] + [1.0] * (x.shape[1] - 1))
            beta = np.linalg.solve(x.T @ x + penalty, x.T @ y)
            betas.append(beta)
            vx, vy = motion_data(va, a)
            residuals.append(vy - vx @ beta)
        mse.append(float(np.mean([np.mean(r * r) for r in residuals])))
        models.append((np.stack(betas), residuals))
    best = int(np.argmin(mse))
    coefs, errors = models[best]
    spread = np.array([max(1.0, np.sqrt(np.mean(d * d))) for d in errors])

    def for_action(a):
        return [r for r in tr if r["action"] == a]

    def median(rows):
        if not rows:
            raise ValueError("missing duration observations")
        return int(round(np.median([r["ticks"] for r in rows])))

    ticks = np.array(
        [median(for_action(a)) for a in ("ASK", "RESET", "SCAN")]
        + [median([r for r in for_action(a) if r["outcome"] == "empty"]) for a in PICK]
    )
    risk = np.array(
        [sum(r["outcome"] == "unsafe" for r in for_action(a)) / len(for_action(a)) for a in ACTIONS]
    )
    close = []
    service = []
    for b in (False, True):
        picks = [
            r
            for r in tr
            if r["action"] in PICK and r["state"]["alarm"] == b and r["outcome"] != "unsafe"
        ]
        resets = [
            r
            for r in for_action("RESET")
            if bool(r["state"]["tries"]) == b and r["outcome"] != "unsafe"
        ]
        if not picks or not resets:
            raise ValueError("missing latch transitions")
        close.append(smooth(picks, lambda r: r["outcome"] == "ship"))
        service.append(smooth(resets, lambda r: r["outcome"] == "clear"))
    scans = np.zeros((3, 4, 3))
    for j in range(3):
        s = [
            r
            for r in for_action("SCAN")
            if State(**r["state"]).scan_class() == j and r["outcome"] == "located"
        ]
        if not s:
            raise ValueError("missing relocalization samples")
        # A change in identity can move the part between any two rows. Predict a
        # distribution of possible observed rows, never the simulator's future row.
        partitions = (
            [s]
            if j
            else [
                [r for r in s if np.searchsorted([-0.10, 0.0, 0.10], r["after"]["y"]) == k]
                for k in range(4)
            ]
        )
        for k, g in enumerate(partitions):
            if not g:
                continue
            dx = [r["after"]["x"] - r["state"]["x"] for r in g]
            dy = [r["after"]["y"] - (r["state"]["y"] if j else 0.0) for r in g]
            scans[j, k] = len(g) / len(s), np.median(dx), np.median(dy)
    leaf = train_data["leaves"]
    multiplicity = Counter(r["pre"] for r in leaf)
    x = np.stack([State(**r["state"]).embedding() for r in leaf])
    y = np.array(
        [[r["ticks"], r["good"], r["handoff"], r["risk"], 1.0 / multiplicity[r["pre"]]] for r in leaf]
    )
    fitted = dict(
        coef=coefs,
        spread=spread,
        ticks=ticks,
        failure=risk,
        alarm_close=np.array(close),
        service=np.array(service),
        scan=scans,
        leaf_x=x,
        leaf_y=y,
    )
    log = dict(
        penalties=list(PENALTIES),
        validation_mse=mse,
        alpha=PENALTIES[best],
        mae={a: float(np.mean(abs(d))) for a, d in zip(MOTIONS, errors)},
        alert_close=close,
        reset_clears=service,
        median_ticks=ticks.tolist(),
        motion_spread=spread.tolist(),
        unsafe=risk.tolist(),
    )
    return fitted, log


def run(root, out):
    out.mkdir(exist_ok=False)
    data, ledger = extract(root)
    save(out / "ledger.json", ledger)
    counts = {}
    for s, rows in data.items():
        save(out / (s + ".json"), rows)
        counts[s] = dict(
            origins=len({r["origin"] for r in rows["steps"]}),
            transitions=len(rows["steps"]),
            physical_steps=sum(len(r["receipts"]) for r in ledger if r["split"] == s),
            states=len({r["pre"] for r in rows["steps"]}),
            leaves=len(rows["leaves"]),
            support={
                a: dict(Counter(r["outcome"] for r in rows["steps"] if r["action"] == a))
                for a in ACTIONS
            },
        )
    t = time.monotonic()
    model, log = train(data["train"], data["val"])
    print("training seconds", time.monotonic() - t)
    np.savez(out / "model.npz", **model)
    log.update(counts=counts, sha256=sha(out / "model.npz"))
    save(out / "history.json", log)
    print(json.dumps(log, indent=2))


if __name__ == "__main__":
    run(D / sys.argv[1], D / sys.argv[2])
