"""Fit a categorical observation model from physical micro-closures, not test outcomes."""

import hashlib
import json
import sys
import time
import numpy as np
from design_g import D, LEVELS, bank, key, save
from belief_g import posterior
from probe_g import measurement
from audit_f import prefix

CANDIDATES = (0.25, 0.5, 1.0, 2.0, 4.0)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load(root):
    design = bank()
    if json.loads((D / "bank_plan.json").read_text()) != design:
        raise ValueError("schedule")
    if len(list(root.glob("w*/*/result.json"))) != 128:
        raise ValueError("incomplete bank")
    seen = set()
    data = {"train": [], "val": []}
    ledger = []
    for cfg in design:
        i = cfg["i"]
        path = root / f"w{i % 4}" / key(cfg, "bank", "forced", "sample", 0)
        r = json.loads((path / "result.json").read_text())
        if (
            any(r[k] != v for k, v in cfg.items())
            or r["policy"] != "forced"
            or r["branch"] != "sample"
        ):
            raise ValueError("source identity")
        with np.load(path / "trace.npz", allow_pickle=False) as f:
            z = dict(f)
        events = r["events"]
        if [e["chosen"] for e in events] != ["PULSE", "PULSE", "RESET", "ASK"] or any(
            e["ticks"] != 1 or e["fallback"] for e in events
        ):
            raise ValueError("not the registered diagnostic sequence")
        start = prefix(z, r["decision"], 0)
        if start in seen:
            raise ValueError("duplicate physical source")
        seen.add(start)
        bins = []
        for k, e in enumerate(events[:2]):
            t = e["start"] + 1

            def width(j):
                return float(abs(z["proprio"][j, 7] - z["proprio"][j, 8]))

            u = measurement(width(t), width(t + 3), cfg["seed"], k)
            if u != e["pulse"] or e["signals"] != bins or e["end"] != t + 8:
                raise ValueError("pulse mismatch")
            bins.append(u["bin"])
        cleared = events[2]["width"] <= 0.055
        if cleared != (cfg["latch"] != "hard"):
            raise ValueError("unexpected reset outcome")
        # Latch is offline supervision. Fit only on class and the two causal receipts.
        data[cfg["split"]].append(dict(label=LEVELS.index(cfg["latch"]), signals=bins))
        ledger.append(
            dict(
                group=i,
                split=cfg["split"],
                seed=cfg["seed"],
                start=start,
                trace=sha(path / "trace.npz"),
                result=sha(path / "result.json"),
            )
        )
    return data, ledger


def fit(rows, alpha):
    counts = np.zeros((2, 2, 3))
    prior = np.zeros(3)
    for r in rows:
        k = r["label"]
        prior[k] += 1
        for j, y in enumerate(r["signals"]):
            counts[j, int(k != 0), y] += 1
    # Both inhibited modes have identical low-level actuation before a service.
    table = (counts + alpha) / (counts.sum(axis=2, keepdims=True) + 3 * alpha)
    return prior / prior.sum(), table[:, [0, 1, 1]], counts


def quality(prior, table, rows):
    out = []
    for n in range(3):
        b = np.asarray([posterior(prior, table, r["signals"][:n]) for r in rows])
        k = np.array([r["label"] for r in rows])
        labels = np.eye(3)[k]
        out.append(
            dict(
                n=len(rows),
                log_loss=float(-np.log(b[np.arange(len(k)), k]).mean()),
                brier=float(np.sum((b - labels) ** 2, axis=1).mean()),
                ready_brier=float(np.mean((b[:, 0] - labels[:, 0]) ** 2)),
            )
        )
    return out


def run(root, dest):
    data, ledger = load(root)
    tr, va = data["train"], data["val"]
    if (len(tr), len(va)) != (96, 32):
        raise ValueError("split")
    start = time.monotonic()
    results = []
    for a in CANDIDATES:
        prior, table, counts = fit(tr, a)
        q = quality(prior, table, va)
        results.append(dict(alpha=a, loss=(q[1]["log_loss"] + q[2]["log_loss"]) / 2, validation=q))
    best = min(results, key=lambda r: r["loss"])
    prior, table, counts = fit(tr, best["alpha"])
    print("fit_seconds", time.monotonic() - start)
    dest.mkdir()
    np.savez(dest / "model.npz", prior=prior, table=table)
    log = dict(
        rows={k: len(v) for k, v in data.items()},
        prior=prior.tolist(),
        table=table.tolist(),
        train_counts=counts.tolist(),
        best=best,
        candidates=results,
        sha256=sha(dest / "model.npz"),
    )
    for k, v in data.items():
        save(dest / (k + ".json"), v)
    save(dest / "ledger.json", ledger)
    save(dest / "history.json", log)
    print(json.dumps(log, indent=2))


if __name__ == "__main__":
    run(D / sys.argv[1], D / sys.argv[2])
