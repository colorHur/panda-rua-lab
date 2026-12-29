"""Train on archived physical 7G calibration trials only. No new task plans imported."""

import json, sys
from itertools import product
import numpy as np
from shared_h import D, G
from fit_g import load, sha
from design_g import save
from sensor_h import sense, conditionals, filter_bias
from belief_g import update


def source():
    data, ledger = load(G / "bank1")
    rows = {"train": [], "val": []}
    for info in ledger:
        i = info["group"]
        seed = info["seed"]
        j = seed % 100
        p = G / f"bank1/w{i % 4}/{i}-{j}-sample"
        r = json.loads((p / "result.json").read_text())
        k = ("brief", "reset", "hard").index(r["latch"])
        with np.load(p / "trace.npz", allow_pickle=False) as z:
            props = z["proprio"]

        def width(t):
            return float(abs(props[t, 7] - props[t, 8]))

        start = r["decision"]
        shifts = [
            1000 * (width(e["start"] + 1) - width(e["start"] + 4))
            for e in r["events"][:2]
        ]
        rows[r["split"]].append((k, shifts, props[start - 12 : start + 1], seed))
    for split in rows:
        assert [r[0] for r in rows[split]] == [r["label"] for r in data[split]]
    return rows, ledger


def moments(rows):
    prior = np.bincount([k for k, *_ in rows], minlength=3) / len(rows)
    classes = [
        np.asarray([s for k, s, *_ in rows if (k > 0) == stuck])
        for stuck in (False, True)
    ]

    def calc(op):
        return np.stack([op(a, axis=0) for a in classes], axis=1)[:, [0, 1, 1]]

    return prior, calc(np.mean), calc(np.std)


def validation(rows):
    for k, delta, props, seed in rows:
        for rep in range(6):
            rng = np.random.default_rng([132818, rep, seed])
            b = float(rng.uniform(-12, 12)) if rep else 0.0
            ref = [b] * 4
            if rep >= 3:
                ref[int(rng.integers(4))] += float(
                    rng.choice([-1, 1]) * rng.uniform(15, 32)
                )
            refs = sense(props, seed + 1000 * rep, ref)
            yield k, refs, np.asarray(delta) + b + rng.normal(0, 4, 2), b


def quality(fit, records, params):
    prior, mu, spread = fit
    losses = []
    errors = []
    bs = []
    for k, refs, signal, b in records:
        w, h = filter_bias(refs, *params)
        est = h[-1][0]
        errors.append(abs(est - b))
        a, t = conditionals(w, est, mu, spread)
        y, z = [int(x >= 3) + int(x >= 9) for x in signal - est]
        post = update(prior, a, y)
        for p in (post, update(post, t[y], z)):
            losses.append(-np.log(p[k]))
            bs.append(np.sum((np.eye(3)[k] - p) ** 2))
    return dict(
        params=params,
        nll=float(np.mean(losses)),
        mae=float(np.mean(errors)),
        brier=float(np.mean(bs)),
    )


def train(dest):
    rows, ledger = source()
    fit = moments(rows["train"])
    vs = list(validation(rows["val"]))
    grid = [quality(fit, vs, p) for p in product((0.01, 0.08, 0.20), (6.0, 12.0, 24.0))]
    best = min(grid, key=lambda r: r["nll"])
    dest.mkdir()
    np.savez(
        dest / "model.npz",
        prior=fit[0],
        mu=fit[1],
        spread=fit[2],
        params=np.array(best["params"]),
    )
    save(dest / "ledger.json", ledger)
    hist = dict(
        train=len(rows["train"]),
        validation=len(rows["val"]),
        variants=len(vs),
        best=best,
        candidates=grid,
        sha256=sha(dest / "model.npz"),
    )
    save(dest / "history.json", hist)
    print(hist, fit)


if __name__ == "__main__":
    train(D / sys.argv[1])
