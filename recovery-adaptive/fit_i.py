"""Train on 7G physical closures, paired with synthetic corruption. No test imports."""

import json
import sys
import numpy as np
from shared_i import D, G
from fit_h import source
from fit_g import sha
from design_f import save
from gate_i import features, adoption, basis, estimate
from sensor_h import calibrate, load_fit

DRAWS = 48
PRICE = 0.035


def examples(sources):
    fit = load_fit()
    for k, shifts, props, seed in sources:
        found = list(
            (G / "bank1" / f"w{((seed // 100) % 100) % 4}").glob(
                f"{(seed // 100) % 100}-{seed % 100}-sample/trace.npz"
            )
        )
        if len(found) != 1:
            raise ValueError("calibration origin")
        p = found[0]
        row = json.loads(p.with_name("result.json").read_text())
        if row["seed"] != seed:
            raise ValueError("origin mismatch")
        with np.load(p, allow_pickle=False) as z:
            width = np.abs(np.diff(z["proprio"][:, 7:9], axis=1)).ravel() * 1000
        for draw in range(DRAWS):
            g = np.random.default_rng([7588, seed, draw])
            start = float(g.uniform(-11, 11))
            zero = np.abs(props[::3, 7] - props[::3, 8]) * 1000
            old = calibrate(
                "robust", (-np.diff(zero) + start + g.normal(0, 4, 4)).tolist()
            )
            for n, delta in enumerate(shifts):
                t = row["events"][n]["end"]
                # Signal, release and subsequent reference may span a change.
                state = g.choice(4, p=[0.27, 0.28, 0.32, 0.13])
                bias = (
                    start,
                    start + g.uniform(-13, 13),
                    -start + g.normal(0, 2),
                    start,
                )[state]
                late = -start if state == 3 else bias + g.normal(0, 1.6)
                raw = float(delta + bias + g.normal(0, 4))
                witness = (
                    width[t - 3] - width[t] + (0.5 * (bias + late)) + g.normal(0, 4)
                )
                refs = late + g.normal(0, 4, 3)
                if g.random() < 0.08:
                    refs[g.integers(3)] += g.choice([-20.0, 20.0])
                new = estimate(refs)
                x = features(old["estimate"], old["sd"], raw, witness, n)
                y = adoption(x, refs, new["estimate"], new["sd"])

                # Single-observation ready-vs-blocked Brier improvement (a proxy, not task success).
                def error(c):
                    v = raw - c["estimate"]
                    u = fit["mu"][n]
                    mass = fit["prior"] * np.exp(
                        -0.5 * (v - u) ** 2 / (16 + c["sd"] ** 2)
                    )
                    return (mass[0] / mass.sum() - float(k == 0)) ** 2

                loss = error(old)
                gain = loss - error(new)
                yield x, y, gain, loss


def train(dest):
    rows, ledger = source()
    train, val = [list(examples(rows[s])) for s in ("train", "val")]
    z = {}
    results = {}
    for j, head in enumerate(("measure", "adopt")):
        rng = np.random.default_rng([7589, j])

        def data(seq):
            return np.asarray([v[j] for v in seq]), np.asarray([v[2] for v in seq])

        x, t = data(train)
        q, y = data(val)
        w = rng.normal(0, 1.0, (x.shape[1], 192))
        b = rng.uniform(-np.pi, np.pi, 192)
        a = basis(x, w, b)
        u = basis(q, w, b)
        options = []
        for ridge in (1.0, 10.0, 100.0):
            beta = np.linalg.solve(a.T @ a + ridge * np.eye(a.shape[1]), a.T @ t)
            options.append((float(np.mean((u @ beta - y) ** 2)), ridge, beta))
        mse, ridge, beta = min(options, key=lambda s: s[0])
        z.update({head + "_w": w, head + "_b": b, head + "_coef": beta})
        results[head] = dict(
            validation_mse=mse,
            ridge=ridge,
            constant_mse=float(np.mean((y - np.mean(t)) ** 2)),
            candidates=[[v, r] for v, r, _ in options],
        )
    take = (
        basis(np.array([r[0] for r in val]), z["measure_w"], z["measure_b"])
        @ z["measure_coef"]
        > PRICE
    )
    adopt = u @ z["adopt_coef"] > 0.0
    loss = np.array([r[3] for r in val])

    def summarize(test, accept):
        return dict(
            paid=int(test.sum()),
            used=int((test & accept).sum()),
            brier=float(np.mean(loss - y * test * accept)),
            penalized=float(np.mean(loss - y * test * accept + PRICE * test)),
        )

    all_ = np.ones_like(take)
    none = ~all_
    dest.mkdir()
    np.savez(dest / "model.npz", **z)
    report = dict(
        sources={k: len(v) for k, v in rows.items()},
        draws=DRAWS,
        train=len(train),
        validation=len(val),
        selection=results,
        price=PRICE,
        validation_proxy=dict(
            never=summarize(none, none),
            fixed=summarize(all_, all_),
            adaptive=summarize(take, adopt),
        ),
        sha256=sha(dest / "model.npz"),
    )
    save(dest / "ledger.json", ledger)
    save(dest / "history.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    train(D / sys.argv[1])
