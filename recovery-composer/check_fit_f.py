"""Reconstruct the fitted design and ridge residuals with an augmented least-squares solve."""

import json
import hashlib
from collections import Counter
import numpy as np
from design_f import D
from plan_f import Planner, State


def read(p):
    return json.loads(p.read_text())


def verify():
    data = D / "fit1"
    m = Planner(data / "model.npz")
    log = read(data / "history.json")
    if hashlib.sha256((data / "model.npz").read_bytes()).hexdigest() != log["sha256"]:
        raise ValueError("wrong model")
    doc = [read(data / (s + ".json")) for s in ["train", "val"]]
    ledger = read(data / "ledger.json")
    if len(ledger) != 240:
        raise ValueError("branch coverage")
    groups = []
    n = 0
    for split, d in zip(["train", "val"], doc):
        entries = [r for r in ledger if r["split"] == split]
        actual = {(x["pre"], x["action"]) for x in d["steps"]}
        if len(actual) != len(d["steps"]) or actual != {
            (p, a) for r in entries for p, a in r["receipts"]
        }:
            raise ValueError("deduplication")
        rows = d["steps"]
        groups.append(
            dict(
                origin={r["origin"] for r in rows},
                prefix={r["pre"] for r in rows},
                state={json.dumps(r["state"], sort_keys=True) for r in rows},
                features={State(**r["state"]).embedding().tobytes() for r in rows},
            )
        )
        for r in entries:
            path = D / f"bank1/w{r['i'] % 4}/{r['i']}-{r['j']}-{r['branch']}/result.json"
            for e in read(path)["events"]:
                for pol in ["one", "multi"]:
                    q, meta = m.score(e["obs"], pol)
                    if not np.isfinite(list(q.values())).all() or set(q) != set(e["options"]):
                        raise ValueError("invalid score")
                    n += 1
    overlap = {k: len(groups[0][k] & groups[1][k]) for k in groups[0]}
    if any(overlap.values()):
        raise ValueError(str(overlap))
    leaves = doc[0]["leaves"]
    count = Counter(r["pre"] for r in leaves)
    np.testing.assert_array_equal(m.leaf_x, [State(**r["state"]).embedding() for r in leaves])
    np.testing.assert_array_equal(
        m.leaf_y,
        [[r["ticks"], r["good"], r["handoff"], r["risk"], 1 / count[r["pre"]]] for r in leaves],
    )
    errors = []
    for k, a in enumerate(["GRASP", "TURN", "PUSH"]):
        pair = []
        for d in doc:
            rs = [r for r in d["steps"] if r["action"] == a and r["outcome"] in ["ship", "moved"]]
            pair.append(
                (
                    np.stack([State(**r["state"]).motion() for r in rs]),
                    np.array([r["ticks"] for r in rs]),
                )
            )
        (x, y), (vx, vy) = pair
        by_alpha = []
        for alpha in log["penalties"]:
            beta = np.linalg.lstsq(
                np.vstack([x, np.sqrt(alpha) * np.eye(x.shape[1])[1:]]),
                np.r_[y, np.zeros(x.shape[1] - 1)],
                rcond=None,
            )[0]
            residual = vx @ beta - vy
            by_alpha.append(np.mean(residual**2))
            if alpha == log["alpha"]:
                np.testing.assert_allclose(m.coef[k], beta, atol=1e-9, rtol=0)
                np.testing.assert_allclose(log["mae"][a], np.mean(abs(residual)), atol=1e-9, rtol=0)
                np.testing.assert_allclose(
                    m.spread[k], max(1.0, np.sqrt(by_alpha[-1])), atol=1e-9, rtol=0
                )
        errors.append(by_alpha)
    losses = np.mean(errors, axis=0)
    np.testing.assert_allclose(losses, log["validation_mse"], atol=1e-9, rtol=0)
    if log["penalties"][np.argmin(losses)] != log["alpha"]:
        raise ValueError("penalty")
    np.testing.assert_allclose(m.scan[:, :, 0].sum(1), 1.0)
    return dict(
        branches=len(ledger),
        rescored=n,
        train_val_overlap=overlap,
        checked_leaf_rows=len(leaves),
        independent_validation_mse=losses.tolist(),
        chosen_alpha=log["alpha"],
    )


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))
