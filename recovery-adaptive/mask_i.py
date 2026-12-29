"""Remove the release readout from both training and execution in an isolated process."""

import json, sys, time
from contextlib import contextmanager
from unittest.mock import patch
import numpy as np
from shared_i import D
from design_i import assignments, save
import gate_i, fit_i, policy_i
from trial_i import identity, Cell, episode, sha


def masked_features(old, sd, raw, witness, n):
    x = gate_i.features(old, sd, raw, 0.0, n)
    x[3:5] = [0.0, 0.0]
    return x


def jobs():
    return {
        p: dict(r, ablation="no_release")
        for p, r in assignments("eval").items()
        if r["arm"] == "adaptive" and r["j"] < 8
    }


@contextmanager
def use_mask():
    with np.load(D / "masked_fit/model.npz", allow_pickle=False) as z:
        artifacts = dict(z)

    def load():
        return artifacts

    with (
        patch.object(policy_i, "features", masked_features),
        patch.object(policy_i, "load_gate", load),
        patch.object(gate_i, "load_gate", load),
    ):
        yield


def simulate():
    root = D / "masked1"
    root.mkdir()
    jobs_by_path = jobs()
    for w in range(4):
        (root / f"w{w}").mkdir()
    start = time.monotonic()
    with use_mask():
        for i, kind in sorted({(s["i"], s["kind"]) for s in jobs_by_path.values()}):
            selected = [
                (p, r)
                for p, r in jobs_by_path.items()
                if (r["i"], r["kind"]) == (i, kind)
            ]
            s = selected[0][1]
            c = Cell(s["rack"], s["fences"])
            try:
                info = identity(c, s)
                info["gate"] = sha(D / "masked_fit/model.npz")
                save(root / f"{i}-{kind}-env.json", info)
                for p, r in selected:
                    episode(c, r, root / p)
            finally:
                c.close()
    save(
        root / "done.json",
        dict(seconds=time.monotonic() - start, rows=len(jobs_by_path)),
    )


if __name__ == "__main__":
    if sys.argv[1] == "fit":
        with patch.object(fit_i, "features", masked_features):
            fit_i.train(D / sys.argv[2])
    elif sys.argv[1] == "simulate":
        simulate()
    else:
        raise ValueError("unknown command")
