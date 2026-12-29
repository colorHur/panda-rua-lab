"""Source ledger and causal transition extraction from separately integrated branches."""

import hashlib
import json
import sys
import time
from dataclasses import asdict

import numpy as np

from adapters_e import causal
from design_e import D, bank, interventions, save
from horizon import Pair, Planner, train


def read(p):
    return json.loads(p.read_text())


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def prefix(trace, event):
    n = event["obs"]["shots"]
    t = event["start"]
    h = hashlib.sha256()
    for key in (
        "states",
        "proprio",
        "enc",
        "requested",
        "actions",
        "wrist",
        "poses",
        "axes",
        "full",
        "side",
        "initial_rgb",
        "overview",
    ):
        end = (
            t + 1
            if key in ("states", "proprio", "enc")
            else t
            if key in ("requested", "actions")
            else n
            if key in ("wrist", "poses", "axes")
            else None
        )
        h.update(trace[key][:end].tobytes())
    return h.hexdigest()


def build(root):
    assert read(D / "bank_plan.json") == bank()
    assert len(list(root.glob("w*/*/result.json"))) == 208
    for w in range(4):
        assert read(root / f"w{w}/done.json")["rows"] == 52
    ledger = []
    grouped = {"train": [], "val": []}
    for cfg in bank():
        i, j = cfg["i"], cfg["j"]
        forks = {}
        for branch in interventions(cfg):
            folder = root / f"w{i % 4}/{i}-{j}-{branch}"
            result, trace = folder / "result.json", folder / "trace.npz"
            r = read(result)
            assert all(r[k] == v for k, v in cfg.items()) and r["branch"] == branch
            assert r["policy"] == "forced" and not r["absent"]
            assert not any(e["fallback"] or e["ticks"] != 1 for e in r["events"])
            with np.load(trace, allow_pickle=False) as f:
                z = dict(f)
            origin = hashlib.sha256(z["states"][0].tobytes()).hexdigest()
            for idx, e in enumerate(r["events"]):
                if e["forced"] is None:
                    continue
                o = e["obs"]
                n = o["attempts"]
                assert e["forced"] == e["chosen"] and o["remaining"] == cfg["budget"] - (
                    e["start"] - r["decision"]
                )
                assert (
                    not 0.025
                    < abs(z["proprio"][e["start"], 7] - z["proprio"][e["start"], 8])
                    < 0.054
                )
                key = (prefix(z, e), o, origin)
                anchor, paths = forks.setdefault(n, (key, {}))
                assert key == anchor and branch not in paths
                paths[branch] = (r, idx)
            ledger.append(
                dict(
                    i=i,
                    j=j,
                    split=cfg["split"],
                    layout=cfg["layout"],
                    seed=cfg["seed"],
                    branch=branch,
                    origin=origin,
                    prefix=forks[1][0][0],
                    result=sha(result),
                    trace=sha(trace),
                )
            )
        for depth, ((_, o, origin), paths) in forks.items():
            # RA's first transition is deliberately not another training row.
            request, a = paths["A" if depth == 1 else "RA"]
            go, b = paths["R"]
            stop = request["ticks"] - request["events"][a]["start"]
            assert (
                request["action"] == "REQUEST"
                and stop == 1
                and request["events"][a]["chosen"] == "ASK"
            )
            e = go["events"][b]
            assert e["chosen"] == "REGRASP"
            if b + 1 < len(go["events"]):
                following = go["events"][b + 1]
                assert (
                    following["obs"]["stage"] == "empty"
                    and following["obs"]["attempts"] == depth + 1
                )
                end, ok = following["start"], False
            else:
                end = go["ticks"]
                ok = go["delivered"] and not any(
                    go[k] for k in ("wrong_pick", "wrong", "drop", "contact")
                )
                if not ok:
                    raise ValueError(
                        "add an explicit unsafe terminal model before fitting this dataset"
                    )
            assert e["finish"] == end
            grouped[cfg["split"]].append(Pair(i, origin, causal(o), ok, end - e["start"], stop))
    for field in ("layout", "seed", "origin", "prefix"):
        tr, va = ({m[field] for m in ledger if m["split"] == s} for s in grouped)
        assert tr.isdisjoint(va)
    return grouped, ledger


def describe(fitted, rows):
    summary = {}
    for attempt in (1, 2):
        part = [r for r in rows if r.state.attempt == attempt]
        safe = [r for r in part if r.delivered]
        pred = [r.state.vector() @ fitted["coef"][0] for r in safe]
        summary[str(attempt)] = dict(
            pairs=len(part),
            deliveries=len(safe),
            continued_empty=len(part) - len(safe),
            mae_ticks=float(np.mean(np.abs(np.asarray(pred) - [r.duration for r in safe]))),
        )
    return summary


def run(src, dst):
    dst.mkdir(exist_ok=False)
    rows, ledger = build(src)
    save(dst / "sources.json", ledger)
    for s, batch in rows.items():
        save(dst / (s + ".json"), [asdict(p) for p in batch])
    start = time.monotonic()
    fitted = train(rows["train"], rows["val"])
    print("fit seconds", time.monotonic() - start)
    np.savez(dst / "model.npz", **fitted)
    summary = dict(
        model=sha(dst / "model.npz"),
        origins=len({m["origin"] for m in ledger}),
        physical=len(ledger),
        draws=len(fitted["coef"]) - 1,
        p=fitted["probability"][0].tolist(),
        empty=fitted["empty"].tolist(),
        stop=float(fitted["stop"]),
        ask=Planner(fitted).ask,
        by_split={s: describe(fitted, b) for s, b in rows.items()},
        residual_range=np.percentile(fitted["residuals"], [0, 50, 100]).tolist(),
    )
    save(dst / "history.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    run(D / sys.argv[1], D / sys.argv[2])
