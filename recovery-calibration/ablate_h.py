"""Same robust front end, original frozen 7G observation likelihoods and planner."""

import json, sys, time
from shared_h import D
from design_h import assignments, save


def jobs():
    return {
        p: dict(s, ablation="point_only")
        for p, s in assignments("eval").items()
        if s["j"] < 8 and s["condition"] != "clean" and s["arm"] == "robust"
    }


def run(w):
    from trial_h import identity, setup
    from engine_h import episode
    from policy_h import baseline
    from platform_f import Cell

    setup(w)
    folder = D / "ablation1"
    root = folder / f"w{w}"
    root.mkdir()
    start = time.monotonic()
    spec = {p: s for p, s in jobs().items() if p.parent.name == root.name}
    for i, k in sorted({(r["i"], r["kind"]) for r in spec.values()}):
        tasks = [(p, r) for p, r in spec.items() if (r["i"], r["kind"]) == (i, k)]
        cfg = tasks[0][1]
        cell = Cell(cfg["rack"], cfg["fences"])
        try:
            save(root / f"{i}-{k}-env.json", identity(cell, cfg))
            for p, r in tasks:
                episode(cell, r, folder / p, intervene=lambda _: baseline())
        finally:
            cell.close()
    save(root / "done.json", dict(seconds=time.monotonic() - start, rows=len(spec)))


def audit():
    import audit_h as h
    import report_g as g
    from report_h import compare
    from policy_h import baseline
    from audit_g import check, same

    def with_point(row, raw, signals, event, model, cells):
        # Re-run the frozen 7G policy using just the corrected bin history.
        return h.query(dict(row, arm="raw"), raw, signals, event, baseline(), None)

    root = D / "ablation1"
    paths = h.g.inventory(root, jobs(), False)
    h.workers(root, paths, jobs(), False)
    expected = assignments("eval")
    pairs = {arm: {} for arm in ("point", "robust", "mean", "raw")}
    for p, cfg in sorted(jobs().items()):
        i, j = cfg["i"], cfg["j"]
        row = h.inspect(root / p, cfg, query_fn=with_point)
        g.evidence(row, h.g.load(root / p))
        pairs["point"][i, j] = row
        for q, s in expected.items():
            if s["i"] == i and s["j"] == j and s["condition"] == cfg["condition"]:
                partner = h.inspect(D / "eval1" / q, s)
                g.evidence(partner, h.g.load(D / "eval1" / q))
                same(row["refs"], partner["refs"], "reference mismatch")
                check(row["_initial"] == partner["_initial"], "initial mismatch")
                if s["arm"] == "robust":
                    for k in ("estimate", "sd", "track"):
                        same(row[k], partner[k], k)
                pairs[s["arm"]][i, j] = partner
    check(all(len(v) == 48 for v in pairs.values()), "coverage")
    rows = list(pairs["point"].values())
    return dict(
        coverage=h.g.coverage(rows),
        panel=g.stats(rows),
        point_minus_mean=compare(pairs["point"], pairs["mean"]),
        point_minus_raw=compare(pairs["point"], pairs["raw"]),
        robust_minus_point=compare(pairs["robust"], pairs["point"]),
        pairing=h.pairing([r for d in pairs.values() for r in d.values()]),
    )


if __name__ == "__main__":
    if sys.argv[1] == "audit":
        print(json.dumps(audit(), indent=2, allow_nan=False))
    else:
        run(int(sys.argv[1]))
