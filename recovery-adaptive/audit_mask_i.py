"""Pair a separately retrained no-release ablation with the frozen adaptive runs."""

from unittest.mock import patch
import json
from shared_i import D
import fit_i
from audit_i import gate_check, inspect, pairing, check, same, read, g
from mask_i import masked_features, jobs, use_mask
from report_i import panel, paired, evidence, rtc
from design_i import assignments


def audit():
    root = D / "masked1"
    specs = jobs()
    primary = assignments("eval")
    paths = g.inventory(root, specs, False)
    assert len(paths) == read(root / "done.json")["rows"] == 64
    for key in ("ledger.json", "history.json", "model.npz"):
        same(g.sha(D / "masked_fit" / key), g.sha(D / "masked_fit2" / key), "retrain")
    with patch.object(fit_i, "features", masked_features):
        fit = gate_check("masked_fit")
    arms = {}

    def collect(label, folder, masked):
        records = {}
        for path in paths:
            r = (specs if masked else primary)[path]
            scene = f"{r['i']}-{r['kind']}-env.json"
            env = read(D / "eval1" / path.parent / scene)
            if masked:
                same(
                    read(root / scene),
                    dict(env, gate=g.sha(D / "masked_fit/model.npz")),
                    "matched cell",
                )
            item = inspect(folder / path, r, mask_release=masked)
            evidence(item, g.load(folder / path))
            records[r["i"], r["j"]] = item
        check(len(records) == 64, "unpaired orders")
        arms[label] = records

    with use_mask():
        collect("masked", root, True)
    collect("adaptive", D / "eval1", False)
    return dict(
        fit=fit,
        pairing=pairing([r for rows in arms.values() for r in rows.values()]),
        panels={k: panel(list(rows.values())) for k, rows in arms.items()},
        rtc={k: rtc(list(rows.values())) for k, rows in arms.items()},
        adaptive_minus_masked=paired(arms["adaptive"], arms["masked"]),
    )


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2, allow_nan=False))
