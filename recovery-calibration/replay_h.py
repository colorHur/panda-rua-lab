"""Exact re-integration with initial state, post-fault commands and loader forces alone."""

import sys, json
from contextlib import redirect_stdout
from shared_h import D
from design_h import assignments
from replay_f import run


def selected():
    subset = []
    for stage in ("eval", "stress"):
        for p, r in assignments(stage).items():
            if (
                stage == "eval"
                and r["condition"] != "clean"
                and (
                    (r["i"], r["j"]) == (1, 3)
                    or (r["i"], r["j"]) in [(0, 4), (0, 8), (0, 9), (1, 0)]
                    and r["arm"] == "robust"
                )
            ):
                subset.append(D / "eval1" / p)
            if stage == "stress" and (r["i"], r["j"]) == (0, 0):
                subset.append(D / "stress1" / p)
    if len(subset) != 9:
        raise ValueError("replay coverage changed")
    return sorted(subset)


if __name__ == "__main__":
    with redirect_stdout(sys.stderr):
        result = run(selected())
    if result["exact_runs"] != len(selected()):
        raise ValueError("physics mismatch")
    print(json.dumps(result, indent=2, allow_nan=False))
