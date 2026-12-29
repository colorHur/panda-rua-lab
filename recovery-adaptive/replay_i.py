"""Audit actuator and contact histories without running the controller or camera."""

from contextlib import redirect_stdout
import sys, json
from shared_i import D
from replay_f import run
from design_i import assignments


def selected():
    picks = []
    for stage in ("eval", "stress"):
        for path, r in assignments(stage).items():
            i, j, a = r["i"], r["j"], r["arm"]
            if (
                stage == "eval"
                and (
                    (i, j) == (0, 0)
                    or (i, j) == (1, 0)
                    or (i == 0 and j in (4, 8, 9, 10, 11) and a == "adaptive")
                )
                or stage == "stress"
                and (i, j) == (0, 0)
                and a == "adaptive"
            ):
                picks.append(D / (stage + "1") / path)
    if len(picks) != 13:
        raise ValueError("wrong sample")
    return sorted(picks)


if __name__ == "__main__":
    with redirect_stdout(sys.stderr):
        data = run(selected())
    if data["exact_runs"] != data["runs"]:
        raise ValueError("non-exact replay")
    print(json.dumps(data, indent=2, allow_nan=False))
