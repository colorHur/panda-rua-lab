"""Headless command replay of a fixed sample. Follow the saved loader forces, never future states."""

from contextlib import redirect_stdout
import sys
import json
from shared_g import D
from replay_f import run


def selected():
    names = [
        "bank1/w0/0-0-sample",
        "eval1/w0/0-0-multi",
        "eval1/w0/0-0-active",
        "eval1/w0/0-0-blind",
        "eval1/w2/0-3-active",
        "eval1/w1/1-0-active",
        "stress1/w0/0-0-active-90",
        "stress1/w0/0-0-active-260",
    ]
    forks = sorted((D / "forks1").glob("w*/*-active/result.json"))
    if forks:
        names.append(str(forks[0].parent.relative_to(D)))
    return [D / name for name in names]


if __name__ == "__main__":
    with redirect_stdout(sys.stderr):
        data = run(selected())
    if data["runs"] != data["exact_runs"]:
        raise ValueError("replay mismatch")
    print(json.dumps(data, indent=2, allow_nan=False))
