"""Independent three-arm closed-loop rerun, including fresh images and replanning."""

import sys
from pathlib import Path
import numpy as np
from shared_i import D
from audit_i import inspect
from design_i import assignments
from platform_f import Cell
from engine_i import episode


def match(archive):
    if archive.resolve() == D:
        raise ValueError("requires distinct archive and destination")
    completed = 0
    for path, cfg in assignments("eval").items():
        if (cfg["i"], cfg["j"]) != (0, 1):
            continue
        expected = archive / "eval1" / path
        dest = D / ("check-" + cfg["arm"])
        c = Cell(cfg["rack"], cfg["fences"])
        try:
            episode(c, cfg, dest)
        finally:
            c.close()
        left = inspect(expected, cfg)
        right = inspect(dest, cfg)
        with np.load(expected / "trace.npz") as a, np.load(dest / "trace.npz") as b:
            if set(a) != set(b):
                raise ValueError("schema")
            for key in a:
                np.testing.assert_array_equal(a[key], b[key])
            n = len(a)
        for key in (
            "success",
            "action",
            "ticks",
            "refs",
            "estimate",
            "sd",
            "track",
            "late",
            "wrong",
            "guard",
            "contact",
        ):
            if left[key] != right[key]:
                raise ValueError(key)
        for a, b in zip(left["events"], right["events"], strict=True):
            for key in (
                "obs",
                "signals",
                "chosen",
                "reply",
                "values",
                "detail",
                "options",
                "pulse",
                "recheck",
                "start",
                "end",
                "found",
                "width",
                "status",
            ):
                if a[key] != b[key]:
                    raise ValueError(key)
        completed += 1
        print(
            cfg["arm"],
            n,
            "matching arrays and",
            len(left["events"]),
            "matching decisions",
        )
    if completed != 3:
        raise ValueError("incomplete rerun")


if __name__ == "__main__":
    match(Path(sys.argv[1]))
