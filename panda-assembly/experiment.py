"""Generate teacher trajectories, train each model, then run matched physical rollouts."""

import argparse
from pathlib import Path

from audit import audit_pair
from common import sha
from policy import Direct
from protocol import CASES, SEED, TEACHER
from report import summarize
from rollout import batch
from teacher import Guide
from train import examples, load, train


def main():
    if not __debug__:
        raise RuntimeError("Run without -O so that experiment checks are active.")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("collect", "train", "evaluate", "audit", "all"))
    p.add_argument("--root", type=Path, default=Path("runs/paired"))
    args = p.parse_args()
    root = args.root
    root.mkdir(parents=True, exist_ok=True)
    teacher = root / "teacher"
    if args.stage in ("collect", "all"):
        batch(teacher, TEACHER, lambda _: Guide())
    if args.stage in ("train", "all"):
        data = examples(teacher)
        if len(data[2]) != len(TEACHER):
            raise ValueError("Incomplete teacher set. Inspect the collection receipts.")
        for method in ("bc", "diffusion"):
            train(root / (method + "-net"), data, method)
    if args.stage in ("evaluate", "all"):
        for method in ("bc", "diffusion"):
            weights = root / (method + "-net")
            net = load(weights)

            def factory(_, net=net, method=method):
                controller = Direct(net, SEED, 4)
                controller.phase = method
                return controller

            extra = dict(
                controller=method, identity=sha(weights / "ema.pt"), take=4, seed=SEED
            )
            batch(root / method, CASES, factory, extra=extra)
    if args.stage in ("audit", "all"):
        rows = audit_pair(root)
        summarize(rows)


if __name__ == "__main__":
    main()
