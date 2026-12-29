"""Local 7F headless physics replay from one archived initial state per episode.

Usage from the 7F directory:
    python replay_f.py bank1
    python replay_f.py eval1 stress1
    python replay_f.py bank1/w1/1-1-alternate
Only CLI inputs and stdout are used. No images, policy scores or subsequent states
are fed back into the integration. Controller and actuator state evolve freely.
"""

from contextlib import redirect_stdout
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np

from platform_f import Cell, Workcell, env_id
import bridge_e
from audit_f import check, read, truth

ROOT = Path(__file__).resolve().parent
# Fixed before inspecting any test outcomes. Optional explicit paths allow case diagnostics.
SAMPLES = {
    "bank1": ("w1/1-1-care", "w1/1-1-alternate"),
    "eval1": ("w0/0-0-multi", "w0/0-0-rule", "w2/0-1-one"),
    "stress1": ("w0/0-0-multi-90", "w0/0-0-multi-260"),
}
OUTPUTS = ("states", "proprio", "enc", "hits", "touches", "guard", "pads")


def headless(path):
    import robomimic.utils.env_utils as E
    import robomimic.utils.file_utils as F
    import robomimic.utils.obs_utils as O

    O.initialize_obs_utils_with_obs_specs(
        {"obs": {"low_dim": ["robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos"]}}
    )
    return E.create_env_from_metadata(
        F.get_env_metadata_from_dataset(str(path)),
        render=False,
        render_offscreen=False,
        use_image_obs=False,
    )


class Playback(Cell):
    def __init__(self, rack, fences):
        # Limit the hook to this single construction. Do not install or initialize a render context.
        with patch.object(bridge_e, "new_env", headless):
            super().__init__(rack, fences)
        check(
            not self.robot.has_renderer and not self.robot.has_offscreen_renderer, "renderer enabled"
        )

    def start(self, r, z):
        state0 = z["states"][0].copy()
        self.start_loader = r["initial"]
        self.force_tape = z["external"]
        self.force_count = 0
        reset = self.env.reset_to

        def archived(snapshot):
            check(
                np.array_equal(snapshot["states"], state0), "recorded state disagrees with scene seed"
            )
            return reset(dict(snapshot, states=state0.copy()))

        with patch.object(self.env, "reset_to", archived):
            self.reset(r)
        self.states[0] = self.env.get_state()["states"].copy()
        check(np.array_equal(state0, self.states[0]), "initial state restore failed")

    def sample(self, *args, **kwargs):
        # Original feedback writes force *after* the substep, for the following substep.
        # Do not call the scene's feedback controller or use any later recorded positions.
        if self.start_loader <= self.n < self.start_loader + 40:
            key = 25 * (self.n - self.start_loader) + len(self.sub)
            check(key == self.force_count, "force sample clock")
            self.sim.data.qfrc_applied[9:21] = self.force_tape[key]
            self.force_count += 1
        return super().sample(*args, **kwargs)

    def integrate(self, row, z):
        self.start(row, z)
        for tick, action in enumerate(z["actions"]):
            if tick == self.start_loader + 40:
                self.sim.data.qfrc_applied[9:21] = 0.0
            # The archive stores post-fault OSC commands. Bypass Cell.send, which would apply
            # the latch a second time. The phase argument is bookkeeping only.
            Workcell.send(self, action.copy(), "replay")
        check(
            self.force_count == 1000 and self.n == row["ticks"], "incomplete control or restock tape"
        )
        out = Workcell.arrays(self)
        out.update(
            guard=np.asarray(self.guard_log, dtype="uint8").reshape(-1, 25),
            pads=np.asarray(self.pad_log, dtype="uint8").reshape(-1, 25),
        )
        return out


def verify(path, cell, r):
    metadata = read(path.parent / f"{r['i']}-{r['kind']}-env.json")
    current = env_id(cell)
    check(
        all(current[k] == metadata[k] for k in ("mujoco", "numpy", "python", "scene", "lift")),
        "changed simulator, XML or Lift source",
    )
    check(metadata["rack"] == r["rack"] and metadata["fences"] == r["fences"], "fixture mismatch")
    with np.load(path / "trace.npz", allow_pickle=False) as raw:
        z = {k: raw[k] for k in (*OUTPUTS, "actions", "external")}
    check(
        z["actions"].shape == (r["ticks"], 7) and z["external"].shape == (1000, 12),
        "invalid command or force tape",
    )
    check(
        np.isfinite(z["external"]).all() and np.abs(z["actions"]).max() <= 1.0, "unsafe input range"
    )
    check(z["states"].shape == (r["ticks"] + 1, 73), "state shape")
    y = cell.integrate(r, z)
    errors, different = {}, {}
    for field in OUTPUTS:
        actual, expected = y[field], z[field]
        check(actual.shape == expected.shape, "shape " + field)
        if field != "touches":
            errors[field] = float(np.abs(actual.astype(float) - expected).max())
        unmatched = np.flatnonzero((actual != expected).reshape(len(actual), -1).any(axis=1))
        if len(unmatched):
            different[field] = dict(first=int(unmatched[0]), count=len(unmatched))
    labels = truth(r, y)
    changed = [k for k, value in labels.items() if r[k] is not value]
    return dict(
        run=path.name,
        cohort=path.parent.parent.name,
        steps=cell.n,
        substeps=25 * cell.n,
        source_sha256=hashlib.sha256(z["states"][0].tobytes()).hexdigest(),
        tools=[e["chosen"] for e in r["events"]],
        replayed_labels=labels,
        changed_labels=changed,
        exact_arrays=len(OUTPUTS) - len(different),
        max_abs_error=errors,
        differences=different,
        exact=not different and not changed,
    )


def run(paths):
    if hasattr(os, "sched_getaffinity"):
        os.sched_setaffinity(0, {max(os.sched_getaffinity(0))})
    if hasattr(os, "nice"):
        os.nice(5)
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    rows, fixture, cell = [], None, None
    try:
        for path in paths:
            r = read(path / "result.json")
            cfg = r["rack"], r["fences"]
            if cfg != fixture:
                if cell is not None:
                    cell.close()
                    cell = None
                cell = Playback(*cfg)
                fixture = cfg
            rows.append(verify(path, cell, r))
    finally:
        if cell is not None:
            cell.close()
    return dict(
        method="initial state + sent OSC commands + recorded loader forces",
        rendering=False,
        policy_rerun=False,
        threads=1,
        channels=list(OUTPUTS),
        runs=len(rows),
        exact_runs=sum(r["exact"] for r in rows),
        steps=sum(r["steps"] for r in rows),
        substeps=sum(r["substeps"] for r in rows),
        records=rows,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "paths", nargs="+", type=Path, help="bank1, eval1, stress1 or explicit trajectory directories"
    )
    args = parser.parse_args()
    paths = []
    for arg in args.paths:
        root = (ROOT / arg).resolve()
        paths.extend(root / name for name in SAMPLES.get(root.name, ("",)))
    check(len(set(paths)) == len(paths), "duplicate requested trajectory")
    with redirect_stdout(sys.stderr):
        result = run(paths)
    print(json.dumps(result, indent=2, allow_nan=False))
    if result["exact_runs"] != result["runs"]:
        raise SystemExit(1)
