"""Stage 4 workcell harness. Evaluation data never enters the controller."""

import hashlib
import random
import time

import h5py
import numpy as np

from assets import FILES, HERE, check, path
from cell import diagnostic, measure, new_env, policy_input, touch
from common import digest, save, sha
from vision import build, capture, perception


def run_one(env, d, case, controller, folder, verbose=False):
    start = time.perf_counter()
    np.random.seed(814)
    random.seed(814)
    s = build(d, **case)
    obs = env.reset_to(s)
    np.testing.assert_array_equal(env.get_state()["states"], s["states"])
    assert not touch(env.env.sim) and not env.is_success()["task"]
    states = [s["states"].copy()]
    diag = [diagnostic(env.env, "square")]
    prop = [policy_input(obs)[1]]
    commands, uvs, estimates, phases, checks, flags, ms = [], [], [], [], [], [], []
    consecutive = best = 0
    previous = None
    hits = []
    for t in range(240):
        tic = time.perf_counter()
        images = capture(env)
        (part, pin), uv = perception(images)
        phase = controller.phase
        a = controller.act(prop[-1].copy(), part, pin)
        ms.append((time.perf_counter() - tic) * 1000)
        if not np.isfinite(a).all() or a.shape != (7,) or max(abs(a)) > 1:
            raise ValueError(a)
        if phase != previous or (verbose and t % 10 == 0):
            print(
                t,
                phase,
                "p",
                np.round(prop[-1][:3] * 1000, 1),
                "g",
                round(1000 * abs(prop[-1][7] - prop[-1][8]), 1),
                "vision",
                None if part is None else np.round(part * [1000, 1000, 1000, 57.3], 1),
                "a",
                np.round(a, 2),
                flush=True,
            )
        previous = phase
        uvs.append(uv)
        estimates.append(
            np.r_[
                np.full(4, np.nan) if part is None else part,
                np.full(3, np.nan) if pin is None else pin,
            ]
        )
        phases.append(phase)
        commands.append(a)
        obs, _, done, info = env.step(a.copy())
        states.append(env.get_state()["states"].copy())
        prop.append(policy_input(obs)[1])
        diag.append(diagnostic(env.env, "square"))
        flags.append(bool(info["is_success"]["task"]))
        checks.append(measure(diag[-1], prop[-1], flags[-1]))
        hits = touch(env.env.sim)
        consecutive = consecutive + 1 if checks[-1][-1] and not hits else 0
        best = max(best, consecutive)
        if hits or done or controller.reason or consecutive >= 10:
            break
    name = case_name(case)
    out = folder / (name + ".npz")
    with out.open("xb") as f:
        np.savez_compressed(
            f,
            states=states,
            proprio=prop,
            diagnostics=diag,
            actions=commands,
            uv=uvs,
            vision=estimates,
            phase=phases,
            success=flags,
            checks=checks,
            ms=ms,
        )
    row = dict(
        case=case,
        name=name,
        steps=len(commands),
        initial=digest(states[0]),
        xml=hashlib.sha256(s["model"].encode()).hexdigest(),
        native=any(flags),
        accepted=best >= 10,
        hold=best,
        contacts=hits,
        stop=controller.reason
        or ("contact" if hits else "accepted" if best >= 10 else "timeout"),
        retries=controller.retries,
        teacher_release=phases.index("release") if "release" in phases else None,
        final_xy_mm=checks[-1][0],
        z_mm=checks[-1][1],
        sha256=sha(out),
        seconds=time.perf_counter() - start,
    )
    save(folder / (name + ".json"), row)
    print("RESULT", row, flush=True)
    return row


def case_name(case):
    return "y%+d_x%+d_r%+d_px%+d_py%+d" % (
        case["dy"],
        case.get("dx", 0),
        case.get("angle", 0),
        *case.get("peg", (0, 0)),
    )


def batch(folder, cases, factory, verbose=False, extra=None):
    start = time.perf_counter()
    check("square", path("square"))
    folder.mkdir(exist_ok=False)
    names = sorted(p.name for p in HERE.glob("*.py"))
    save(
        folder / "config.json",
        dict(
            inputs={p: sha(HERE / p) for p in names},
            cases=cases,
            source=FILES["square"][1],
            task="square",
            demo="demo_32",
            extra=extra,
        ),
    )
    env = new_env("square")
    try:
        with h5py.File(path("square")) as f:
            rows = [
                run_one(env, f["data/demo_32"], case, factory(i), folder, verbose)
                for i, case in enumerate(cases)
            ]
    finally:
        env.env.close()
    save(
        folder / "complete.json",
        dict(records=rows, seconds=time.perf_counter() - start),
    )
