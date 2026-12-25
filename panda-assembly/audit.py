"""Audit measured image coordinates, action provenance, sustained success and release timing."""

import hashlib

import h5py
import numpy as np
import torch

from assets import HERE, path
from common import digest, read, save, sha
from policy import History, noise
from train import load
from vision import build, reconstruct


def first(cond):
    v = np.flatnonzero(cond)
    return None if not len(v) else int(v[0])


def check_one(folder, cfg, row, net):
    file = folder / (row["name"] + ".npz")
    assert sha(file) == row["sha256"] and row == read(file.with_suffix(".json"))
    with np.load(file) as f:
        p, states, actions, di, flags, uv, vision, phase, checks = [
            f[k]
            for k in [
                "proprio",
                "states",
                "actions",
                "diagnostics",
                "success",
                "uv",
                "vision",
                "phase",
                "checks",
            ]
        ]
    n = len(actions)
    assert (
        n == row["steps"]
        and 1 <= n <= 240
        and len(states) == len(di) == len(p) == n + 1
    )
    assert len(uv) == len(vision) == len(flags) == len(
        phase
    ) == n and actions.shape == (n, 7)
    assert np.isfinite(actions).all() and abs(actions).max() <= 1
    with h5py.File(path("square")) as data:
        exp = build(data["data/demo_32"], **row["case"])
        np.testing.assert_array_equal(exp["states"], states[0])
        assert hashlib.sha256(exp["model"].encode()).hexdigest() == row["xml"]
        assert digest(states[0]) == row["initial"]
    xy = np.linalg.norm(di[1:, :2] - di[1:, 4:], axis=1) * 1000
    z = (di[1:, 2] - 0.83) * 1000
    gap = abs(p[1:, 7] - p[1:, 8]) * 1000
    reach = np.linalg.norm(p[1:, :3] - di[1:, :3], axis=1) * 1000
    ok = (
        (xy <= 6)
        & (abs(z) <= 3)
        & (di[1:, 3] == 0)
        & (gap >= 50)
        & (reach >= 60)
        & flags
    )
    np.testing.assert_array_equal(checks[:, 4].astype(bool), ok)
    if row["contacts"]:
        ok[-1] = False
    passed = bool(
        n >= 10
        and np.convolve(ok.astype(int), np.ones(10, dtype=int), "valid").max() >= 10
    )
    assert passed == row["accepted"] and bool(flags.any()) == row["native"]
    assert first(np.abs(np.diff(states[:, 0]) - 0.05) > 1.0e-6) is None
    est = []
    hist = History()
    reconstructed = []
    extra = cfg["extra"]
    if net is not None:
        assert set(phase) == {extra["controller"]}
    for i, points in enumerate(uv):
        part, pin = reconstruct(points)
        est.append(
            np.r_[
                part if part is not None else np.full(4, np.nan),
                pin if pin is not None else np.full(3, np.nan),
            ]
        )
        if net is not None:
            x = hist.add(p[i], part, pin)
            if i % extra["take"] == 0:
                eps = noise(extra["seed"], i // extra["take"])
                chunk = net.sample(torch.from_numpy(x)[None], eps)[0].numpy()
                reconstructed.extend(chunk[: extra["take"]])
    np.testing.assert_allclose(vision, est, atol=1e-11, rtol=0, equal_nan=True)
    if net is not None:
        np.testing.assert_array_equal(actions, np.array(reconstructed)[:n])
    close = first(actions[:, 6] > 0.1)
    opened = first(
        (np.arange(n) > (close if close is not None else n)) & (actions[:, 6] < -0.1)
    )
    release = None
    if opened is not None:
        goal = di[opened, 4:]
        delta = np.linalg.norm(di[opened, :2] - goal) * 1000
        release = dict(
            step=opened,
            xy_mm=float(delta),
            depth_mm=float((0.95 - di[opened, 2]) * 1000),
        )
        if np.isfinite(vision[opened, :4]).all():
            release.update(
                visual_xy_mm=float(
                    1000 * np.linalg.norm(vision[opened, :2] - vision[0, 4:6])
                ),
                visual_depth_mm=float(1000 * (vision[0, 6] - vision[opened, 2])),
            )
    q = states[:-1, 10:13]
    end = opened + 1 if opened is not None else n
    diff = np.linalg.norm(vision[:end, :2] - q[:end, :2], axis=1) * 1000
    return dict(
        name=row["name"],
        steps=n,
        accepted=passed,
        native=bool(flags.any()),
        contact=bool(di[:, 3].any()),
        collision=row["contacts"],
        close=close,
        open=release,
        final_xy_mm=float(xy[-1]),
        final_z_mm=float(z[-1]),
        hold=row["hold"],
        max_xy_vision_error_before_open_mm=float(np.nanmax(diff)),
        missing_before_open=int(np.isnan(diff).sum()),
        exact_actions=net is not None,
        stop=row["stop"],
    )


def audit_pair(root):
    """Rebuild actions and acceptance from raw rollouts before exporting public fields."""
    import json

    from assets import check
    from protocol import CASES, SEED, TEACHER

    check("square", path("square"))
    teacher = root / "teacher"
    training = read(teacher / "complete.json")["records"]
    assert [r["case"] for r in training] == json.loads(json.dumps(TEACHER))
    assert all(r["accepted"] for r in training)
    seen = {r["initial"] for r in training}
    ids = [[r["name"] + ".npz", r["sha256"]] for r in training]
    assert all(sha(teacher / f) == s for f, s in ids)
    rows = []
    for method in ("bc", "diffusion"):
        weights = root / (method + "-net")
        model = load(weights)
        meta = read(weights / "config.json")
        assert meta["method"] == method and meta["data"] == ids
        folder = root / method
        cfg = read(folder / "config.json")
        assert all(sha(HERE / p) == s for p, s in cfg["inputs"].items())
        assert cfg["extra"] == dict(
            controller=method, identity=sha(weights / "ema.pt"), take=4, seed=SEED
        )
        records = read(folder / "complete.json")["records"]
        assert (
            [r["case"] for r in records]
            == cfg["cases"]
            == json.loads(json.dumps(CASES))
        )
        for i, row in enumerate(records):
            assert row["initial"] not in seen
            result = check_one(folder, cfg, row, model)
            rows.append(public_row(i, method, row, result))
    save(root / "paired.json", rows)
    return rows


def public_row(i, method, row, result):
    return dict(
        case_id=i + 1,
        method=method,
        case=row["case"],
        initial=row["initial"],
        scene=row["xml"],
        steps=result["steps"],
        accepted=result["accepted"],
        native=result["native"],
        hold=result["hold"],
        stop=result["stop"],
        open=result["open"],
        final_xy_mm=result["final_xy_mm"],
        final_z_mm=result["final_z_mm"],
        exact_actions=result["exact_actions"],
    )
