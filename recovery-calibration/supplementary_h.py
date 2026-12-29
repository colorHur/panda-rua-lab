"""Frozen 7H estimators under paired reference-noise draws. No new robot trials."""

import hashlib
import json
from zipfile import ZipFile

import numpy as np
from numpy.lib import format as npy

from shared_h import D
from design_h import assignments
import sensor_h

CONDITIONS = ("clean", "stable", "spike", "double", "reverse")
ARMS = ("raw", "mean", "robust")
REPEATS = 64
STREAM = 777019


def check(ok, message):
    if not ok:
        raise ValueError(message)


def release_widths(path, k):
    """Stream only two finger columns at k-12 through k from the numeric NPY."""
    check(type(k) is int and k >= 12, "short release")
    with ZipFile(path) as archive, archive.open("proprio.npy") as f:
        version = npy.read_magic(f)
        check(version in ((1, 0), (2, 0)), "unsupported NPY")
        header = npy.read_array_header_1_0 if version == (1, 0) else npy.read_array_header_2_0
        shape, fortran, dtype = header(f)
        check(not fortran and len(shape) == 2 and k < shape[0] and shape[1] >= 9
              and dtype.kind == "f", "invalid finger trace")
        base = f.tell()
        widths = []
        for t in range(k - 12, k + 1):
            f.seek(base + dtype.itemsize * (shape[1] * t + 7))
            pair = np.frombuffer(f.read(2 * dtype.itemsize), dtype=dtype)
            check(len(pair) == 2 and np.isfinite(pair).all(), "invalid finger samples")
            widths.append(abs(float(pair[0]) - float(pair[1])))
    return np.asarray(widths)


def boundary(path, cfg):
    """Consume only assignment identifiers and the decision tick in the JSON header."""
    wanted = {"i", "j", "seed", "arm", "condition", "delay", "decision"}
    found = {}
    with path.open(encoding="utf8") as f:
        for line in f:
            key, _, value = line.strip().partition(":")
            if key == '"events"':
                break
            if key.startswith('"') and key.endswith('"') and key[1:-1] in wanted:
                found[key[1:-1]] = json.loads(value.rstrip(","))
            if found.keys() == wanted:
                break
    check(found.keys() == wanted and all(found[k] == cfg[k] for k in wanted - {"decision"}),
          "wrong source or missing boundary")
    return found["decision"]


def sources(root=D / "eval1"):
    """Choose by schedule only, without testing whether the policy chose to probe."""
    orders = {}
    for rel, cfg in assignments("eval").items():
        key = cfg["i"], cfg["j"]
        if cfg["arm"] != "raw" or cfg["condition"] not in ("minus", "plus", "spike"):
            continue
        check(cfg["delay"] == 0 and key not in orders, "unplanned source")
        folder = root / rel
        k = boundary(folder / "result.json", cfg)
        orders[key] = release_widths(folder / "trace.npz", k)
    check(set(orders) == {(i, j) for i in range(6) for j in range(8)}, "source coverage")
    return orders


def scenarios(widths, i, j, repeat):
    """Paired readings. The unknown target is kept separate until scoring."""
    check(widths.shape == (13,) and np.isfinite(widths).all(), "release samples")
    rng = np.random.default_rng([STREAM, i, j, repeat])
    readings = -1000. * np.diff(widths[::3]) + rng.normal(0., 4., 4)
    bias = float(rng.choice([-1, 1]) * rng.uniform(4., 9.))
    locations = rng.permutation(4)
    outlier = float(rng.choice([-1, 1]) * 24.)
    stable = readings + bias
    single = stable.copy()
    single[locations[0]] += outlier
    double = single.copy()
    double[locations[1]] += outlier
    return {
        "clean": (readings, 0.),
        "stable": (stable, bias),
        "spike": (single, bias),
        "double": (double, bias),
        "reverse": (stable.copy(), -bias),
    }


def online(readings):
    """One causal prefix path for each estimator, with the frozen four-readout endpoint."""
    results = {p: sensor_h.calibrate(p, readings) for p in ARMS}
    values = np.asarray([
        [results["raw"]["estimate"]] * 4,
        np.cumsum(readings) / np.arange(1, 5),
        [mu for mu, _ in results["robust"]["track"]],
    ])
    endpoint = [results[p]["estimate"] for p in ARMS]
    check(values.shape == (3, 4) and np.isfinite(values).all()
          and np.allclose(values[:, -1], endpoint, rtol=0., atol=1e-12), "estimator path")
    values[:, -1] = endpoint
    return values


def simulate_noise(orders, repeats=REPEATS):
    """Errors have axes [scenario, estimator, physical order, repeat, reference count]."""
    errors = np.empty((len(CONDITIONS), len(ARMS), len(orders), repeats, 4))
    for n, ((i, j), widths) in enumerate(sorted(orders.items())):
        for t in range(repeats):
            variants = scenarios(widths, i, j, t)
            for c, name in enumerate(CONDITIONS):
                readings, target = variants[name]
                # Stable and reverse are observationally indistinguishable.
                if name == "reverse":
                    check(np.array_equal(readings, variants["stable"][0]), "reverse input")
                    estimates = stable_path
                else:
                    estimates = online(readings)
                    if name == "stable":
                        stable_path = estimates
                errors[c, :, n, t] = estimates - target
    return errors


def per_order(err):
    """Collapse noise replicates first. Square roots belong after task averaging."""
    check(err.ndim == 3 and err.shape[-1] == 4 and np.isfinite(err).all(), "error tensor")
    final = err[:, :, -1]
    summaries = np.stack((np.abs(final), final**2, np.abs(final) > 4.), axis=2).mean(axis=1)
    path = np.abs(err).mean(axis=1).mean(axis=0)
    return summaries, path.tolist()


def score(values):
    observed = values.mean(axis=0)
    return dict(mae_mm=float(observed[0]), rmse_mm=float(np.sqrt(observed[1])),
                tail_gt4=float(observed[2]))


def paired(left, right, draws):
    check(left.shape == right.shape == (48, 3), "missing order pair")

    def transform(means):
        return np.stack([means[..., 0], np.sqrt(means[..., 1]), 100 * means[..., 2]], axis=-1)

    def replicate(group):
        blocks = group.reshape(6, 8, 3).mean(axis=1)
        return transform(blocks[draws].mean(axis=1))

    diffs = replicate(left) - replicate(right)
    point = transform(left.mean(axis=0)) - transform(right.mean(axis=0))
    limits = np.quantile(diffs, [.025, .975], axis=0, method="inverted_cdf")
    return {name: dict(delta=float(point[k]), ci95=limits[:, k].tolist())
            for k, name in enumerate(("mae_mm", "rmse_mm", "tail_gt4_pp"))}


def summarize(errors):
    check(errors.shape == (5, 3, 48, REPEATS, 4), "unregistered panel size")
    draws = np.indices((6,) * 6, dtype="int8").reshape(6, -1).T
    panels, contrasts = {}, {}
    for k, name in enumerate(CONDITIONS):
        values = {}
        panels[name] = {}
        for p, arm in enumerate(ARMS):
            values[arm], path = per_order(errors[k, p])
            panels[name][arm] = dict(**score(values[arm]), mae_by_reference_mm=path)
        contrasts[name] = {"robust_minus_" + arm: paired(values["robust"], values[arm], draws)
                           for arm in ("raw", "mean")}
    return dict(
        coverage=dict(physical_orders=48, layout_blocks=6, replicates_per_order=REPEATS,
                      stream_namespace=STREAM, paired_draws_per_condition=48*REPEATS,
                      conditions=len(CONDITIONS), added_closed_loops=0,
                      layout_bootstrap_draws=len(draws)),
        panels=panels, paired=contrasts,
        notes=[
            "Offline estimator sensitivity only. The 64 noise replicates per order are not independent physical orders.",
            "The same reference noise, layout and perturbation streams are paired across estimators. Reference count is 1 through 4 in chronological order.",
            "Tail is the proportion with absolute endpoint error strictly above 4 mm. Paired tail differences use percentage points.",
            "Intervals resample entire layout blocks. RMSE is recomputed from the pooled square errors for each draw.",
            "Stable and reverse inputs are identical. Only the unknown post-reference sensor offset changes sign.",
        ],
    )


def report():
    model = D / "fit1/model.npz"
    actual = hashlib.sha256(model.read_bytes()).hexdigest()
    expected = json.loads((D / "fit1/history.json").read_text(encoding="utf8"))["sha256"]
    check(actual == expected, "frozen calibration artifact changed")
    result = summarize(simulate_noise(sources()))
    result["model_sha256"] = actual
    return result


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, allow_nan=False))
