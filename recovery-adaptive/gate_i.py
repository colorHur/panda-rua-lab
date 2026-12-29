"""Two supervised decisions. No trajectory, actuator state or simulator IDs here."""

from functools import lru_cache
import numpy as np
from shared_i import D
from sensor_h import filter_bias, load_fit


def estimate(refs):
    if len(refs) != 3 or not np.isfinite(refs).all():
        raise ValueError("three completed stationary windows required")
    w, h = filter_bias(refs, *load_fit()["params"])
    return dict(weights=w.tolist(), estimate=h[-1][0], sd=h[-1][1])


def features(old, sd, raw, witness, n):
    # Closure and release have opposite physical signs but share instrument bias.
    if n not in (0, 1) or sd < 0 or not np.isfinite([old, sd, raw, witness]).all():
        raise ValueError("invalid sensor input")
    return [
        old / 9,
        sd / 3,
        (raw - old - 6) / 10,
        (witness - old + 4) / 10,
        (raw - witness - 10) / 12,
        float(n),
    ]


def adoption(x, refs, new, sd):
    return [*x, new / 9, sd / 3, (new - 9 * x[0]) / 10, float(np.std(refs)) / 6]


def basis(x, w, b):
    x = np.asarray(x, dtype=float)
    return np.concatenate((np.ones(x.shape[:-1] + (1,)), x, np.cos(x @ w + b)), axis=-1)


@lru_cache(maxsize=1)
def load_gate():
    with np.load(D / "fit1/model.npz", allow_pickle=False) as z:
        return dict(z)


def predict(head, x):
    z = load_gate()
    return float(basis(x, z[head + "_w"], z[head + "_b"]) @ z[head + "_coef"])
