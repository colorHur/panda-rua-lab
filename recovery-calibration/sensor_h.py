"""Observations come only from completed open-jaw intervals and paid probe receipts."""

from functools import lru_cache
from math import erf, sqrt
import numpy as np
from shared_h import D

GRID = np.arange(-20.0, 21.0)
SIGMA = 4.0


def sense(props, seed, offsets):
    if len(props) != 13 or len(offsets) != 4:
        raise ValueError("expected 12 release ticks")

    def width(i):
        return float(abs(props[i][7] - props[i][8]))

    return [
        (width(3 * k) - width(3 * k + 3)) * 1000
        + float(np.random.default_rng([7410, seed, k]).normal(0.0, 4.0))
        + offsets[k]
        for k in range(4)
    ]


def filter_bias(refs, epsilon, scale):
    """Gaussian inliers, broad contaminant, one shared offset per episode."""
    weights = np.exp(-0.5 * (GRID / scale) ** 2)
    track = []
    for v in refs:
        r = v - GRID
        weights *= (1 - epsilon) / SIGMA * np.exp(
            -0.5 * (r / SIGMA) ** 2
        ) + epsilon / 24 * np.exp(-0.5 * (r / 24) ** 2)
        if not np.isfinite(weights.sum()) or weights.sum() <= 0:
            raise ValueError("reference out of range")
        weights /= weights.sum()
        mu = float(weights @ GRID)
        track.append([mu, float(np.sqrt(weights @ ((GRID - mu) ** 2)))])
    return weights, track


@lru_cache(maxsize=1)
def load_fit():
    with np.load(D / "fit1/model.npz", allow_pickle=False) as z:
        return dict(z)


def calibrate(arm, refs):
    if len(refs) != 4 or not np.isfinite(refs).all():
        raise ValueError("incomplete references")
    if arm == "raw":
        return dict(estimate=0.0, sd=0.0)
    if arm == "mean":
        return dict(estimate=float(np.mean(refs)), sd=2.0)
    if arm != "robust":
        raise ValueError(arm)
    fit = load_fit()
    w, h = filter_bias(refs, *fit["params"])
    return dict(estimate=h[-1][0], sd=h[-1][1], weights=w.tolist(), track=h)


def conditionals(weights, estimate, mu, spread):
    """Integrate a common offset. Predict the second bin conditioned on the first."""
    assert mu.shape == spread.shape == (2, 3)
    means = mu[:, :, None] + GRID[None, None, :] - estimate
    scale = np.sqrt(spread[:, :, None] ** 2 + SIGMA**2)

    def cdf(t):
        return 0.5 + 0.5 * np.vectorize(erf, otypes=[float])(
            (t - means) / (sqrt(2) * scale)
        )

    low, mid = cdf(3.0), cdf(9.0)
    bins = np.stack([low, mid - low, 1 - mid], axis=-1)
    joint = np.einsum("w,cwi,cwj->cij", weights, bins[0], bins[1])
    joint = np.maximum(joint, 1.0e-12)
    joint /= joint.sum(axis=(1, 2), keepdims=True)
    first = joint.sum(axis=-1)
    second = (joint / first[:, :, None]).transpose(1, 0, 2)
    return first, second
