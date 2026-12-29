"""Only the simulator and offline audit may import this instrument driver."""

import numpy as np


def drift(spec, t):
    b = spec["zero"][0]
    a = max(0.0, min(1.0, (t - spec["at"] + 1) / spec["duration"]))
    c = max(0.0, min(1.0, (t - spec["tail_at"] + 1) / 10))
    return b + (spec["target_bias"] - b) * a + spec["tail"] * c


def sample(props, end, origin, spec, key):
    def width(t):
        return abs(props[t][7] - props[t][8])

    signal = 1000 * (width(end - 3) - width(end))
    return float(
        signal + drift(spec, end - origin) + np.random.default_rng(key).normal(0, 4)
    )


def reference(props, end, origin, spec, n):
    return [
        sample(props, end - 6 + 3 * j, origin, spec, [7522, spec["seed"], n, j])
        for j in range(3)
    ]
