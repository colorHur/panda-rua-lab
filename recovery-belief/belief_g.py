"""Three-mode discrete filter. Only a binned pulse and physical action receipts update the belief."""

import numpy as np


def unit(v):
    f = sum(v)
    if f <= 0 or not np.isfinite(f):
        raise ValueError("invalid probability mass")
    return tuple(float(x / f) for x in v)


def update(b, table, y):
    if type(y) is not int or y not in (0, 1, 2):
        raise ValueError("pulse class")
    return unit([b[k] * table[k][y] for k in range(3)])


def posterior(prior, tables, signals):
    b = tuple(prior)
    for j, y in enumerate(signals):
        b = update(b, tables[j], y)
    return b


def after_empty(b, close):
    return unit((b[0] * (1 - close), b[1], b[2]))
