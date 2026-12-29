"""Two-attempt RUA planner. Robot-visible state only, 20 Hz. Requires NumPy."""

from dataclasses import dataclass, replace

import numpy as np

HZ = 20
COST = 0.002  # per occupied controller tick
HANDOFF = 0.12
DELIVERY = 0.08
RIDGE = 0.3
ENSEMBLE = 192
SEED = 771381


@dataclass(frozen=True)
class State:
    x: float
    y: float
    tray: float
    speed: float
    attempt: int
    remaining: int

    def __post_init__(self):
        if (
            self.attempt not in (1, 2)
            or type(self.remaining) is not int
            or not np.isfinite([self.x, self.y, self.tray, self.speed]).all()
        ):
            raise ValueError("requires a confirmed target and first/second observed empty lift")

    def after_empty(self, ticks):
        return replace(
            self,
            tray=self.tray + self.speed * ticks / HZ,
            attempt=self.attempt + 1,
            remaining=self.remaining - ticks,
        )

    def vector(self):
        # Constant-speed projection from the current encoder. No future poses.
        path = np.hypot(0.123 - self.x, self.tray + 3.5 * self.speed - self.y)
        retreat = np.hypot(0.120, self.tray + 6 * self.speed)
        return np.array(
            [
                1.0,
                (path - 0.22) / 0.1,
                (retreat - 0.16) / 0.08,
                abs(self.y) / 0.15,
                self.x / 0.06,
                self.speed / 0.02,
                self.attempt - 1.0,
            ]
        )


@dataclass(frozen=True)
class Pair:
    group: int
    origin: str
    state: State
    delivered: bool
    duration: int  # until stable outcome or next empty decision, never the whole suffix
    stop: int  # physical duration of the matched handoff branch


def _arrays(rows):
    keys = {(r.origin, r.state.attempt) for r in rows}
    if len(keys) != len(rows) or not rows:
        raise ValueError("missing data or repeated intervention")
    groups = {}
    for r in rows:
        if (
            groups.setdefault(r.origin, r.group) != r.group
            or r.duration <= 0
            or r.stop <= 0
            or (r.state.attempt == 2 and (r.origin, 1) not in keys)
        ):
            raise ValueError("check each matched prefix and its parent")
    return (
        np.stack([r.state.vector() for r in rows]),
        np.array([r.delivered for r in rows], bool),
        np.array([r.duration for r in rows], float),
        np.array([r.state.attempt for r in rows]),
    )


def train(rows, calibration):
    """Hierarchical Bayesian bootstrap. Resample whole racks and nested source units.

    Attempt 1 and 2 from one origin always receive the same weight. Calibrators
    affect the signed duration residuals only, never the transition fits.
    """
    if any(
        {getattr(r, field) for r in rows} & {getattr(r, field) for r in calibration}
        for field in ("group", "origin")
    ):
        raise ValueError("split overlap")
    x, success, ticks, stage = _arrays(rows)
    cx, cs, ct, _ = _arrays(calibration)
    if not cs.any() or not all(
        np.any((success == b) & (stage == t)) for t in (1, 2) for b in (True, False)
    ):
        raise ValueError("insufficient branch support")
    rng = np.random.default_rng(SEED)
    _, layout = np.unique([r.group for r in rows], return_inverse=True)
    _, source = np.unique([r.origin for r in rows], return_inverse=True)
    weights = np.ones((ENSEMBLE + 1, len(rows)))
    weights[1:] = (
        rng.exponential(size=(ENSEMBLE, layout.max() + 1))[:, layout]
        * rng.exponential(size=(ENSEMBLE, source.max() + 1))[:, source]
    )
    # Keep the full-data fit at index 0 for the point ablation.
    penalty = RIDGE * np.diag([0.0] + [1.0] * (x.shape[1] - 1))
    coef, hazard = [], []
    for w in weights:
        ws = (w * success) * success.sum() / w[success].sum()
        coef.append(np.linalg.solve(x.T @ (ws[:, None] * x) + penalty, x.T @ (ws * ticks)))
        hazard.append([np.average(success[stage == t], weights=w[stage == t]) for t in (1, 2)])
    residuals = ct[cs] - cx[cs] @ coef[0]
    # A failed lift ends at a new decision, not at the end of a failed episode.
    empty = [int(round(np.median(ticks[(stage == t) & ~success]))) for t in (1, 2)]
    return dict(
        coef=np.asarray(coef),
        probability=np.asarray(hazard),
        residuals=residuals,
        empty=np.array(empty),
        stop=np.array(np.mean([r.stop for r in rows])),
    )


class Planner:
    def __init__(self, fitted):
        self.coef = fitted["coef"]
        self.probability = fitted["probability"]
        self.residuals = fitted["residuals"]
        self.empty = fitted["empty"]
        self.ask = -HANDOFF - COST * float(fitted["stop"])
        if (
            not all(np.isfinite(x).all() for x in fitted.values())
            or np.any((self.probability < 0) | (self.probability > 1))
            or self.probability.shape != (len(self.coef), 2)
            or min(self.empty) <= 0
        ):
            raise ValueError("invalid model")

    def _tree(self, state, depth, point):
        stage = state.attempt - 1
        ix = slice(0, 1) if point else slice(1, None)
        p = self.probability[ix, stage]
        means = self.coef[ix] @ state.vector()
        costs = means[:, None] + (self.residuals.mean() if point else self.residuals)
        durations = np.maximum(1, np.rint(costs))
        on_time = (durations <= state.remaining).mean(axis=1)
        completed = on_time + DELIVERY - COST * durations.mean(axis=1)
        gap = int(self.empty[stage])
        next_value = self.ask
        child = None
        if depth > 1 and state.attempt == 1:
            child = self._tree(state.after_empty(gap), depth - 1, point)
            # One continuation action for the entire posterior. Taking max for
            # each hidden draw would incorrectly give the robot clairvoyance.
            next_value = max(self.ask, child["value"])
        q = p * completed + (1 - p) * (next_value - COST * gap)
        lo, hi = np.quantile(durations, [0.05, 0.95])
        return dict(
            value=float(q.mean()),
            value_sd=float(q.std()),
            p_finish=float(p.mean()),
            p_timely_given_finish=float(on_time.mean()),
            time_mean=float(durations.mean()),
            time_lo=float(lo),
            time_hi=float(hi),
            empty_ticks=gap,
            child=child,
        )

    def score(self, state, mode="plan"):
        if mode not in ("plan", "one", "point"):
            raise ValueError(mode)
        tree = self._tree(state, 1 if mode == "one" else 2, mode == "point")
        return {"REGRASP": tree["value"], "ASK": self.ask}, tree
