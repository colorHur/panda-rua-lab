"""Post-study guard for future integrations. Replay decisions offline, never alter locked runs."""

import json
from statistics import mean
from shared_h import D
from design_h import assignments
from sensor_h import calibrate
from policy_h import controller
from probe_g import sanitize, allowed
from memory_f import rule


def prepare(alarm, refs):
    """Require a failed self-check before treating release as a stationary measurement.

    This entry point is only for the initial self-check, before the first tool.
    A normal closure is followed by real motion. Ignore the four differences.
    """
    if type(alarm) is not bool:
        raise ValueError("expected initial binary alarm")
    if not alarm:
        return controller("raw", {}), None
    posterior = calibrate("robust", refs)
    return controller("robust", posterior), posterior


def shadow():
    totals = {}
    for p, cfg in sorted(assignments("eval").items()):
        if cfg["arm"] != "robust":
            continue
        row = json.loads((D / "eval1" / p / "result.json").read_text())
        obs = row["events"][0]["obs"]
        if obs["history"] or obs["attempts"]:
            raise ValueError("not initial self-check")
        policy, cal = prepare(obs["alarm"], row["refs"])
        group = totals.setdefault(
            cfg["condition"],
            dict(
                orders=0,
                skipped=0,
                unused_estimates=[],
                calls=0,
                changed=0,
                pulse_if_skipped=0,
            ),
        )
        group["orders"] += 1
        if cal is None:
            group["skipped"] += 1
            group["unused_estimates"].append(abs(row["estimate"]))
        elif cal["estimate"] != row["estimate"]:
            raise ValueError("unexpected calibration")
        for e in row["events"]:
            o = sanitize(e["obs"], e["signals"])
            choices = allowed(o, e["signals"], "active")
            if len(choices) > 1:
                scores, _ = policy.score(o, e["signals"], "active")
                proposed = max(scores, key=scores.get)
            else:
                proposed = rule(o)
            group["calls"] += 1
            if cal is None and proposed == "PULSE":
                group["pulse_if_skipped"] += 1
            if proposed != e["reply"]:
                group["changed"] += 1
                break
    for k, g in totals.items():
        estimates = g.pop("unused_estimates")
        g["mean_abs_skipped_mm"] = mean(estimates) if estimates else None
    return totals


if __name__ == "__main__":
    print(json.dumps(shadow(), indent=2, allow_nan=False))
